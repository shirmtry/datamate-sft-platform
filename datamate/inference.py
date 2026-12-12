from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .context import build_messages, read_jsonl, write_json
from .sandbox import Sandbox
from .answers import validate_answer, exact_match


def extract_code(text):
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S | re.I)
    return (match[1] if match else text).strip()


def solve(q, messages, generator, sandbox, max_repairs=3):
    history = [dict(m) for m in messages]
    attempts = []
    for index in range(max_repairs + 1):
        try:
            code = extract_code(generator(history))
            result = sandbox.run(code, q)
        except Exception as error:
            code, result = "", {"ok": False, "traceback": f"{type(error).__name__}: {error}"}
        attempts.append({"attempt": index, "program": code, **result})
        if result["ok"]:
            return {"id": q["id"], **validate_answer(result["answer"])}, attempts
        history += [{"role": "assistant", "content": code or "# generation failed"},
                    {"role": "user", "content": "Chương trình không thực thi được hoặc đáp án thiếu. Sửa code từ dữ liệu, không đoán giá trị.\n" + result["traceback"][-1800:]}]
    # Abstention is an explicit legal output in the official rulebook. It is
    # recorded as unresolved and never disguised as a zero or successful answer.
    return {"id": q["id"], "type": "abstain"}, attempts


def infer_split(split, root, cache, output, generator, status=None, only_ids=None):
    root, cache, output = Path(root), Path(cache), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    questions = read_jsonl(root / "questions.jsonl")
    if only_ids is not None:
        questions = [q for q in questions if q["id"] in only_ids]
    journal = output / ("inference_" + split + ".jsonl")
    completed = {r["id"]: r for r in read_jsonl(journal)} if journal.exists() else {}
    by_business = {}
    for q in questions:
        by_business.setdefault(q["business_id"], []).append(q)
    for business_id, qs in sorted(by_business.items()):
        schema = (cache / split / (business_id + ".schema.txt")).read_text(encoding="utf-8")
        with Sandbox(cache, split, business_id, timeout=25) as runner:
            for q in qs:
                if q["id"] in completed:
                    continue
                started = time.monotonic()
                answer, attempts = solve(q, build_messages(q, root, schema), generator, runner)
                item = {"id": q["id"], "business_id": business_id, "prediction": answer,
                        "attempts": attempts, "seconds": time.monotonic() - started}
                with journal.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                completed[q["id"]] = item
                if status:
                    status("inference", split=split, progress=len(completed), total=len(questions))
    ordered = [completed[q["id"]]["prediction"] for q in questions]
    destination = output / ("submission_" + split + ".jsonl")
    destination.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in ordered), encoding="utf-8")
    import csv
    with destination.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "type", "answer", "reason"])
        writer.writeheader()
        for row in ordered:
            writer.writerow({**row, "answer": json.dumps(row["answer"], ensure_ascii=False) if "answer" in row else ""})
    gold_file = root / "answers.jsonl"
    report = {"split": split, "questions": len(questions), "predictions": len(ordered),
              "unresolved": sum(r["type"] == "abstain" for r in ordered), "gold_available": gold_file.exists(),
              "exact_match": None, "status": "complete"}
    if gold_file.exists():
        gold = {a["id"]: a for a in read_jsonl(gold_file)}
        report["correct"] = sum(exact_match(p, gold[p["id"]]) for p in ordered)
        report["exact_match"] = report["correct"] / len(ordered) if ordered else 0
    write_json(output / ("evaluation_" + split + ".json"), report)
    return report
