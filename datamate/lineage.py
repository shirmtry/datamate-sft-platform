"""Recover upstream TRAIN lineage by a reviewed deterministic text transform."""
import ast
import json
import re

from .provenance import canonical, file_sha, load_jsonl, sha


def recover_normalized_origins(origin_path, questions, normalize, normalizer_sha256):
    if not re.fullmatch(r"[a-f0-9]{64}", normalizer_sha256):
        raise ValueError("Reviewed normalizer content hash required")
    origin_hash = file_sha(origin_path)
    result, rejected = {}, []
    for line, row in enumerate(load_jsonl(origin_path), 1):
        try:
            q = questions[row["id"]]
            if row["business_id"] != q["business_id"]:
                raise ValueError("Original business does not match TRAIN")
            user = next(m["content"] for m in row["messages"] if m["role"] == "user")
            marker = "C\u00e2u h\u1ecfi:"
            if user.count(marker) != 1:
                raise ValueError("Original question boundary is ambiguous")
            original = user.split(marker, 1)[1].split("\n\n", 1)[0].strip()
            normalized = normalize(q["question"])
            if normalized != original:
                raise ValueError("Deterministic original TRAIN transform does not reproduce upstream question")
            dates = [q["as_of_date"], q["as_of_date"].replace("-", ""), "/".join(reversed(q["as_of_date"].split("-")))]
            if not any(d in user for d in dates) or q["business_id"] not in user:
                raise ValueError("Original TRAIN business/date not proven in upstream prompt")
            message = row["messages"][-1]
            if message["role"] != "assistant":
                raise ValueError("Original assistant SQL missing")
            content = message["content"].strip()
            if content.startswith("{"):
                content = json.loads(content).get("sql", "")
            sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", content, flags=re.I).strip()
            if not re.match(r"(?is)^(SELECT|WITH)\b", sql):
                raise ValueError("Upstream candidate is not analytical SQL")
            proof = {"origin_file_sha256": origin_hash, "origin_line": line,
                     "origin_prompt_sha256": sha(user), "original_train_question_sha256": sha(canonical(q)),
                     "normalized_question_sha256": sha(normalized), "normalizer_sha256": normalizer_sha256,
                     "method": "reproduce_exact_upstream_question_using_reviewed_deterministic_normalizer"}
            result[sha(q["id"] + sql)] = proof
        except (KeyError, ValueError, StopIteration) as exc:
            rejected.append({"id": row.get("id"), "origin_line": line, "reason": str(exc)})
    return result, rejected


def require_recovered_lineage(identifier, code, origins):
    tree = ast.parse(code)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sql_answer"]
    if len(calls) != 1 or not calls[0].args or not isinstance(calls[0].args[0], ast.Constant) or not isinstance(calls[0].args[0].value, str):
        raise ValueError("Single upstream SQL program required")
    proof = origins.get(sha(identifier + calls[0].args[0].value.strip()))
    if not proof:
        raise ValueError("No reproducible original TRAIN question/SQL provenance")
    return proof
