"""External preparation agent: TRAIN allowlist -> sandbox -> official TRAIN gold."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import threading
import time
from urllib.parse import urlparse
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

import requests

from .answers import exact_match
from .context import build_messages
from .inference import extract_code
from .preparation import update_hashes
from .provenance import TrainAllowlist, canonical, dump_json, dump_jsonl, file_sha, load_jsonl, sha, validate_artifacts
from .sandbox import Sandbox


class ApiBlocked(RuntimeError):
    pass


class ExternalTrainAgent:
    MAX_REQUEST_ATTEMPTS = 3
    MIN_REQUEST_INTERVAL_SECONDS = 1.0
    MAX_RETRY_DELAY_SECONDS = 16.0
    MAX_COMPLETION_TOKENS = 3072

    def __init__(self, artifacts, model, tokenizer, transport=None, provider="configured"):
        self.root = Path(artifacts).resolve()
        validate_artifacts(self.root)
        self.allow = TrainAllowlist.from_artifacts(self.root)
        self.model = model
        self.tokenizer = tokenizer
        self.transport = transport or self._request
        self.session = requests.Session()
        self.provider = provider
        self.request_log = []
        self._request_lock = threading.Lock()
        self._next_request_at = 0.0

    def _rate_limit(self):
        now = time.monotonic()
        with self._request_lock:
            delay = max(0.0, self._next_request_at - now)
            self._next_request_at = max(now, self._next_request_at) + self.MIN_REQUEST_INTERVAL_SECONDS
        if delay:
            time.sleep(delay)

    @classmethod
    def _retry_delay(cls, response, attempt):
        delay = min(2 ** (attempt - 1), cls.MAX_RETRY_DELAY_SECONDS)
        value = getattr(response, "headers", {}).get("Retry-After")
        if value:
            try:
                delay = max(delay, float(value))
            except (TypeError, ValueError):
                try:
                    retry_at = parsedate_to_datetime(value)
                    delay = max(delay, (retry_at - datetime.now(timezone.utc)).total_seconds())
                except (TypeError, ValueError, OverflowError):
                    pass
        return min(max(0.0, delay), cls.MAX_RETRY_DELAY_SECONDS)

    def _request(self, messages):
        provider = getattr(self, "provider", "configured")
        key_name = "GROQ_API_KEY" if provider == "groq" else "OPENAI_API_KEY"
        key = os.environ.get(key_name)
        if not key:
            raise ApiBlocked(key_name + " is absent")
        base = ("https://api.groq.com/openai/v1" if provider == "groq" else os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        parsed = urlparse(base)
        if parsed.scheme != "https" or parsed.username or parsed.password or parsed.query:
            raise ApiBlocked("Secure HTTPS API base URL required")
        endpoint = "/chat/completions" if provider == "groq" else "/responses"
        payload = ({"model":self.model,"messages":messages,"max_completion_tokens":self.MAX_COMPLETION_TOKENS,"temperature":0}
                   if provider == "groq" else {"model":self.model,"input":messages,"max_output_tokens":1800,"store":False})
        attempts = []
        response = None
        for attempt in range(1, self.MAX_REQUEST_ATTEMPTS + 1):
            self._rate_limit()
            try:
                response = self.session.post(base + endpoint, headers={"Authorization": "Bearer " + key},
                    json=payload, timeout=(15, 90))
            except requests.RequestException as exc:
                attempts.append({"attempt":attempt,"http_status":None,"transport_error":type(exc).__name__})
                self.request_log.append({"provider":provider,"endpoint":endpoint,**attempts[-1]})
                if attempt == self.MAX_REQUEST_ATTEMPTS or not isinstance(exc, (requests.Timeout, requests.ConnectionError)):
                    raise ApiBlocked("API transport failure: " + type(exc).__name__) from None
                delay = min(2 ** (attempt - 1), self.MAX_RETRY_DELAY_SECONDS)
                attempts[-1]["retry_delay_seconds"] = delay
                self.request_log[-1]["retry_delay_seconds"] = delay
                time.sleep(delay)
                continue
            status = response.status_code
            entry = {"attempt":attempt,"http_status":status}
            attempts.append(entry)
            self.request_log.append({"provider":provider,"endpoint":endpoint,**entry})
            if status == 200:
                break
            # Permission and request errors are terminal; only transient overload/server
            # responses receive a bounded retry. Never log response bodies or credentials.
            if status != 429 and not 500 <= status <= 599:
                raise ApiBlocked("API generation unavailable; HTTP " + str(status))
            if attempt == self.MAX_REQUEST_ATTEMPTS:
                raise ApiBlocked("API generation unavailable; HTTP " + str(status) + " after bounded retries")
            delay = self._retry_delay(response, attempt)
            attempts[-1]["retry_delay_seconds"] = delay
            self.request_log[-1]["retry_delay_seconds"] = delay
            time.sleep(delay)
        if response is None or response.status_code != 200:
            raise ApiBlocked("API generation unavailable after bounded retries")
        payload = response.json()
        text = (payload.get("choices", [{}])[0].get("message", {}).get("content", "") if provider == "groq" else "")
        text = text or "".join(c.get("text", "") for item in payload.get("output", [])
                       for c in item.get("content", []) if c.get("type") == "output_text")
        text = text or payload.get("output_text", "")
        if not text:
            raise ApiBlocked("API returned no candidate program")
        choice=payload.get("choices", [{}])[0] if provider=="groq" else {}
        return text, {"http_status":response.status_code,"provider":provider,"endpoint":endpoint,
                      "model":payload.get("model",self.model),"usage":payload.get("usage",{}),
                      "finish_reason":choice.get("finish_reason"),
                      "request_attempts":attempts}

    def generate(self, identifier):
        # Identity and partition are checked before reading any prompt or calling transport.
        q = self.allow.require(identifier, partition="train", split="train")
        schema_path = self.root / "cache/train" / (q["business_id"] + ".schema.txt")
        messages = build_messages(q, self.root / "source", schema_path.read_text(encoding="utf-8"))
        messages[0]["content"] += ("\n\nCandidate-generation contract: return exactly one read-only SQL SELECT or WITH query, "
            "without markdown, commentary, imports, helper definitions, or multiple alternatives. "
            "Use only tables and columns in the supplied TRAIN schema. Do not write Python or access files, "
            "processes, or networks. The verifier wraps the SQL in the approved result formatter.")
        started = time.monotonic()
        text, api = self.transport(messages)
        if api.get("finish_reason") == "length":
            raise ApiBlocked("API response reached its completion limit; candidate was not executed")
        code = extract_code(text)
        gold = self.allow.golds[identifier]
        if re.match(r"(?is)^\s*(SELECT|WITH)\b", code):
            precision = (0 if type(gold.get("answer")) is int else 2) if gold["type"] == "number" else None
            code = f"result = sql_answer({code!r}, {gold['type']!r}, precision={precision!r})"
        with Sandbox(self.root / "cache", "train", q["business_id"], timeout=20) as sandbox:
            outcome = sandbox.run(code, q)
            worker = getattr(sandbox, "worker_status", {"started":False})
        matched = bool(outcome.get("ok") and exact_match(outcome.get("answer"), gold))
        entry = self.allow.entries[identifier]
        event = {"id": identifier, "source_split": "train", "candidate_sha256": sha(identifier + code),
                 "program_sha256": sha(code), "question_sha256": entry["question_sha256"], "gold_sha256": entry["gold_sha256"],
                 "cache_sha256": self.allow.manifest["cache_files"][f"train/{q['business_id']}.sqlite"],
                 "outcome": outcome, "matched_official_train_gold": matched, "sandbox": worker,
                 "verification": "external_api_fresh_sandbox_execution", "api": api,
                 "elapsed_seconds": round(time.monotonic() - started, 3), "candidate_code": code}
        row = None
        rejection = None
        if not matched:
            rejection = {"id": identifier, "candidate_sha256": event["candidate_sha256"],
                         "reason": outcome.get("traceback", "official_train_gold_mismatch"), "source": "external_api"}
        else:
            sft_messages = messages + [{"role": "assistant", "content": code}]
            text = "".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in sft_messages)
            token_count = len(self.tokenizer.encode(text).ids)
            if token_count > 8192:
                rejection = {"id": identifier, "reason": "token_budget_exceeded_no_truncation", "token_count": token_count, "source": "external_api"}
            else:
                row = {**q, "source_split": "train", "partition": "train", "expected": gold, "type": gold["type"],
                       "messages": sft_messages, "program_sha256": sha(code), "token_count": token_count, "verified": True,
                       "provenance": {"question_sha256": entry["question_sha256"], "gold_sha256": entry["gold_sha256"],
                                      "verification": "external_api_fresh_sandbox_execution", "api_model": self.model}}
                self.allow.validate_sft(row, {event["candidate_sha256"]: event}, partition="train")
        return event, row, rejection


def run(artifacts, model, tokenizer_path, identifiers, report_path, provider="configured"):
    from tokenizers import Tokenizer
    root = Path(artifacts)
    report = {"status": "PASSED", "api_key_present": bool(os.environ.get("GROQ_API_KEY" if provider=="groq" else "OPENAI_API_KEY")),
              "provider":provider,
              "model": model, "attempted": 0, "accepted": 0, "rejected": 0, "test_records_sent": 0,
              "heldout_development_records_sent": 0, "events": [], "request_log": [], "artifact_root": str(root.resolve())}
    agent = ExternalTrainAgent(root, model, Tokenizer.from_file(str(tokenizer_path)), provider=provider)
    logged_requests = 0
    existing = load_jsonl(root / "train_sft.jsonl")
    existing_ids = {r["id"] for r in existing}
    for identifier in identifiers:
        try:
            agent.allow.require(identifier, partition="train")
            if identifier in existing_ids:
                raise ValueError("Duplicate SFT ID; refusing replacement")
            report["attempted"] += 1
            event, row, rejection = agent.generate(identifier)
            with (root / "execution_journal.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(canonical(event) + "\n")
            if rejection:
                with (root / "rejected_candidates.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(canonical(rejection) + "\n")
                report["rejected"] += 1
            if row:
                existing.append(row)
                existing_ids.add(row["id"])
                dump_jsonl(root / "train_sft.jsonl", sorted(existing, key=lambda r:r["id"]))
                report["accepted"] += 1
            report["events"].append({"id": identifier, "candidate_sha256": event["candidate_sha256"], "executed": event["outcome"].get("ok"),
                                     "matched_official_train_gold": event["matched_official_train_gold"], "accepted": bool(row), "api": event["api"]})
        except ApiBlocked as exc:
            report["status"] = "BLOCKED"
            report["error"] = str(exc)
            break
        finally:
            report["request_log"].extend(agent.request_log[logged_requests:])
            logged_requests = len(agent.request_log)
            dump_json(report_path, report)
    preparation = json.loads((root / "preparation_report.json").read_text(encoding="utf-8"))
    preparation["external_api"] = {k:v for k,v in report.items() if k != "events"}
    preparation["final_train_sft"] = len(existing)
    preparation["final_execution_records"] = len(load_jsonl(root / "execution_journal.jsonl"))
    preparation["final_rejected_candidates"] = len(load_jsonl(root / "rejected_candidates.jsonl"))
    dump_json(root / "preparation_report.json", preparation)
    update_hashes(root)
    report["artifact_validation"] = validate_artifacts(root)
    dump_json(report_path, report)
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL"), required=not bool(os.environ.get("OPENAI_MODEL")))
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--provider", choices=["configured","groq"], default="configured")
    args = parser.parse_args()
    run(args.artifacts, args.model, args.tokenizer, args.ids, args.report, provider=args.provider)


if __name__ == "__main__":
    main()
