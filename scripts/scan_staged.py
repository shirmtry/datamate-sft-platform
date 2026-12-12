"""Inspect the staged Git blobs before commit; refuses data and credentials."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess


def scan():
    root = Path(__file__).resolve().parents[1]
    names = subprocess.check_output(["git","diff","--cached","--name-only","--diff-filter=ACM","-z"],cwd=root).decode().split("\0")
    names = [n for n in names if n]
    issues = []
    permitted_suffixes = {".py", ".md", ".toml", ".lock", ".yml", ".yaml", ".json"}
    permitted_names = {"Dockerfile", ".gitignore", ".dockerignore"}
    secrets = [v.encode() for k,v in os.environ.items() if any(w in k.upper() for w in ("KEY", "TOKEN", "PASSWORD", "SECRET")) and len(v)>12]
    for name in names:
        path = Path(name)
        if path.suffix not in permitted_suffixes and path.name not in permitted_names:
            issues.append({"file":name,"reason":"file type outside public source allowlist"})
        if path.suffix == ".json" and name != "kaggle/config.json":
            issues.append({"file":name,"reason":"only synthetic public configuration JSON permitted"})
        content = subprocess.check_output(["git","show",":"+name],cwd=root)
        if len(content)>2_000_000:
            issues.append({"file":name,"reason":"unexpected large source blob"})
        if any(s in content for s in secrets):
            issues.append({"file":name,"reason":"environment credential value detected"})
        if re.search(rb"(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)", content):
            issues.append({"file":name,"reason":"credential signature detected"})
        if re.search(rb"q_[0-9a-f]{12}|(?:dev|pvt)_[0-9]{3}|biz_1[0-9]{2}", content):
            issues.append({"file":name,"reason":"real dataset identifier detected"})
    result = {"status":"FAILED" if issues else "PASSED","staged_files":len(names),"files":names,"issues":issues}
    print(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    raise SystemExit(1 if scan()["issues"] else 0)
