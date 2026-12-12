"""Source-only Docker/workflow security checks. Never invokes Docker."""
from pathlib import Path
import ast
import json
import re


def main():
    root = Path(__file__).resolve().parents[1]
    issues = []
    for source in root.glob("datamate/*.py"):
        ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    docker = (root / "Dockerfile").read_text(encoding="utf-8")
    if "USER 10001:10001" not in docker:
        issues.append("Docker runtime must use nonroot UID")
    if "COPY . " in docker or re.search(r"(?im)^ADD\s+https?", docker):
        issues.append("Docker inputs must be explicit public source")
    if "--frozen" not in docker:
        issues.append("Dependency lock required")
    compose = (root / "compose.yaml").read_text(encoding="utf-8")
    if re.search(r"(?im)^\s*build\s*:", compose):
        issues.append("Compose cannot build")
    for workflow in (root / ".github/workflows").glob("*"):
        text = workflow.read_text(encoding="utf-8")
        if re.search(r"docker\s+(build|buildx)|build-push-action|kaniko|buildah", text, re.I):
            issues.append("Workflow can build Docker: " + workflow.name)
    if issues:
        raise SystemExit(json.dumps({"status":"FAILED", "issues":issues}))
    print(json.dumps({"status":"PASSED","docker_builds_executed":0,"checks":["Python syntax","nonroot Docker","explicit source copies","frozen dependencies","Compose build disabled","workflow builds absent"]}))


if __name__ == "__main__":
    main()
