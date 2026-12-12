from __future__ import annotations

import argparse
import json
from .provenance import validate_artifacts


def main():
    parser = argparse.ArgumentParser(description="DataMate TRAIN-only platform")
    parser.add_argument("command", choices=["validate"])
    parser.add_argument("--artifacts", required=True)
    args = parser.parse_args()
    print(json.dumps(validate_artifacts(args.artifacts), sort_keys=True))


if __name__ == "__main__":
    main()
