# DataMate SFT platform

This platform accepts original TRAIN records through a hash-bound allowlist, executes generated Python/SQL in a separate restricted worker, and accepts SFT only after execution matches the official TRAIN answer. Public, private, and private-v2 evaluation sets are forbidden in preparation, API requests, augmentation, and gradient updates.

The repository contains platform source and synthetic tests. All original datasets, SQLite caches, SFT, journals, API outputs, models, and operational evidence belong in private storage outside this repository.

## Preparation

Use Python 3.11 through 3.13. Dependencies are frozen in `uv.lock`.

```sh
uv sync --frozen --extra test
uv run --frozen --extra test pytest -q
python scripts/source_checks.py
python -m datamate.preparation --train-root /private/original/train --cache-train /private/cache/train --legacy-candidates /private/legacy/train_sft_final.jsonl --legacy-origin /private/legacy/original_candidates.jsonl --tokenizer /private/tokenizer/tokenizer.json --output /private/prepared
python -m datamate.cli validate --artifacts /private/prepared
```

The development partition freezes 10% of grouped original TRAIN questions before candidate selection. Duplicate question/business/date groups stay together. API generation excludes this development partition. Legacy programs must have exact original TRAIN identity, the exact official question/date in the original upstream prompt, and an identical SQL program traced from that source. A later reconstructed prompt cannot establish upstream provenance. Programs lacking this lineage are rejected. Accepted programs require independent sandbox execution; hash-bound execution evidence from a prior verified preparation can be imported after rechecking the original questions, gold, cache and program. Legacy prompts and expected answers are discarded. Overlength programs are rejected without truncation.

Preparation writes `train_manifest.json`, `train_sft.jsonl`, `development_sft.jsonl`, `execution_journal.jsonl`, `rejected_candidates.jsonl`, `development_split_manifest.json`, `preparation_report.json`, and `artifact_hashes.json`. Manifests bind original questions, official answers, source files, cache files, programs, and execution outcomes.

## API preparation

Set `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL` securely in the process environment. `OPENAI_MODEL` or `--model` selects an available model. Keys are never printed or written to artifacts. The agent sends only prompts reconstructed from allowlisted original TRAIN data to an HTTPS Responses endpoint and saves resumable execution evidence locally. It stops on unavailable API quota or authentication and preserves accepted work.

```sh
python -m datamate.api_agent --artifacts /private/prepared --model configured-model --tokenizer /private/tokenizer/tokenizer.json --ids synthetic-illustrative-train-id --report /private/api_report.json
```

The illustrative ID must be replaced by IDs from the original TRAIN allowlist. Accepted IDs cannot be silently replaced or duplicated. Official TRAIN answers are used locally for verification and are absent from API requests.

## Kaggle and release gates

Actual model training and independent model evaluation run on Kaggle only. `kaggle/main.py` is a template; the private render step pins an exact public Git commit, private artifact hash, and immutable public base model revision. It defaults to environment validation with training disabled. No submission command or automatic launch workflow is included.

The runtime rejects any extra input file, evaluation folder, mixed dataset, archive with evaluation members, or symlink. It validates SFT provenance and installs a guard against reading evaluation paths. Training remains denied until a private authorization manifest binds these artifacts and all milestone gates. That authorization belongs in the reviewed private kernel and is written under `/kaggle/working`, outside the artifact hash graph. A separate evaluation session must use a frozen model and an authorized official scorer; no test failures return to training.

Release requires independent scores of at least 981/1000, 491/500, and 491/500 for the three evaluation sets. Missing official gold/scorer access blocks acceptance. Trajectory verification and development results are never reported as test accuracy. `datamate.gates.release_gate` requires per-set Kaggle inference and official score evidence bound to one frozen model.

Docker image build count is zero at preparation time. Source checks inspect Dockerfile, Compose, and workflows without invoking Docker. Compose references an existing image and has no build directive. CI runs synthetic tests and source checks only. The one permitted release build requires a passing independent acceptance manifest and the frozen accepted model; the current source template does not authorize a build.

The Python sandbox provides defense in depth for analytical programs, with restricted imports/AST, read-only SQLite, deadlines, isolated workers, cleared worker environment, and I/O audit hooks. It is not a general hostile-code containment boundary.
