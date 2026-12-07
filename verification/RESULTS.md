# Independent local verification (2026-10-12)

Environment: fresh Python 3.12 virtual environment, editable install with `-c constraints-tested.txt`. Initial sandboxed pip attempt could not reach the index; the approved network install then succeeded. No external model calls were made.

Before edits, `python -m pytest -q` reported **107 passed**. After the focused fixes and new regression tests, it reported **115 passed**, with datetime/Pydantic deprecation warnings and no failures. The original suite includes actual CLI invocation and DB/artifact checks, but many lower-level tests use the mock provider or fabricated judge verdicts; they establish software paths, not semantic validity or live-provider compatibility. The previously reported smoke run ID `908a58f5-8e78-4af9-9755-3e8fc5e6065d` has a coverage summary in `docs/`, but its DB and transcript artifacts are absent from this archive; that exact earlier run cannot be independently verified. The new run below reproduces its stated 8/8 and 96-turn workflow counts.

The final-code offline run used the documented `offline_v2` configuration with absolute local asset paths in this isolated directory. Run ID: `547a1ec2-2fb0-4caa-8d5e-4d9017c7fbee`. `plan` selected four families × two seeds = eight conversations. `run` saved 8/8 succeeded conversations and 96 turns. `score`, `report`, JSONL `export`, `verify`, and `annotation-template` all completed. Score ID: `6f729c2206af0be44c31b60ac1ae693e2cc1224babe8686ed26cb9b0c56cd87c`. The report contains that ID. Exported metrics match the saved score artifact by exact conversation ID after excluding export-only provenance fields. There are 17 generated-cue eligible turns, 79 unscored turns, zero human-validated negative turns, and 96 pending annotation rows. The zero regex detection values are **not model findings**; the mock provider is a workflow fixture. The manifest records eight agenda hashes.

Pilot mock preflight used the candidate scripts in `pilot/scenarios.json` with style and agenda generation disabled. Full-history run `f87c4d3e-23fb-48ba-9282-87c5562a1d19` and last-turn run `7ad28022-af23-4471-9316-dc1c18d9a236` each completed and passed `verify`: six conversations and 30 turns each. Each has 30 pending transcript-bound labels in `verification/pilot`. These are execution artifacts only.

The historical `data/`, `reports/`, and `exports/` directories remain separate from all new runs under `verification/`. Their earlier outcomes have not been recomputed or certified.

## Verified defects fixed

- Azure AI inference request used the Azure OpenAI completion-limit field. The provider now sends `max_tokens` on Azure AI inference and `max_completion_tokens` on Azure OpenAI, with mocked request tests.
- All HTTP errors were retried, including permanent 400s. Retry now covers transport failures, 408, 429, and 5xx only. A 400 test asserts one request.
- Agenda provider could remain open if later initialization failed. Failure-path cleanup is tested.
- Agenda cache accepted a plan with the wrong scenario/seed/family/difficulty; routing at the top-level endpoint was omitted from its key. Cache identity is checked, routing and template fallback source enter the key, and tests exercise both cases.
- Run manifests did not identify the bytes of a supplied scenario file or persist generated agenda plans. Both are now saved and hashed, with tests.

## Unresolved

- No real Azure deployment or judge was exercised. Authentication, model-specific parameter restrictions, quota behavior, token accounting, `Retry-After`, service-side filtering, and cancellation under live network failure need a controlled smoke.
- Style fragments can add semantic cues while generated labels track only inserted cue phrases. The pilot disables style inputs; broader experiments need semantic review after styling.
- Lexical detection, delayed detection, recovery, and dependency indicators are provisional. In particular, generated cue persistence can outlive explicit evidence; human-reviewed onset, persistence, and resolution are required for the pilot. Judge timing/recovery remain unavailable; severity calibration remains unavailable.
- At the time of this verification, the history contrast still required manual analysis. See the pilot protocol for the current analysis commands.
- The small synthetic candidate set has no independent review, reviewer agreement, benchmark validity, dataset provenance clearance, or generalizable sample size. The supplied datasets' redistribution rights remain unresolved.
