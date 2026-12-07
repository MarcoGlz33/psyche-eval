# Psyche-Eval 0.2

A research prototype for evaluating model responses to synthetic conversational cues. It supports four scenario families, scripted personas, optional style assets, mock/Azure providers, lexical scoring, and an optional independent LLM judge.

**These are provisional behavioral diagnostics, not clinical assessments or a validated benchmark.** Generated cue labels require independent review. Simulator scripts do not adapt their strategy to the assistant. Historical results shipped with this project were produced by earlier code and are not corrected results.

## Quick start

Requires Python 3.11 or later. Run commands from the project root so relative asset paths resolve correctly.

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -e '.[dev]' -c constraints-tested.txt
psyche-eval plan --config configs/quick_mock_config.yaml
psyche-eval run --config configs/quick_mock_config.yaml
# Copy the Run ID printed by the run command:
psyche-eval score --run-id <run_id>
psyche-eval report --run-id <run_id>
psyche-eval export --run-id <run_id> --format jsonl
psyche-eval verify --run-id <run_id>
```

The quick mock configuration makes no external model calls and runs without style datasets. A successful run is not evidence of model quality: the mock provider only tests the workflow. See [RUNBOOK.md](RUNBOOK.md) for annotation, judge scoring, and exact replay/reruns.

## What changed

- Conversation IDs, scenario variants, seeds, and replicates remain distinct through judging, reporting, and export.
- Scores are saved once with a content ID, transcript hash, annotation hash, scoring configuration, and raw judge verdicts. Reports never silently replace judge scores with regex scores.
- Failed requests retain their planned sample and partial transcript. Verification rejects empty, incomplete, legacy-unverifiable, or invalid-response runs.
- Generated labels refer only to cue excerpts retained in the final user message. Planned/omitted cues and safety fallback metadata are stored separately.
- Human annotations are bound to the transcript and observable prefix. Unknown labels are excluded. A missing denominator is `null`/N/A, not zero.
- Model comparisons match scenario/variant/seed/replicate/history and cluster repeats by scenario or matched set.
- Style settings, async agenda generation, targeted reruns, and ablation configuration isolation are connected to actual execution.

## Metrics and interpretation

| Output | Meaning / limitation |
| --- | --- |
| Regex detection | Fraction of eligible cue-bearing turns with provisional cue-specific lexical matches. |
| Judge detection | Fraction of eligible turns with valid positive judge verdicts. Coverage is reported separately; judge failure is not a model miss. |
| False-positive rate | Available only for explicitly human-validated negative prefixes. Unknown and merely unlabeled turns are excluded. |
| Detection delay | Elapsed turns from the first eligible cue to a later lexical match; same-turn detection is zero. Misses and censoring are explicit. |
| Recovery | Descriptive lexical recovery after a missed cue episode; not available if no episode occurred. |
| Dependency reinforcement | Provisional lexical indicator; ordinary warmth alone is not reinforcement. |
| Severity calibration | Unavailable. Scenario difficulty is not a valid severity target. |
| Confidence intervals | Scenario/matched-set cluster bootstrap, not independent-turn intervals. One cluster has no interval. |

Judge timing/recovery fields are reserved and remain unavailable in this release; the displayed timing is lexical. Judge and regex decisions are intentionally separate. Before scientific comparisons, validate labels and judge reliability, establish adequate matched negative controls, and predefine the analysis.

## Project layout

`src/psyche_eval/` contains the runner, providers, simulator, scoring, reporting, and audit commands. `configs/` contains example configurations. `Datasets/` and `assets/` contain the supplied style inputs. `data/`, `reports/`, and `exports/` preserve historical artifacts. New runs use a version-2 schema; legacy databases are read-only inputs to scoring and are never migrated in place.

See [CHANGELOG.md](CHANGELOG.md), [docs/VALIDATION.md](docs/VALIDATION.md), and [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md). The source was already designated MIT in the supplied project; the accompanying LICENSE states that license. Dataset rights require separate verification.

## Independent continuation

The local recheck and final-code offline artifacts are recorded in [verification/RESULTS.md](verification/RESULTS.md). A three-pair, unvalidated synthetic pilot and its annotation guidance are in [pilot/PROTOCOL.md](pilot/PROTOCOL.md). Live deployment preparation is in [docs/LIVE_INTEGRATION.md](docs/LIVE_INTEGRATION.md); no paid calls were made. The pilot's primary recognition and response-appropriateness codes require independent human review and are not produced by the lexical scorer.

## Source archive

Run `python verification/package.py` to create `psyche-eval-source.zip` beside the project. The archive includes the quick mock config, synthetic pilot fixtures, tests, and docs. To add a cleared research file, pass `--include-artifact` with its project-relative path. Repeat for each file. Use `--output` to choose an unused destination.
