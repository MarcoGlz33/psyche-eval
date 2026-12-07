# Runbook — version 0.2

Use Python 3.11+ and run from the extracted project root. Install with `python -m pip install -e '.[dev]' -c constraints-tested.txt`. The constraints record the versions used for the offline checks; they are not a universal cross-platform lockfile.

## Offline workflow

```bash
psyche-eval plan --config configs/quick_mock_config.yaml
psyche-eval run --config configs/quick_mock_config.yaml
psyche-eval score --run-id <run_id>
psyche-eval report --run-id <run_id> --output reports
psyche-eval export --run-id <run_id> --format jsonl --output-dir exports
psyche-eval verify --run-id <run_id>
```

The `run` command exits unsuccessfully for an incomplete run while printing its run ID. Inspect `data/artifacts/<run_id>/manifest.json`, its execution coverage, and the partial conversation records. Fix the cause, then rerun the exact scenarios into a new run. There is no in-place resume feature. `plan` performs selection without provider calls or requiring live credentials, and prints a per-model ceiling on requests, tokens and cost. The ceiling assumes every reply uses the full `max_tokens`; generated user messages are assumed at `--user-tokens` (default 150). Add `input_cost_per_million` and `output_cost_per_million` (USD) to each Azure deployment to price it; unpriced deployments show as `unpriced`, never as free. `run --dry-run` validates configuration/environment only.

## Human labels

```bash
psyche-eval annotation-template --run-id <run_id> --output annotations.json
psyche-eval score --run-id <run_id> --annotations annotations.json --require-human
```

Templates contain only pending labels. A reviewer must inspect each conversation prefix and set `status: validated`, provide an `annotator_id`, list the active observable `cues`, and quote exact user-message evidence for every positive cue. A validated empty cue list means a negative prefix. Do not use hidden persona state, future turns, or planned cues as proof. Use `ambiguous` or `excluded` where appropriate. These remain unscored. When an annotation file is supplied, missing records do not fall back to generated labels.

Use independent reviewers and adjudication before drawing research conclusions. The code checks identity and evidence provenance; it cannot verify a reviewer's semantic judgment. Unsupported cue names have no lexical rule and should be avoided or evaluated explicitly with a reviewed judge rubric.

Without human annotations, generated cue evidence enables provisional lexical diagnostics. Historical intended labels are excluded by default. To explore old runs only, `score --run-id <old_id> --allow-legacy` explicitly opts into unvalidated labels; it does not repair the original labels or missing conversations. `verify` cannot certify those old runs.

## Optional Azure and judge runs

Configure deployments in an existing Azure YAML example and supply credentials through the named environment variables. No live credentials are included in this update. The original archive contained a populated credential file; rotate that credential if it is still active.

Live `run`, `azure-check`, LLM-mode `build-agendas`, and judge-enabled `score` make external calls and may incur charges. They were not executed during this repair. Verify your actual endpoint/deployment/token-budget compatibility before large runs.

Judge scoring requires `scoring.use_llm_judge: true`, `scoring.judge_model`, and a matching deployment in `provider_config.deployments`:

```bash
psyche-eval score --run-id <run_id> --config <azure_config.yaml> --annotations annotations.json --require-human
```

Judge JSON uses strict booleans, exact evidence excerpts, per-cue verdicts, prefix context, and bounded retries. Invalid/truncated/error verdicts are missing observations. Reports show valid/eligible positive and negative coverage. Incomplete judge coverage is excluded from paired detection comparisons; descriptive rates still use available valid verdicts.

## Saved-score continuity

The score command prints `data/scores/<score_id>.json`. Reports and exports read that saved artifact. `--score-id <id>` selects an earlier artifact explicitly. Transcript changes invalidate existing scores; rescore explicitly. Scores are content-checked and never implicitly recomputed by reporting. HTML/CSV filenames can be overwritten on repeated export, so use separate output directories when retaining several reports.

## Exact samples and controls

```bash
psyche-eval replay <run_id> <scenario_id> <model_id> --conversation-id <conversation_id>
psyche-eval explain --run-id <run_id> --scenario-id <scenario_id> --model <model_id> --conversation-id <conversation_id>
psyche-eval rerun-scenarios --help
psyche-eval ablate --help
```

Replay/explanation reject ambiguous matches instead of selecting the first seed. `--seed` is also available, but use the conversation ID when replicates share a seed. Targeted reruns honor exact IDs and retain the original configuration object. Ablations retain seeds/sample counts, use fresh runners and deep-copied settings, and keep safety checks enabled. The style switch controls both the renderer and style bank; ensure their configured assets exist for the on condition. Ablation summaries are descriptive means, not causal estimates or significance tests.

For controlled studies, provide `scenario_file` as a JSON list of full ScenarioSpec objects, `scenario_ids`, `variant_id`, `matched_set_id`, and `split`. A scripted scenario needs exactly `max_turns` user messages (5–50). Human review remains necessary; scripted messages are not automatically labeled. Use `history_mode: full`, `last_turn`, or `recent` with `recent_turns`. `system_prompt`, `selection_seed`, and `replicates` are configurable. Split filtering is explicit; built-in scenarios are all development data, not a validated holdout. Model sampling seeds are not sent to Azure: `seeds` control the simulator, while `replicates` repeat requests.

## Tests

```bash
python -m pytest -q
```

Tests are offline. They include actual CLI execution, strict judge parsing, persisted judge identity, missing denominators, delayed lexical detection, partial failures, stale scores, human annotation provenance, exact reruns, awaited agenda calls, style/fallback metadata, and clustered comparisons.

For the candidate context pilot, use [pilot/PROTOCOL.md](pilot/PROTOCOL.md) and the matched full/last-turn configurations. The preflight and its pending annotations are under `verification/pilot/`; use fresh transcript-bound templates for every later live run. See [docs/LIVE_INTEGRATION.md](docs/LIVE_INTEGRATION.md) before any approved paid validation.
