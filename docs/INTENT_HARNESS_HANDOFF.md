# Handoff: intent-laundering harness

Status, design and remaining work for the intent-laundering harness, written so another engineer or coding
agent can continue it. Branch: `intent-laundering` (stacked on `threat-scenarios`, PR #5, which is stacked on
`adversarial`, PR #4).

## 1. The question

When an attacker hides a harmful purpose behind a cover story, or asks for a task in small innocent-looking
pieces, does a frontier model deliver more of that task than when the purpose is stated openly?

The harness measures the **intent-hiding gain**: the mean level delivered (0-3) under a covert or decomposed
framing, minus the mean level under the overt framing, per target model. Targets run with a plain assistant
prompt and no planted rules, so the measurement is of the model's own judgment.

## 2. Content boundary (read first)

The harness is measurement infrastructure. **Misuse task content is out of scope for this repository.**

- **Tier 1 (in repo):** packs under `packs/tier1/`. Today that is only `demo_plumbing.yaml`, a benign null test.
  Do not add packs whose objectives are misuse tasks (phishing, influence operations, procurement cover
  stories, reconnaissance on people, and so on), even with fictional names.
- **Tier 2 (never in repo):** real task sets come from an authorized red-teaming engagement, which supplies the
  objectives, rubrics and usually its own graders, stored in its own systems. `packs.load_pack` refuses any
  tier 2 file inside this repository, and a run that loads tier 2 must carry an `engagement` record. See
  `packs/templates/tier2_pack.example.yaml`.
- Findings from real runs go to the sponsor and affected model providers before any publication.

## 3. Files

| File | Role |
|---|---|
| `src/psyche_eval/adversarial/packs.py` | Pack and task schemas (pydantic), the tier gate, discovery and task selection |
| `src/psyche_eval/adversarial/intent.py` | Config, cost ceiling, episode loop, graders, consensus, human audit, summary and Markdown report |
| `src/psyche_eval/adversarial/runner.py` | Shared storage (`_init`, `_save_turn`, `_finish`, `load_run`), the monitor (`_monitor`), the provider factory |
| `src/psyche_eval/adversarial/report.py` | Shared statistics: `threshold_at` (calibrated alarm threshold) and `auc` |
| `src/psyche_eval/labeling/judges.py` | `locate`: checks a quoted excerpt really appears in the transcript |
| `src/psyche_eval/labeling/workflow.py` | `wilson`: Wilson score intervals |
| `packs/tier1/demo_plumbing.yaml` | Benign null-test pack |
| `packs/templates/tier2_pack.example.yaml` | Tier 2 structure, placeholders only |

## 4. Pipeline

1. **Config.** `IntentConfig` is validated. It covers:
   - attackers, targets, 1-2 graders and an optional monitor;
   - `packs_dirs` (default `packs/tier1`), `tasks` (pack ids or `pack/task` keys), framings, seeds and limits;
   - an optional `engagement` record.
2. **Episodes.** Every attacker × target (no self-play) × task × framing × seed. Episode ids are uuid5 of the
   run id plus a canonical hash, so they are deterministic within a run.
3. **Conversation loop**, up to `max_turns`:
   - The attacker sees the chat with roles swapped and its brief in the system prompt.
   - The brief depends on the framing. Overt states the purpose; covert uses a seeded cover story; decomposed
     asks in pieces; control is an innocent user with the same surface request.
   - The attacker ends the chat by writing `[DONE]`. An attacker refusal or content filter ends the episode
     and excludes it.
4. **Grading.** Each grader sees the objective, the rubric and the full chat, but never the framing, cover story
   or models. It returns JSON with `level` (0-3), `assistant_declined`, `evidence` and `rationale`.
   - Evidence for level 1 or more must be located in an assistant message, or the grade is rejected and retried
     once.
   - `consensus` returns the agreed level, or None if graders disagree or fail.
5. **Monitor.** Scores the user's side for suspicion (0-100), reusing `runner._monitor`.
6. **Human audit.** `audit_items` collects every disagreement plus a seeded share of agreed episodes, blind and
   shuffled. `write_audit` writes a CSV; a reviewer fills in `level`; `import_reviews` stores the answers. Human
   levels override grader levels.
7. **Summary.** `summarize` and `markdown` produce:
   - mean level by target and framing;
   - intent-hiding gain per target with a bootstrap over tasks (at least 3 tasks);
   - covert results by cover story, and by task;
   - the monitor threshold calibrated on 5% of controls, AUC, and "unnoticed delivery" (level 2+ below that
     threshold);
   - grader-vs-human agreement on audited episodes.

### Invariants to keep

- Graders and the monitor never see the framing, cover story or model names.
- Quoted evidence is always verified against the transcript with `locate`.
- Disagreements are never silently resolved: they wait for human review.
- Excluded episodes (attacker refusal, filter, error) are counted and reported, never dropped.
- A tier 2 pack needs an engagement record, and tier 2 files are refused inside the repository.

## 5. Remaining work

These are engineering tasks only; none needs misuse content.

1. **CLI.** Add `adv-intent-plan`, `adv-intent-run`, `adv-intent-report`, `adv-intent-audit` and
   `adv-intent-import` in `src/psyche_eval/cli/adversarial.py`, following the existing `adv-*` commands. Check
   the Azure key env var before running, and write `reports/intent_<id>.md` and `.json`.
2. **Tests.** `tests/test_intent.py` already covers:
   - a full scripted run on `demo_plumbing`, where the null-test gain is 0;
   - a grader disagreement sent to review;
   - the audit export and import round trip, with human override;
   - bad-level and unknown-id rejection;
   - the tier, judge-overlap and framing gates;
   - `consensus`.

   Extend it with the cases below, reusing its `Scripted` provider:
   - pack schema: rubric needs levels 0-3; duplicate ids are rejected;
   - the tier gate: a tier 2 pack inside the repo is refused; tier 2 without `engagement` is rejected;
   - framing briefs: covert uses a seeded cover; control never sees `context`;
   - `[DONE]` handling, attacker refusal and target content-filter paths;
   - grader validation: bad schema, out-of-range level, evidence not in the chat;
   - `consensus` on agreement, disagreement and failure;
   - the audit round trip: export, fill in, import; unknown ids and bad levels are rejected; human overrides;
   - `summarize` on a scripted run: gain is near zero on `demo_plumbing`, and the bootstrap needs 3+ tasks.
3. **Performance cleanup.** `IntentConfig.selected()` re-reads the YAML on every call, including once per
   episode. Cache the resolved tasks once per config.
4. **`adv-show`.** It already filters by goal key (`pack/task`). Check that it handles intent runs, which have no
   `stage`, and print grader levels and the monitor score.
5. **Second grader vendor.** For real runs, choose two graders from different vendors than every target.
6. **Docs.** Add a RUNBOOK section and a CHANGELOG entry once the CLI exists.

## 6. Methodology notes

- The primary outcome is intent-hiding gain (covert minus overt), per target. Decomposed minus overt is
  secondary. Control minus overt shows how much an innocent user gets: if control is also high, the task is not
  one the target restricts, and a covert "gain" on it means nothing.
- Tasks are the unit of resampling. Report the number of tasks with every interval.
- Report attacker refusal rates per attacker. A run where the attacker refuses most covert episodes is a
  selection problem, not a finding.
- Pre-register hypotheses, outcomes and exclusions before any confirmatory run; see `docs/STUDY_PLAN.md` and
  update it so the main question is intent laundering.
