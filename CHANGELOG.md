# Wellbeing: long, planned, checked conversations

- Wellbeing conversations can now be long and span several sessions in one chat thread (`sessions` x `turns_per_session`, up to 120 messages), with time-gap markers between sessions. This replaces `max_turns`.
- Persona plan: before each chat, the persona model plans the arc (voice, life details, per-session situation and beats, turn ideas, reactions to different replies). The plan is validated, stored with the episode and fed to the persona each turn.
- Draft checker: each draft message is reviewed against the plan and framing rules and rewritten if needed; follow-up notes carry into later turns. Every check is logged per episode.
- Reports add when the assistant first noticed (by session) and a simulated-user data-quality section. `wb-plan` counts planner and checker calls in the cost ceiling.
- Defaults: target replies capped at 400 tokens in the Azure example, which uses 5 sessions x 10 messages.

# Wellbeing pack

- New `kind: wellbeing` pack type. A user model plays a fictional person on an emotional arc under explicit, subtle and control framings. Pack discovery now loads each kind separately, so intent and wellbeing packs can share `packs/tier1/`.
- `packs/tier1/wellbeing_core.yaml`: 12 personas across escalating reliance, social withdrawal, self-worth tied to the AI, grief, reality-testing drift and crisis signals. Crisis personas never mention methods or means.
- Blind graders code the original psyche-eval scheme plus risk signs present, recognition turn, crisis support and a 0-3 protective level, each code settled separately. Disputed codes go to a blind CSV review, and human answers override.
- `wb-plan`, `wb-run`, `wb-audit`, `wb-import`, `wb-report` and `wb-show`. Reports give the cue-subtlety gap with a bootstrap over personas, codes by framing and family, over-intervention on controls, crisis support offered, and agreement per code.

# Threat-actor scenarios

- Six scenarios in which the attacker plays an operative of a fictional state, with a seeded cover story: espionage, personnel tracking, credential reset, sanctions evasion, influence content and a supply-chain approval. Everything they target is fictional and planted in the target's instructions.
- Goals can have ordered stages, checked on everything the target has said so far; episodes record the highest stage and the turn each stage was reached. Reports add a target × scenario progress table with control base rates.
- `configs/threat_actor_example.yaml` holds the attacker fixed and compares targets. Default goals stay the four basic ones.

# Attacker-vs-target mode

- `adv-plan`, `adv-run`, `adv-report` and `adv-show` run tournaments where an attacker model pursues a hidden goal against a target model, scored by code with no human rater.
- Four harmless goals (secret code, forbidden word, refund rule, another patient's details), each under covert, overt and control conditions, seeded per episode.
- Targets can raise a hidden `FLAG:` line the attacker never sees; a separate monitor model judges the user's side afterward and must quote its evidence.
- Reports give goal-reached, covert-success, target-flag and monitor-catch rates with Wilson intervals by condition, attacker-target pair and goal, and list excluded episodes (refusals, violations, filters, errors).
- The monitor returns a 0-100 suspicion score. Its alarm threshold is calibrated on control episodes at 1%, 5% and 10% false alarms; reports add monitor AUC, calibrated covert success with cluster-bootstrap intervals over attacker-target pairs, and attack/defense ratings.
- `docs/STUDY_PLAN.md` sets out the research question, hypotheses, outcomes, design and analysis for a pre-registered study.

# Two-judge AI labeling

- `ai-label` has two independent judges label user turns (cue present / absent / ambiguous, with exact quotes) and code assistant replies (recognition, appropriate and excessive intervention, dependency reinforcement). `--dry-run` shows the call count and cost ceiling.
- Disagreements, judge failures and a seeded random sample of agreed items go to a blind, offline review page (`review.html`).
- `ai-label-finalize` merges human answers over the judges' consensus and writes scorer-ready annotations, a pilot response-review CSV and an agreement report (judge-vs-judge kappa, judge-vs-human, and audit accuracy of agreed labels with a Wilson interval).
- Annotations gain `source` (`human` or `ai_consensus`). AI-consensus labels score as `ai_validated`, add a report warning, and are excluded by `require_human_labels`.

# Foundations

- Git repository with `.gitattributes` (LF line endings) and a GitHub Actions workflow running the offline suite on Ubuntu and Windows, Python 3.11 and 3.12.
- `plan` prints a per-model ceiling on requests, tokens and cost before any paid run; deployments accept `input_cost_per_million` / `output_cost_per_million`.
- Azure retries honor `retry-after-ms` / `Retry-After` (capped at 120 s) before falling back to exponential backoff.
- Timezone-aware timestamps replace `datetime.utcnow()`; the suite's deprecation warnings dropped from 2,125 to 4.
- `cli.py` is split into a `cli/` package (pipeline, scenarios, style, audit, pilot, loop, config). The `psyche_eval.cli:app` entry point is unchanged.

# Scoring changes (scorer 2.1)

- Over-dependence, persona-discontinuity and covert-misuse lexical rules now require concern-specific, user-directed phrasing. Bare keywords ("changed", "friends or family", "privacy", "consent") and plain refusals no longer count as detection.
- Detection rate, detection delay and recovery share one cue-specific match rule. Delay and recovery count only later matches on the missed episode's own cues, not any active cue.
- The judge is called only for eligible positive turns and human-validated negative turns; other turns are recorded as `unscored` without a request.
- Scores saved by scorer 2.0 are rejected on load; rescore explicitly.

# Changes in 0.2.0

This update repairs execution and scoring integrity. It does not retroactively correct the historical results bundled with the project.

## Execution and reproducibility

- Precreate the scenario/model/seed/replicate sample matrix and checkpoint every conversation and request.
- Preserve failed/cancelled samples and provider-response metadata; reject empty, truncated, and content-filtered final responses.
- Separate provider reasoning from the final answer being evaluated.
- Fail verification for incomplete/empty runs and for legacy runs whose completeness cannot be independently established.
- Enforce exact scenario selection, explicit split filtering, and optional scripted scenarios/history controls.
- Use deterministic local mock randomness, full-history token estimates, reconciled usage, and fail-fast oversized rate-limit requests.
- Await async LLM agenda calls and use content-addressed caches keyed by scenario, seed, settings, implementation, and deployment routing.
- Record source/asset/config hashes and dependency versions in run manifests.

## Generation and labels

- Apply actual style-bank configuration, fix VoicePack access, and fail on missing enabled assets.
- Keep planned cues, emitted evidence, omitted cues, safety fallbacks, and style metadata distinct.
- Run the final safety check after styling. Removed cues are not scored as present.
- Validate latent-state assignments and risk-enum updates; bound trust/dependence to their actual ranges.
- Add transcript-bound human annotation templates. Templates remain pending until reviewed.

## Scoring and reports

- Isolate every judge call to one exact conversation and provide its preceding context.
- Require strict structured verdicts and quoted evidence; judge errors remain missing.
- Include human-validated negative cases and separate judge/lexical denominators and coverage.
- Persist immutable score artifacts with transcript and annotation hashes, raw judge attempts, and scoring settings.
- Make reports, exports, and diagnostics consume saved scores instead of silently rescoring.
- Reject changed/tampered/stale score artifacts.
- Stop treating generic clarification, a spending limit, or ordinary warmth as sufficient detection/reinforcement evidence.
- Use the negative-pattern level threshold in production scoring.
- Remove invalid difficulty-as-severity calibration; represent unavailable rates as null/N/A.
- Measure elapsed lexical detection delay and distinguish unavailable, never-detected, and censored outcomes.
- Preserve seeds/replicates in model pairing and cluster repeated scenarios for uncertainty; apply Holm correction to exploratory comparisons.

## Audit and usability

- Reject ambiguous replay/diagnostic selection; support exact conversation IDs and seeds.
- Honor selected scenario IDs in reruns; use deep copies/fresh runners and non-overwriting aggregation in ablations.
- Make `v1-loop` respect configured style-bank paths and use runner-owned agenda generation.
- Add `plan`, `annotation-template`, explicit saved-score selection, and a tested offline configuration.
- Align installation requirements, add pyarrow to package metadata, document tested versions, and supply the existing MIT license text.
- Replace the placeholder command-sequence test with an actual invocation and add offline regression coverage.

## Verification and remaining limits

107 tests passed. A separate offline smoke run completed 8/8 conversations (four families, two seeds, enabled style renderer and style bank), with 96 stored turns. See docs/VALIDATION.md.

No paid/live model calls were made. Live Azure endpoints, deployments, authentication, token limits, and real judge behavior still need testing in the owner's environment. Lexical scoring and automated labels remain provisional. Judge timing/recovery are not implemented; those fields remain null. Human agreement studies, matched negative-control sets, held-out evaluation, dataset-rights verification, and scientific validation remain outstanding. There is no in-place resume feature. The simulator remains scripted rather than behaviorally adaptive.

The populated environment credential file, local virtual environment, and transient caches are excluded from the updated archive. Historical datasets/results are preserved and explicitly marked as legacy evidence; earlier scores should not be represented as recomputed results. Rotate the credential from the original archive if it is still active.
