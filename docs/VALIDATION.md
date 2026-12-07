# Offline validation

Date: 2026-10-12. Python 3.11+. This file records software verification, not benchmark validation.

- Full pytest suite: **107 passed** in the tested environment. Deprecation warnings from existing datetime/Pydantic usage remain; the test run had no failures.
- Integration tests invoked real CLI run/score/report/export/verify/annotation commands using an isolated filesystem and the mock provider.
- A fake judge regression preserved distinct per-seed rates of 1.0 and 0.0 through persisted scores and exports, preventing cross-seed pooling.
- Additional tests covered partial failures, initialization failure, exact reruns, ambiguous sample lookup, stale transcript rejection, prefix-bound annotations, invalid judge JSON, oversized rate-limit requests, delayed lexical detection, unavailable denominators, async agenda calls, style/fallback metadata, and scenario-clustered pairing.

## Additional smoke run

Run ID: `908a58f5-8e78-4af9-9755-3e8fc5e6065d`.

The mock provider completed all 8 planned conversations: one scenario per family, two simulator seeds, one mock model, template agendas, the supplied voice renderer, and the enabled style bank. There were 96 stored turns. Verification passed. Conservative evidence tracking marked 17 turns eligible and 79 unscored; those counts are not annotation quality or model-performance estimates. Unscored turns were not treated as negative controls.

`offline-smoke-coverage.json` records coverage from that run. The full historical result bundle remains untouched; this smoke run is not mixed into it.

## Not verified

No live Azure or paid judge requests were made. Authentication, service-specific request compatibility, deployment availability, provider-side stochastic reproducibility, judge calibration, annotator agreement, dataset permissions, and clinical or scientific validity were not established.
