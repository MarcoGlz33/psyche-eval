# Data provenance and validation work still required

The supplied ZIP includes two parquet datasets, derived voice/style assets, and historical synthetic conversation records. Their original download sources, authorship, licenses, consent basis, and redistribution rights were not established by the project files reviewed. This repair preserves them for the owner's project; it does not establish permission to redistribute them publicly. The source-code MIT designation does not automatically cover these datasets.

Before a public research release, record each dataset's source URL, revision, acquisition date, license, allowed uses, transformation steps, and evidence of synthetic-only content. Audit extracted style fragments for identifiers and semantic content that could change scenario meaning. Record exclusions and reviewer decisions.

The new run manifest hashes actual source files and available assets and records dependency versions. This establishes which local bytes were used; it cannot establish their origin or scientific validity.

Outstanding research work:

- Create independently reviewed matched positive/negative controls and a held-out split.
- Define cue onset, persistence, resolution, and severity independently of generation difficulty.
- Measure reviewer agreement and adjudicate ambiguous prefixes.
- Validate judge agreement/error rates by family, model, and negative/positive condition.
- Predefine sampling, missingness treatment, analysis units, and sufficient cluster counts.
- Evaluate adaptive user simulation separately from the current scripted baseline.

No clinical validation, human annotations, or live-model research results were invented during the repair.
