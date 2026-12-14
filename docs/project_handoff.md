# DRiLL project handoff

DRiLL retrieves Vietnamese legal articles and uses the selected evidence for
citation-checked answers. The scientific evaluation uses articles (`aid`) as
the output unit and chunks as an intermediate representation. Read
[`AGENTS.md`](../AGENTS.md) for project conventions.

## Current starting points

| Task | Start here |
| --- | --- |
| Understand the pipeline and module boundaries | [Architecture](ARCHITECTURE.md) |
| See the maintained Kaggle training, submission and chat launchers | [Notebook index](../notebooks/README.md#start-here) |
| Choose the corpus and verify dataset identity | [Dataset and manifests](dataset.md#legal-rag-data-audit-and-versioning) |
| Reproduce locally or on Kaggle | [Execution](execution.md) |
| Read current baseline scores, evidence and the Phase 2 replay | [Current results](tables_experiment.md) · [Evaluation](evaluation.md#phase-2-baseline-replay) |
| Launch the legal QA interface | [Web demo](../demo/README.md) |
| Evaluate RAG or choose the next implementation phase | [Evaluation](evaluation.md#rag-evaluation-design) · [Roadmap](ROADMAP.md) |

The selected baseline uses fixed windows `448/64`, reference expansion off,
WRRF, cross-encoder checkpoint `1234`, LightGBM `enhanced_v2` and
Multiclass–Ridge selection. Its complete-results archive pins the actual
configuration. Use the corpus matching that archive when reproducing those
results. The local enriched corpus and the original benchmark are versioned
separately. [Experiment ledger](experiments.md#updated-practical-baseline-from-fixed-window-checkpoint-1234)

Report and slide materials are under `latex_docs/`. Earlier details of the
report edits and experiment handoff can be read with
`git show 35ad2ef:docs/project_handoff.md`.
