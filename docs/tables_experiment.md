# Current DRiLL experiment results

This summary uses the selected checkpoint-1234 baseline and the Phase 2
replay. The baseline uses WRRF with VnCoreNLP BM25, VietLegal-Harrier and
multilingual-E5-large, fixed windows `448/64`, cross-encoder pool 50,
LightGBM `enhanced_v2` and multiclass–Ridge final selection.
[Baseline provenance](experiments.md#updated-practical-baseline-from-fixed-window-checkpoint-1234)

| Evaluation | Queries | Macro-F2 | Evidence |
| --- | ---: | ---: | --- |
| Persisted dev split | 438 | 0.69102 | Phase 2 replay of the saved nested-OOF decisions |
| Dev sensitivity subset | 437 | 0.69029 | Same decisions scored after excluding `qid=15952`, the dev query duplicated across train/dev |
| Codabench public | 312 | 0.6978 | Owner-reported submission `1027650` |
| Codabench private | 627 | 0.6825 | Owner-reported submission `1027647` |

The replay scores the historical retrieval artifact. Evaluation on the
enriched corpus requires a run with matching index and model inputs. The
Codabench scores serve as reported benchmark results. Development comparisons
use the persisted split. [Replay and ranking metrics](evaluation.md#phase-2-baseline-replay) · [Dataset versions](dataset.md#legal-rag-data-audit-and-versioning)

Use [evaluation.md](evaluation.md) for scoring rules and per-stage results,
[experiments.md](experiments.md) for experimental provenance, and
[execution.md](execution.md#replay-the-selected-baseline-and-profile-chat)
to reproduce the replay. Phase 3 verified the chat contract with simulated
generation. Quality and live latency measurements follow the RAG evaluation
roadmap. [Roadmap](ROADMAP.md)

## Historical report tables

The original R1–R9 report tables, slide mapping and 21-table catalog are
available in Git at `35ad2ef`. Use that snapshot when reproducing the archived
report. The experiment ledger retains the comparison protocols.

```bash
git show 35ad2ef:tables_experiment.md
git show 35ad2ef:tables_experiment_catalog.md
```
