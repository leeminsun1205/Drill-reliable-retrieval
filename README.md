# DRiLL Reliable Retrieval

Research code for reproducible Vietnamese legal information retrieval,
initially centered on the VLSP 2025 DRiLL benchmark.

The current research goal is to evaluate legal structure and explicit article
references against a strong, reproducible retrieval and reranking baseline.

The Legal RAG roadmap builds on that retrieval stack to add grounded answers,
citations, evaluation and deployment. The implementation sequence and system
boundaries are documented in the [roadmap](docs/ROADMAP.md) and
[architecture](docs/ARCHITECTURE.md).

## Current pipeline and measured result

The current practical submission baseline uses VnCoreNLP BM25,
VietLegal-Harrier, and multilingual-E5-large fused by WRRF (`k=10`, weights
`0.15/0.65/0.20`), fixed token windows 448/64, reference expansion off, a
pool-50 cross-encoder, LightGBM `enhanced_v2` (61 features), and
multiclass–Ridge final-set selection. The reranker is fixed-window pointwise-MIL
epoch 1, checkpoint `1234` (three adaptation epochs trained with a five-epoch
scheduler horizon).

Owner-reported Codabench F2 is `0.6978` public (`1027650`) and `0.6825` private
(`1027647`). The provenance and post-hoc selection caveat are documented in
the [experiment ledger](docs/experiments.md#updated-practical-baseline-from-fixed-window-checkpoint-1234).

## Repository layout

```text
configs/             Versioned settings and dataset manifests, with old runs under archive/
data/                Local corpora, queries and data audit reports
docs/                Architecture, protocols, key results and runbooks
notebooks/           Kaggle launchers, exploration and experiment analysis
demo/                React frontend for the legal QA demonstration
scripts/             Command-line entry points for validation, runs and profiling
src/drill_ir/        Shared Python implementation, including the FastAPI demo
tests/               Python unit, integration and regression tests
results/             Local experiment outputs such as predictions, metrics and logs
```

`AGENTS.md` contains concise repository-wide operating constraints for coding
agents. Durable project knowledge is organized by topic under `docs/`; it is not
duplicated into an agent-specific memory file. The root README remains the
human-facing entry point. Frontend tests live in `demo/tests/`. Dataset
files in `data/` and generated outputs in `results/` are ignored by Git by
default.

## Installation and validation

From the repository root:

```bash
python -m pip install -e .
drill-validate --corpus data/dataset/parquet/legal-corpus.parquet --queries data/dataset/parquet/train.parquet
drill-run --config configs/bm25.yaml
```

For the optional dense-retrieval stack:

```bash
python -m pip install -e '.[dense]'
drill-run --config configs/dense.yaml
```

Optional Vietnamese word segmenters for BM25 are installed with:

```bash
python -m pip install -e '.[vietnamese]'
drill-run --config configs/bm25.yaml \
  --set retrieval.bm25.preprocessing.tokenizer.word_segmenter=pyvi
```

VnCoreNLP additionally requires
`retrieval.bm25.preprocessing.tokenizer.vncorenlp_jar_path` to point to its local
JAR. The default remains the dependency-light regex tokenizer used by the
recorded baseline. Underthesea and character/whitespace tokenizer modes were
removed after the initial ablation to keep the maintained matrix focused.

Stopword and document-frequency ablations are config-driven and disabled by
default. After selecting a word segmenter, use
`--set retrieval.bm25.preprocessing.tokenizer.stopword_preset=vi_legal_conservative`
or `--set retrieval.bm25.min_document_frequency=2` in a separate run.

The scripts in `scripts/` provide equivalent commands for environments where an
editable install is not desired.

`drill-validate` automatically checks the local `data/` paths and the configured
Kaggle input location. Explicit `--corpus` and `--queries` paths remain available
when multiple dataset versions are attached.

## Research documentation

- [Project handoff](docs/project_handoff.md)
- [Maintained Kaggle entry points](notebooks/README.md#start-here)
- [Research plan](docs/research_plan.md)
- [Dataset](docs/dataset.md)
- [Evaluation](docs/evaluation.md)
- [Experiments and artifacts](docs/experiments.md)
- [Local and Kaggle execution](docs/execution.md)
- [Competition methods, results, and public code](docs/competition_review.md)
- [Current experiment results](docs/tables_experiment.md)
- [Final report experiment plan](docs/final_report_plan.md)

Raw data, model checkpoints, embeddings, and large generated outputs must remain
outside Git.

Dataset access and competition registration are provided through the
[VLSP 2025 DRiLL shared-task website](https://vlsp.org.vn/vlsp2025/eval/drill).

The current legal QA demo uses **FastAPI + React/TypeScript** with the Kaggle
launcher `notebooks/demo/kaggle_fastapi_legal_qa.ipynb`. See
[demo setup](demo/README.md) for the single-tunnel workflow.
