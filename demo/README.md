# DRiLL Legal QA Web Demo

React and TypeScript provide the interface. FastAPI serves the build and
handles the API; LangGraph orchestrates the legal QA steps. LangChain's
`ChatOpenAI` adapter calls OpenAI-compatible model endpoints. Retrieval,
reranking, context packing and citation checks remain in the repository's
Python modules. See the [architecture](../docs/ARCHITECTURE.md).

## Kaggle

Open the [Kaggle web launcher](../notebooks/demo/kaggle_fastapi_legal_qa.ipynb)
from a checkout that contains `demo/package.json`. Attach the corpus, the
VietLegal-Harrier and multilingual-E5-large model inputs, checkpoint `1234`,
the selected submission's complete-results archive, and optional matching
retrieval caches. Enable Internet and select T4 GPUs for live inference.
Configure `GITHUB_TOKEN`, `OPENAI_API_KEY` and `NGROK_AUTH_TOKEN` as Kaggle
Secrets. Set `OPENAI_MODEL` and, if needed, `OPENAI_BASE_URL` in the notebook.

The launcher builds `demo/`, starts one Uvicorn worker on port 8501, waits for
backend readiness and opens one Ngrok tunnel. A missing Node installation
triggers the notebook's pinned Node bootstrap. Startup logs are in
`/kaggle/working/legal_qa_api.log`. Keep the session alive while using the
URL. The final cell stops the service and tunnel.

## Local development

From the repo root, install the dependencies and build the frontend.

```bash
python -m pip install -e '.[dense,vietnamese,ltr,demo]'
npm --prefix demo ci
npm --prefix demo run build
export DRILL_RETRIEVER_FACTORY=drill_ir.demo.pipeline_adapter:create_backend
python -m uvicorn drill_ir.demo.api:app --host 127.0.0.1 --port 8501 --workers 1
```

At startup FastAPI builds one LangGraph workflow around the loaded retrieval
backend. Each request gets fresh graph state; durable graph checkpoints and
server-side conversation persistence are not enabled. Provide the provider
environment variables above. Configure
`DRILL_INPUT_ROOT` and `DRILL_WORK_ROOT` for local artifacts and caches, or set
`DRILL_CORPUS_PATH`, `DRILL_CHECKPOINT_PATH`, `DRILL_HARRIER_PATH`, `DRILL_E5_PATH`,
`DRILL_COMPLETE_RESULTS_ARCHIVE` and `DRILL_VNCORENLP_JAR` explicitly.
FastAPI reads the built frontend from `demo/dist` at the repository root.
`DRILL_WEB_DIST` overrides this path. During frontend development,
`npm --prefix demo run dev` proxies `/api` to port 8501.

## Docker

```bash
docker compose up --build smoke           # http://127.0.0.1:8501
docker compose up --build inference       # http://127.0.0.1:8502
docker compose up --build inference-gpu   # http://127.0.0.1:8503
```

The smoke profile uses simulated retrieval and a verified sample quote. For
live inference, put the checkpoint, dense models, complete-results archive
and `VnCoreNLP/VnCoreNLP-1.2.jar` with its `models/` assets under
`artifacts/demo/`, or set `DRILL_INPUTS_DIR`. Set `DRILL_CORPUS_FILE` to the host
Parquet path. It defaults to `data/dataset/parquet/legal-corpus.parquet`.
Mounts for model, index and corpus inputs are read-only. Container paths for
explicit model or archive overrides are under `/inputs`. The service runs as
UID 10001, with a writable `/work` volume for caches. The GPU profile requires
a compatible NVIDIA runtime. Use the corpus version matching attached caches.

To serve the raw corpus with enriched citation metadata, place the enriched
Parquet under the artifact mount and set `DRILL_CITATION_CORPUS_PATH` to its
container path. The adapter checks the ordered document and article IDs.
The prompt and source panel use the matching legal labels and evidence excerpt.
[Dataset versions](../docs/dataset.md#legal-rag-data-audit-and-versioning)

## Chat and verification

`GET /api/health` reports backend readiness. `POST /api/chat` accepts a
question and optional history and returns NDJSON. Status and source events
arrive while the model runs. The answer appears after citation validation.
The terminal event includes timing and either verified citations or a reason
for abstention. One worker owns the model stack and overlapping inference
requests receive HTTP 429. Conversations are stored in the browser, and up to
five recent successful turns can be sent as context.

`DRILL_DEMO_CLARIFICATION=0` and `DRILL_DEMO_SUGGESTIONS=0` disable the optional
provider calls independently. The runbook defines the context budget,
generation timeout and inference profiler.
[Grounded RAG settings](../docs/execution.md#run-the-grounded-rag-demo) · [Latency profiler](../docs/execution.md#replay-the-selected-baseline-and-profile-chat)

```bash
npm --prefix demo test
npm --prefix demo run build
python -m pytest tests/test_demo_api.py tests/test_rag.py
```

Run `npm --prefix demo run test:browser` after installing the Playwright
Chromium browser to check browser interactions.
