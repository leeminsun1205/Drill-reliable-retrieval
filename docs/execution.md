# Local and Kaggle execution

## LightGBM feature-input contract update (2026-11-05)

New LightGBM runs exclude four reference-provenance columns by default: the
two-dense enhanced_v2 input is 57 columns (base/enhanced-v1/v3: 15/37/65).
The wrappers `scripts/run_lightgbm_fusion.py`,
`scripts/evaluate_lightgbm_fusion.py` and
`scripts/evaluate_lightgbm_dev_artifacts.py` expose
`--include-reference-features` solely for historical 61-column reproduction.
Train/dev/inference must use the same ordered feature names. Saved model files
are not rewritten; the shared demo adapter checks and reproduces the serialized
57- or 61-column contract. Other dimensions still fail validation.

Use a fresh output directory when refitting the 57-column model; old result
archives retain their original dimensions and scores. No new training/evaluation
was executed in the migration. In presentation wording, **Article window** is
the existing `token_window` representation with budget 448 and overlap 64;
this naming change does not alter preprocessing or embeddings.


## Intended workflow

Git is the source of truth. The normal workflow is:

1. develop and run lightweight checks locally;
2. commit and push the reproducible code and configuration;
3. clone or update the same repository in Kaggle;
4. attach the dataset through Kaggle inputs;
5. invoke repository scripts rather than reimplementing pipeline logic in the
   notebook;
6. save small metrics and provenance for later review, while keeping large
   embeddings and checkpoints outside Git.

Kaggle notebooks should be thin launchers: install dependencies, resolve input
and output paths, call scripts, and display or export results. Core research
logic belongs in `src/drill_ir/`.

Local experiment configs resolve the enriched corpus and labeled queries
in `data/dataset/parquet/`. Reproduce historical benchmark runs by passing
the original corpus explicitly with `--corpus-path`. To run the enriched
version on Kaggle, attach its Parquet export and pass the attached path.
The resolver also checks legacy local paths and Kaggle input locations.
Source and article-metadata commands use the editable JSON corpus and the
UTF-8 texts in `data/laws/`. See [the local data layout](dataset.md#local-dataset-layout).

The Legal RAG audit on 2026-12-03 observed 22 GiB of host RAM, about 4.4 GiB
available, and nearly full swap. GPU availability and remote checkpoint access
were unverified. The Python test run excluding `tests/test_demo_api.py` passed
284 tests and 14 subtests. The separate API suite exceeded the audit timeout.
Full-model serving and generator integration were outside that check. Prefer
fixture tests, saved-artifact replay and CPU smoke for local iteration. Reserve
Kaggle GPU sessions for measured runs and keep the same repository entry
points. [Legal RAG roadmap](ROADMAP.md)

Notebook entry points are organized by lifecycle under `notebooks/`:
`preparation/` builds reusable artifacts, `experiments/` contains controlled
report experiments, `submission/` contains frozen test inference,
`diagnostics/` contains non-reportable runtime checks, and `training/deferred/`
contains preserved but unselected training paths. Historical notebooks are
grouped by the same stages under `notebooks/archive/`; transitional notebooks
remain under `notebooks/temp/`. The authoritative index is
`notebooks/README.md`.

## Validate a pinned dataset snapshot

Run from the repository root with the enriched JSON/Parquet and query files
available. The manifest command returns JSON and exits nonzero for an input
hash, schema or integrity failure. Local raw, review reports and the saved split
archive are checked when attached. Their individual file statuses distinguish
verified files from unavailable inputs.

```bash
python scripts/validate_data.py --manifest configs/data/drill_v1.json
```

Use `--corpus` and `--queries` for different mount paths of the same enriched
Parquet and train files. Use `--corpus-json` for the enriched JSON mount,
`--raw-corpus` for a separate original benchmark file, and `--split-dev-qids`
for the extracted split JSON when the archive is unavailable. Each explicit
path is checked against the same pinned hash. The official raw file can also
be placed in `data/dataset/raw/` or attached at the pinned Kaggle path.

After attaching both enriched formats in a Kaggle notebook, use the same
script. The train and public/private query paths have pinned Kaggle fallbacks
in the manifest.

```python
!python scripts/validate_data.py --manifest configs/data/drill_v1.json \
  --corpus /kaggle/input/your-enriched-dataset/legal-corpus.parquet \
  --corpus-json /kaggle/input/your-enriched-dataset/legal-corpus.json
```

The file-only validation entry point remains available via `--corpus` and
`--queries` for other corpus/query versions. Use the manifest path for file
identity, cross-format and split provenance checks. [Dataset versioning](dataset.md#legal-rag-data-audit-and-versioning)

## Replay the selected baseline and profile chat

The checkpoint-1234 complete-results archive contains the selected retrieval
config, provenance and saved rankings. The replay uses the saved candidate
sets and query split. It reconstructs the small final-policy heads from saved
rankings and writes aggregate and per-query diagnostics. Neural model inference
is a separate run. The corpus check confirms that all ranked IDs resolve in the
supplied corpus. [Measured replay](evaluation.md#phase-2-baseline-replay)

```bash
python scripts/audit_report_errors.py \
  --archive results/pool50_fixed448_refoff_epoch1_ckpt1234_r3_retuned_multiclass_ridge_submission_complete_results.tar.gz \
  --queries data/dataset/parquet/train.parquet \
  --corpus data/dataset/parquet/legal-corpus.parquet \
  --exclude-dev-qid 15952 \
  --output-dir results/phase2_baseline_replay
```

For a live run, use the corpus matching the frozen retrieval caches. The demo
reads citation labels from that corpus by default. For historical retrieval
on the raw corpus, set `DRILL_CITATION_CORPUS_PATH` to the enriched Parquet and
`DRILL_CORPUS_PATH` to the original Parquet. The demo validates the ordered
document/article mapping across both files before joining labels by `aid`.
Cache fingerprint checks validate the actual indexed text and ID order. The
archive SHA-256 identifies its extracted artifact directory.
[Demo setup](../demo/README.md)

The chat terminal event includes server `timing` in milliseconds. It records
scope, rewrite, clarification, retrieval, generation and suggestions. The
saved-pipeline adapter adds first stage, chunk candidates, rerank, LightGBM
features/scoring and cardinality stages. The parent retrieval duration includes
its nested stages. A cold rerank can include lazy model loading. Generation is
wall time while the response streams and can include client backpressure.
`first_answer_delta_ms` starts before scope routing. `generation_first_delta_ms`
starts at the call to generate. These fields time the first text delta. The
profiler separates answer timing from clarification, no-evidence, direct
replies and error counts.

```bash
python scripts/profile_demo.py --url http://127.0.0.1:8501/api/chat \
  --queries data/dataset/parquet/train.parquet --warmup 2 --limit 20 \
  --output results/demo_latency.json
```

For the Kaggle demo running on port 8501 in the same session, run from the
repository root and adjust mounts as needed.

```python
!python scripts/profile_demo.py --url http://127.0.0.1:8501/api/chat \
  --queries /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet \
  --warmup 2 --limit 20 --output /kaggle/working/demo_latency.json
```

The profile sends sequential requests with empty history and stores QIDs,
outcomes and timings. Each timing has a sample count and P50/P95/P99 for
measured answer turns. Warm-up requests use separate queries before the
measured sequence. Provider token timing, TPOT, throughput under concurrent
demand and GPU utilization are Phase 7 work.

Phase 2 smoke verification used FastAPI with simulated retrieval and generation
to check the profiler output. The real checkpoint and model weights were
unavailable in the local workspace, so there is no live model latency result
for this phase. The Python suite passed 308 tests and 14 subtests with a
test-only periodic event-loop wakeup for the local sandbox. The frontend tests
and production build also passed.

## Verify the in-memory LTR path

The online adapter supplies live ranking records directly to the shared
feature builder. The offline artifact wrapper reads the same inputs from
JSONL. Verification used the selected checkpoint-1234 archive and its 438
dev queries. The original JSONL builder, current JSONL wrapper and current
in-memory builder run one query at a time produced identical feature names,
matrix values, labels, rankings and ID alignment for all 18,468 article rows
in both 57- and 61-feature schemas. LightGBM 4.7.0 with the archive's 61-feature
model produced identical scores, ranked IDs and Multiclass–Ridge selections.
This verification replays saved candidates. Latency with live GPU retrieval
requires the deployed models.
[Baseline replay inputs](#replay-the-selected-baseline-and-profile-chat)

## Run the grounded RAG demo

The existing FastAPI/React entry point uses the Phase 3 answer pipeline with
the frozen retrieval and reranking artifacts. Follow the [demo setup](../demo/README.md)
for model mounts, corpus and frontend. Configure the generation provider with
`OPENAI_MODEL`, `OPENAI_API_KEY` and optional `OPENAI_BASE_URL`. The adapter
uses LangChain `ChatOpenAI` against a streaming Chat Completions endpoint that
supports `max_tokens` and a terminal `stop` finish reason. Scope, rewrite,
clarification, suggestions and answer generation use this same adapter and
environment configuration. LangGraph runs the legal QA stages after FastAPI's
scope preflight.

| Environment variable | Default | Behavior |
| --- | ---: | --- |
| `DRILL_RAG_CONTEXT_TOKENS` | 8192 | Combined input and output budget. Set this within the provider's configured context window. |
| `DRILL_RAG_OUTPUT_TOKENS` | 768 | Reserved for output and sent as `max_tokens`. |
| `DRILL_RAG_TIMEOUT_SECONDS` | 45 | LangChain model I/O timeout and a wall-clock deadline checked as stream events arrive. Automatic model retries are disabled. |

Input packing uses a conservative UTF-8 byte-based estimate with fixed
chat-template overhead. The estimate covers system instructions, question,
standalone rewrite, labels, evidence and complete history turns. Evidence is
packed in final ranking order, then recent history is included if it fits.
The server reports the estimate as `estimated_input_tokens`.

FastAPI emits `evidence` with the text that goes to the model, `chunk_id` when
available and zero-based, half-open Unicode character offsets from the indexed
article. The terminal event reports `citations` with quote offsets or a
machine-readable abstention `reason`. A provider failure produces `error`.
The provider streams internally and the server releases one checked answer
delta after verifying the citations. Status and evidence still arrive as
NDJSON events while generation runs. `provider_first_delta_ms` measures the
first model text seen by the adapter. `generation_first_delta_ms` measures
the first verified answer released to the frontend.

For a local packaging smoke with a simulated provider and validated quote,
run the existing `docker compose up --build smoke` entry point. For live
retrieval, mount the selected checkpoint and matching index inputs. Treat
synthetic smoke results as a contract check. Quality, citation coverage and
live end-to-end latency require runs on that deployment.

Phase 3 verification passed 321 Python tests and 14 subtests with the same
test-only event-loop wakeup, an in-process smoke of the FastAPI packaging app,
the frontend tests and the production build.

The 2026-12-04 real-provider smoke reached the local Ollama OpenAI-compatible
endpoint with `llama3.2:1b`. The initial model load reported 1.3 GiB required
with 1.2 GiB available. A retry with a smaller context began loading weights
and exceeded the 85-second smoke limit. Both runs ended before any generated
text was observed. Provider success and live latency remain unmeasured.

## Kaggle setup

### FastAPI + React legal QA demo (default, 2026-11-07)

Use `notebooks/demo/kaggle_fastapi_legal_qa.ipynb` and
`demo/README.md`. React/TypeScript is built with `npm ci` and
`npm run build`; FastAPI serves the build and streamed `/api/chat` responses
through one Ngrok tunnel on port 8501. Node.js >=20.19 or >=22.12 with npm is
used when available; otherwise the launcher bootstraps pinned Node.js 22.16.0
with archive checksum verification. Python dependencies are in `.[dense,vietnamese,ltr,demo]`.
The notebook waits for model readiness before exposing the tunnel; keep the
Kaggle session alive. This remains temporary demo hosting.

The backend lives in `src/drill_ir/demo/` and serves the React build from
`demo/dist`. Run one Uvicorn worker to load models once. Overlapping chat
requests receive HTTP 429. The Kaggle preflight and web process resolve the
same extracted artifact directory using the archive SHA-256. See the demo
README for endpoints, setup and limitations.

The current default runtime directory is `/kaggle/working/drill_legal_qa`.
`DRILL_WORK_ROOT` can point to a previously prepared cache directory. Update
an existing Kaggle checkout to the target revision before running the new
launcher so it can find `demo/package.json`.

After moving the web application to `demo/`, local verification passed 321
Python tests and 14 subtests, frontend tests and the Vite build. The Docker
smoke profile served the frontend, reported readiness and returned a citation
from simulated generation. The maintained Kaggle training, submission and
web launchers passed cell syntax and repository path checks. Live GPU
training and inference still require a run with the attached Kaggle inputs.

The initial web migration passed API contract tests with injected retrieval
and generation and validated the web launcher cell syntax. `npm ci` from the saved lockfile and
`npm run build` passed (TypeScript checking and Vite production bundling). A
TestClient smoke check served the actual built index/static assets, health,
and streamed chat through FastAPI with an injected backend. The test stack
emitted one Starlette deprecation warning about the httpx TestClient transport;
no checks failed. Full model inference and the public Kaggle tunnel still
require validation in the execution environment.


### Docker demo

The repository Dockerfile builds React in a separate stage and serves it
through one FastAPI process. Compose provides a CPU packaging smoke test
with simulated providers, CPU inference and NVIDIA GPU inference.
Corpus and model artifacts are mounted read-only, while an inference volume
holds caches and extracted artifacts. See the [Docker demo instructions](../demo/README.md#docker).

### LangGraph workflow used by FastAPI

The `demo` extra now includes LangGraph 1.2.25 and `langchain-openai`. FastAPI
builds the workflow once after loading the retrieval backend. Scope
classification remains a FastAPI preflight so its existing HTTP 503 behavior
is preserved; the graph receives that intent and controls the subsequent
legal QA stages.

```bash
python -m pip install -e '.[demo]'
python -m pytest tests/test_demo_api.py tests/test_demo_langgraph.py tests/test_rag.py
```

The graph runs query rewriting, clarification, retrieval, context packing,
answer generation, citation validation and optional suggestions. It calls the
existing retrieval backend, shared RAG functions and latency tracker; it does
not add checkpoint persistence. Tests use injected backends and providers. See the
[LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
and [custom streaming](https://docs.langchain.com/oss/python/langgraph/streaming#custom-data).

LangChain handles chat-model calls through `ChatOpenAI`; prompt text and output
validation remain in the project modules. This is a serving-only integration;
training, retrieval experiments and benchmark result artifacts do not use
LangChain or LangGraph. Live model quality and latency still require a run with
the serving backend and configured provider.


### Question scope routing (2026-11-08)

The FastAPI demo routes questions before retrieval. Exact common greetings and
identity/capability questions receive a fixed introduction without an API call.
Other messages are classified as LEGAL, INTRO, OUT_OF_SCOPE or CLARIFY by a
non-streaming Chat Completions call using the existing OPENAI_MODEL,
OPENAI_API_KEY and optional OPENAI_BASE_URL. This is a demo behavior requested
by the owner, not a research retrieval method or evaluation filter.

INTRO receives the fixed Vietnamese legal-assistant introduction; OUT_OF_SCOPE
receives a fixed scope refusal; CLARIFY asks for a specific Vietnamese legal
question. These responses contain no retrieved evidence and invoke neither
retrieval nor answer generation. They can work even when retrieval startup
failed. Only LEGAL proceeds through the frozen retrieval/answer pipeline.
A legal situation without legal keywords (for example unpaid wages) should be
classified by meaning; mentioning "law" alone is not sufficient. Mixed identity
and substantive legal questions are instructed to take the legal route.

Classification uses a 30-second request timeout with no retries. Empty,
unrecognized labels or API errors return HTTP 503 without retrieval; they do
not misreport an infrastructure failure as an off-topic question. This adds
one model call and latency/cost for questions outside the exact small-talk
shortcut, including legal questions. The model identifier is unchanged; no
confidence threshold is inferred from LightGBM scores. Answer instructions
also reinforce the Vietnamese-law scope.

Validation: 18 local contract tests passed using fake classifier/model responses
and retrieval backends. These verify routing, fixed replies, no retrieval on
blocked messages, and existing streaming/error behavior. They do not measure
semantic classification accuracy or resistance to adversarial instructions.
Live classification, provider compatibility and false refusal rates remain
unmeasured. The FastAPI demo applies this router before retrieval.

### Five-turn conversation memory (2026-11-08)

The FastAPI demo accepts optional `history`, up to five completed question/answer
pairs. React sends the latest five successful turns; each historical answer is
capped at 6,000 characters and each question at 10,000. Older chat remains
visible. The workspace update below persists full conversations across refresh
on the same browser origin; “Cuộc trò chuyện mới” starts empty model context.
The server stores no conversation between requests; clients remain isolated.

Scope classification receives history. Legal follow-ups use one additional
Chat Completions call with the same configured model to resolve a standalone
query before retrieval/reranking; requests without history use the original
question. The answer prompt receives the original question, history and current
evidence, and explicitly forbids treating old answers as legal evidence.
Resolution uses a 30-second timeout/no retries; empty or oversized output fails
without silently falling back to an ambiguous query. No model is substituted.
See `demo/README.md` for API limits and costs. These changes affect demo
inference only; experimental scripts, split IDs and metrics remain unchanged.
Validation: 29 demo contract tests passed with injected API/model responses,
and TypeScript/Vite production build passed. Tests cover history bounds,
session isolation, context routing, query resolution and answer-message
construction; they do not measure live semantic accuracy or retrieval gains.
The test stack retains the existing Starlette/httpx deprecation warning.

### Interactive workspace, related questions and clarification (2026-11-08)

The default FastAPI/React demo now persists up to 30 named conversations in
browser localStorage, including answers and retrieved source text. Only the
active conversation's last five successful turns become model context. Refresh
restores history; interrupted turns are marked failed and excluded. New Ngrok
hostnames have separate browser storage. No shared backend session or database
was introduced. Storage failure is reported without blocking chat.

The UI supports rename/delete (with confirmation), Markdown export, copy,
retry, edit with later-turn truncation, welcome examples, status/elapsed time,
scroll-follow control and retrieved-citation buttons. Sources remain hidden
until selected, opening alongside chat or in a mobile overlay. Original source
text and `aid` mapping are preserved; no current-validity claim is inferred.

Legal turns now have an independent clarification check after contextual query
resolution. Essential missing details can produce a short question and full
question choices without retrieval. Successful answers with sources request
three distinct related questions, validated as JSON before showing clickable
buttons. Suggestion failure keeps the answer and emits a warning. Invalid clarification format/schema now returns a fixed request for more
details, without retrieval; provider/network failure still reports an error. The helpers use the same
configured model/endpoint with 20-second timeout/no retries; they add calls,
latency and cost. Disable independently via DRILL_DEMO_CLARIFICATION=0 and
DRILL_DEMO_SUGGESTIONS=0. Both default to enabled in the demo only.

Recognized provider model/auth/quota/timeout errors now produce actionable UI
messages without exposing raw provider responses, keys, or filesystem paths.
See `demo/README.md` for event fields, test commands and browser-storage
limits. Research experiments, data, split IDs and metrics are not modified.
Validation: 40 Python demo contract tests and five frontend state tests passed.
The TypeScript/Vite build passed. Chromium headless checks passed for
clarification choices, suggested-question submission, citations/source panels,
clipboard, edit truncation, retry, rename, reload persistence, Markdown export,
delete, scroll controls and 390-pixel mobile layout. Desktop/mobile screenshots
were visually inspected; screenshots are ignored under results/demo_ui_checks/.
Browser checks mock API responses and do not run models. The existing
Starlette/httpx deprecation warning remains. An initial test caught and fixed
an event-field naming collision; final checks passed. Model-based clarification
accuracy, related-question quality, provider JSON compatibility and live Kaggle
performance have not been measured.

### First-question latency diagnostic (2026-11-08)

Code inspection confirms that `build_reranker` creates an
`HFCrossEncoderScorer` with `_model=None`; actual tokenizer/checkpoint loading
occurs in `_load()` on first scoring. Constructing the demo backend therefore
does not imply that the first reranking forward pass has already run. There
is currently no explicit full-pipeline warm-up before API readiness. Dense
encoding also has lazy model loading; whether startup has already exercised it
depends on cache/index paths. Cold-start loading/initialization can therefore
be charged to the first question. This is a code-level diagnosis, not a measured
latency breakdown of the owner's current Kaggle session.

With default interaction helpers enabled, a no-history legal answer uses
sequential scope and clarification calls before retrieval/answer generation,
then a suggestion call after the answer. Suggestions delay completion but not
the first answer token. History adds query resolution. Stage timings are needed
to attribute a live delay to model loading versus the provider. Moving a
retrieval-only warm-up before readiness would move cold-start cost to startup,
not eliminate it; it must not send a paid answer API request or change research
retrieval settings.

### Owner-reported DataParallel OOM diagnostic (2026-11-08)

The supplied Kaggle traceback fails during `DataParallel.replicate` /
`broadcast_coalesced`, requesting 982 MiB on GPU 0 with only 354.81 MiB free.
The same PID reports approximately 14.21 GiB total device memory in use but
PyTorch allocated/reserved memory of 2.12/3.09 GiB; reserved includes allocated.
GPU 1 still has approximately 12.05 GiB free. This establishes a GPU-0 memory
bottleneck, not an aggregate shortage across both devices or a legal-question
scope/API failure. These are owner-supplied runtime values, not a new local run.

Code inspection shows the demo sets dense encoder runtime to CPU but does not
explicitly override all dense search-device settings inherited from the saved
archive. FAISS search placement is independent: `device=auto` resolves to GPU 0
when GPU FAISS is available, and explicit CUDA placement creates GPU resources
and copies the flat index. GPU indexes/resources are a plausible explanation
for much of the same-process memory outside PyTorch's allocator, not confirmed
by the traceback alone. Inspect the saved dense/profile search config and
resolved index devices to verify. Moving dense indexes to CPU RAM is a likely
mitigation if GPU indexes are present; model replication on a memory-constrained
primary device and remaining CUDA consumers must still be checked. Reducing
batch size or changing allocator flags alone does not establish a fix for an
OOM in parameter broadcast. No runtime placement change or GPU validation was
performed as part of this diagnostic.

### Source-panel scrolling and welcome example (2026-11-10)

The welcome grid now uses a military-service deferment question instead of
traffic. Opening the source list resets its own scroll position to the top;
clicking a later citation aligns that article's heading near the panel top.
The UI no longer calls scrollIntoView on an entire source section. Source
position is set only when the user changes the source selection, independently
of the chat's bottom-follow behavior. Long-article browser regressions passed
for first-source opening, later-citation alignment and source-list reopening,
including the mobile overlay; the TypeScript/Vite build also passed. These
checks use mocked evidence, not live legal inference.

### Invalid provider JSON in clarification (2026-11-10)

The owner supplied a JSONDecodeError at json.loads in the clarification helper,
before retrieval. The provider response content was not supplied; the log does
not distinguish prose, whitespace or another invalid JSON format. The shared
interaction parser now accepts one valid JSON object wrapped in a BOM, code
fence or prose, while rejecting malformed, multiple/ambiguous objects and arrays.
Raw provider output is not displayed or logged by the new parser.

Clarification format/schema errors now complete the turn with a fixed request
for more details, empty choices and no retrieval. This explicitly supersedes
the prior format-error behavior that failed the whole turn; it does not assume
that the user's original question was incomplete. Auth/network errors remain
errors. Suggestions use the same parser and retain the existing nonfatal
warning on invalid output. No model/endpoint substitution, extra API call,
retry or experimental retrieval change was introduced. Live provider response
quality remains unmeasured. Validation: 62 demo contract tests passed with
mocked providers; the existing Starlette/httpx deprecation warning remains.

### Intermittently locked UI controls (2026-11-10)

A local HTTP/browser regression reproduced the frontend staying busy after a
protocol done event while the HTTP response body remained open. The frontend
now treats done as completion and cancels the reader/connection without waiting
for EOF. A 90-second no-data watchdog covers header and body waits and unlocks
the client on stalled connections; valid progress/data resets the timer. This
is not a total processing-time limit and does not warm up the lazy models.

Only starting another AI request is blocked during a tab's existing request.
Browsing/new conversations, rename, delete confirmation and source controls
remain responsive. The composer adds Dừng; deleting the running conversation
aborts its client request. Background response updates remain bound to the
originating conversation ID. Modal close buttons, Escape and backdrop dismissal
are supported. Partial stopped/timeout answers are excluded from history context.
Server inference may finish an already-running GPU step before releasing its
lock; a newly submitted request may still get 429 during that cleanup.

Streaming no longer serializes full localStorage history on every chunk:
a 750-ms quiet-period save, completion flush and pagehide flush reduce synchronous
main-thread work. Stable Markdown citation renderers avoid remounting buttons
on every streamed update. No overlay-obstruction cause was established from
the user's report; the regression specifically confirmed the request-state bug.

Validation: TypeScript/Vite build, the existing desktop/mobile browser checks,
and new real-local-HTTP interaction regressions passed. The new checks cover
open bodies after done, stalled requests, navigation/rename/X/source close,
manual stop, deleting a running conversation, bounded storage writes and idle
timeout. All server data are test fixtures, with no model/provider calls.
Research retrieval behavior and metrics remain unchanged.


### Persistent-demo GPU placement fix (2026-11-11)

The owner's first-query log shows approximately 11 GiB in the same process on
GPU 0 before reranker loading, while PyTorch allocated/reserved are zero;
a later DataParallel broadcast fails on that device despite GPU 1 being free.
This confirms per-device headroom is the problem. It does not identify all
non-PyTorch allocations. The local selected archive inspected in this task
already has base FAISS search device=cpu and no profile override; therefore
GPU FAISS allocation in the owner's attached runtime remains a hypothesis,
not a confirmed explanation of all 11 GiB.

The demo now explicitly pins base and all profile dense search devices to CPU,
independently of the existing CPU encoder placement, to prevent an attached
GPU-capable FAISS/config override from allocating indexes on CUDA. CPU FAISS
index construction was sanity-checked locally with no GPU resource object.
CPU RAM demand can increase when the former placement was GPU.

Immediately after the first dense retrieval and before lazy reranker loading,
the demo snapshots free VRAM and selects devices with at least 6 GiB free.
Two eligible GPUs retain DataParallel (freer GPU first); one uses that GPU
without DataParallel; none uses CPU. Six GiB is a conservative operational
headroom threshold, not a measured guarantee of peak model memory. For the
owner's supplied [3.52,14.46] GiB free snapshot the selector chooses cuda:1.
The choice and free-memory snapshot are logged under
`demo_reranker_placement_after_retrieval`. It is selected once per process;
other processes can still consume VRAM later. Restart the app after OOM to
apply a fresh placement. No already-loaded model is silently moved or replaced.

Checkpoint, chunking, budgets, WRRF weights, scoring length and batch size 8
are retained; GPU paths keep their existing fp16 inference setting, CPU uses
its standard non-CUDA path. CPU/GPU floating-point/tie behavior is not asserted
bitwise identical. Research configs and experimental measurements are unchanged.
FastAPI shutdown now invokes backend.close to release index/model resources.
CUDA OOM has a dedicated UI message. The position_ids unexpected-key warning
was followed by successful dense encoding in the supplied log and is not the
reported fatal exception.

Validation: 78 demo contract tests passed, including the supplied free-memory
snapshots, two/one/no-GPU placement, profile override safety, loaded-model
relocation rejection and shutdown cleanup. A real tiny CPU FAISS index was
constructed successfully without GPU resources. No live Kaggle/CUDA run was
available; full-corpus CPU RAM use and live OOM recovery remain unverified.
The existing Starlette/httpx test deprecation warning remains.

### HTML response mistaken for JSON (2026-11-11)

The owner reported Unexpected token '<' / <!DOCTYPE on a greeting. This means
an HTML document reached a JSON parser; it does not establish a model/GPU error
or prove a particular Ngrok cause without HTTP status/response details.
The frontend now validates chat Content-Type, retains structured JSON HTTP
errors, and maps HTML/invalid stream responses to actionable API/tunnel errors.
Health/chat requests carry the client-side ngrok-skip-browser-warning header
from the official Ngrok free-plan documentation. An offline backend, wrong
port, stale domain or quota issue must still be resolved separately.
Fourteen frontend tests passed, including HTML HTTP 200/404/502/503, corrupt
JSON error bodies and malformed NDJSON; the TypeScript/Vite build passed.
Real-local-HTTP browser checks also passed for HTML 200/502 and invalid
NDJSON, including unlocking controls and preserving the original error rather
than incorrectly reporting manual stop during transport cleanup. Desktop/mobile
regressions passed. No live Ngrok/provider validation was performed for this change.

### Hugging Face authentication and retrieval setup

For authenticated Hugging Face downloads, create a Kaggle Secret named
`HF_TOKEN` using a read-only Hugging Face access token, then set it once near
the top of the notebook without printing it or passing it as a CLI argument:

```python
from kaggle_secrets import UserSecretsClient
import os

hf_token = UserSecretsClient().get_secret("HF_TOKEN")
if not hf_token:
    raise RuntimeError("Kaggle Secret HF_TOKEN is missing or empty")
os.environ["HF_TOKEN"] = hf_token
```

Child processes launched by later `!python scripts/...` cells inherit this
environment variable. Authentication raises Hub download rate limits and can
make model/tokenizer downloads faster and more reliable; it does not accelerate
GPU encoding or reranking after the files are cached. Never place the token in
the repository, experiment config, command arguments, or notebook output.

For the pinned `AITeamVN/Vietnamese_Reranker` checkpoint screen, attach the
Kaggle Model at
`/kaggle/input/models/lmnhnht125/vietnamese-reranker/pytorch/default/1`.
The dedicated notebook verifies the required tokenizer, config, and safetensors
files and materializes the sequence classifier once in a disposable CPU
process before retrieval. The experiment receives only this verified local
path and never downloads the reranker from Hub during the run, so transfer
latency cannot appear as an indefinite reranker load after retrieval.

After cloning or updating the repository, install it in editable mode from the
repository root. This is the preferred execution path because it makes the
`src/` package importable independently of the notebook working directory:

```bash
%cd /kaggle/working/Drill-reliable-retrieval
!python -m pip install -e .
!drill-validate \
  --corpus /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --queries /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet
```

Dense experiments require the optional model stack:

```bash
!python -m pip install -e '.[dense]'
!python scripts/run_experiment.py --config configs/dense.yaml \
  --output-root /kaggle/working/results
```

The `dense` extra includes `faiss-cpu`. Active dense configs use
`search.backend: faiss_flat`, `metric: cosine`, and `device: cpu`. This is exact
FAISS Flat search, not ANN. Environments with FAISS GPU bindings may select a
specific `cuda:N`, but CPU is the controlled default to preserve GPU capacity
for encoding and reranking. The legacy `exact` name remains an alias for the
NumPy reference backend `exact_numpy`.

`bm25s` is a core dependency because it is the selected execution backend for
standard BM25. To reproduce its comparison with the native oracle, run
`notebooks/archive/retrieval/kaggle_bm25_native_vs_bm25s.ipynb`. It builds and verifies separate caches, evaluates both
backends on the same persisted seed-42 split, reports exact ranking overlap at
1/5/10/20/50/100, and emits:

- `/kaggle/working/retrieval_cache_bm25s_vncorenlp.tar`
- `/kaggle/working/bm25_native_vs_bm25s_results.tar.gz`

The notebook marks replacement safe only if all development top-100 rankings
and all metrics match. This gate passed locally on 2026-10-27; rerunning it on
Kaggle verifies portability. A faster runtime by itself is insufficient.

## Retrieval cache preparation

Build expensive retrieval state independently from evaluation. Each invocation
prepares exactly one component and exits, ensuring that multi-GPU workers and
model memory are released before the next dense encoder starts. For the current
multi-dense config, use three separate commands:

```python
!python scripts/prepare_retrieval_cache.py \
  --config configs/hybrid_reranker_multi_dense.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --component sparse \
  --set retrieval.bm25.preprocessing.tokenizer.word_segmenter=vncorenlp \
  --set retrieval.bm25.preprocessing.tokenizer.vncorenlp_jar_path=/kaggle/working/VnCoreNLP/VnCoreNLP-1.2.jar \
  --set retrieval.bm25.cache.directory=/kaggle/working/retrieval-cache/bm25

!python scripts/prepare_retrieval_cache.py \
  --config configs/hybrid_reranker_multi_dense.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --component vietlegal_harrier --devices 2 \
  --set retrieval.dense_profiles.vietlegal_harrier.cache.directory=/kaggle/working/retrieval-cache/vietlegal_harrier_0_6b

!python scripts/prepare_retrieval_cache.py \
  --config configs/hybrid_reranker_multi_dense.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --component multilingual_e5_large --devices 2 \
  --set retrieval.dense_profiles.multilingual_e5_large.cache.directory=/kaggle/working/retrieval-cache/multilingual_e5_large
```

The sparse cache depends on the exact preprocessing configuration, including
the configured VnCoreNLP path. Dense caches depend on model/revision, document
prefix, chunking, normalization, ordered `aid` mapping, and corpus content.

### Re-running report Table R2

`notebooks/experiments/retrieval/kaggle_table2_chunking_ablation.ipynb` is the controlled dense-only
runner for report Table R2. Set `TABLE2_CASE` to `1`, `2`, `3`, or `4` for
article truncation, fixed 448/64 windows, Khoản 448/64, or hierarchical
Khoản–Điểm 448/64; set it to `0` to run all four sequentially. The notebook fixes
VietLegal-Harrier, the BGE-M3 boundary tokenizer used by the main pipeline,
seed-42 development IDs, exact cosine search, max chunk-to-article aggregation,
depth 100, and fixed-top-2 evaluation. Each case has an independent cache and
output directory. The final cell rejects mismatched development splits before
constructing R2.

### Re-running report Table R3

`notebooks/experiments/retrieval/kaggle_table3_first_stage_ablation.ipynb` evaluates the six
first-stage component cases used by report Table R3. Set `TABLE3_CASE` to
`1`--`6`, or preferably to `0` for all rows in one inexpensive run. Attach the
complete output of `kaggle_pool50_epoch1_fixed_refoff_lightgbm_submission.ipynb`
and the WeDev-VLSP training dataset. The notebook locates the single verified
`table4_case1_token_window_refoff` development run, checks its seed, 448/64
fixed-window representation, disabled expansions, WRRF contract, persisted 438
development IDs, and retrieval Recall@50 gate. It then derives every
single-component and WRRF combination from the saved
`component_rankings.jsonl`; it does not encode the corpus again. It uses WRRF
`k=10` and searches 171 positive three-component ratios on a step-0.05 simplex
grid. The candidate pool additionally includes equal and historical weights,
plus ratios obtained by normalizing the three standalone component results to
sum to one using Macro-F2@2, Recall@2, or Recall@50. These proportional ratios
are recomputed only from each fold's training queries. Five-fold query-level
cross-fitting (shuffle seed 42) tunes each ratio on
four folds and evaluates the held-out fold; two-component ratios are obtained
by renormalizing the selected three-component ratio over enabled components.
The primary objective is Macro-F2@2 with ordered Recall@50, Precision@2,
Recall@2, and distance to the historical ratio as tie-breakers. The notebook
separately records a full-dev deployment
ratio, while reporting only OOF metrics for combination rows. Reranking,
references, LightGBM, test data, model inputs, dense caches, and VnCoreNLP
installation are excluded.
Attach exactly one complete fixed/reference-off output to avoid ambiguous
artifact discovery. The result archive is
`/kaggle/working/table3_fixed_first_stage_ablation_results.tar.gz`.
The setup cell explicitly adds the cloned repository's `src/` directory to the
live kernel and imports `drill_ir` as a preflight. This is required because an
editable install performed by a notebook shell subprocess does not reliably
refresh the already-running Jupyter kernel's import path.

### Re-running report Table R4

`notebooks/experiments/retrieval/kaggle_table4_structure_reference_factorial.ipynb` executes the
matched 2×2 structure/reference experiment. Set `TABLE4_CASE=1..4` for fixed
window without references, Khoản–Điểm without references, fixed window with
same-document references, or Khoản–Điểm with same-document references. Set it
to `0` to run all four cells sequentially; this is preferred when Kaggle time
permits because the graph ON/OFF cases reuse the same representation-specific
embedding caches. The notebook freezes the seed-42 split, BM25/Harrier/E5
WRRF-10 weights `0.15/0.55/0.30`, pool 50, pointwise checkpoint `1208`, packed
reranking batch 256, the 61-feature `enhanced_v2` schema, five grouped folds,
and nested score-gap evaluation. LightGBM is refit independently inside each
cell with identical hyperparameters and folds; a model trained on another
representation/reference treatment is never reused.

Required Kaggle inputs are the WeDev corpus/train dataset, local Harrier and
E5-large models, and the pool-50 fine-tuning notebook output containing
`checkpoint-1208`. Attach the verified BM25, Khoản–Điểm chunk, Harrier, and E5
caches to avoid rebuilding the selected representation. Fixed-window caches
are treatment-specific: if their manifests are absent, the notebook builds
them under `/kaggle/working` and reuses them for both fixed-window graph cells.
The deterministic graph is rebuilt from the corpus and checked by SHA-256.
Each case runs retrieval/reranking in a fresh subprocess with process handoff,
then exports its metrics, predictions, config, split hash, and LightGBM OOF
artifacts. The final archive is
`/kaggle/working/table4_structure_reference_factorial_results.tar.gz`.

After saving `/kaggle/working/retrieval-cache` as a Kaggle output or dataset,
point the corresponding cache directories at that attached input and enable
`require_hit: true`. Do not copy or commit generated caches to Git.

For parallel Kaggle preparation, use
`notebooks/preparation/kaggle_build_retrieval_cache.ipynb`. Clone it into separate Kaggle
notebooks and change only `CACHE_TARGET`: `0` builds VnCoreNLP BM25S, `1`–`7`
select the fixed seven-model dense screening registry, and `8` builds the
shared BGE-M3 Khoản–Điểm 448/64 chunk records without encoding documents. Every notebook builds
one component, then reruns the loader with `--require-existing`; the version is
successful only if the just-written cache passes full validation and reports a
cache hit. The final cell also packages the config, manifest, and cache directory
as one uncompressed `retrieval_cache_<slug>.tar`. Download or upload only this
single archive when moving a cache through Drive or a Kaggle Dataset. The
multi-dense notebook discovers attached archives, extracts them under
`/kaggle/working`, and validates them before use. It searches both
`/kaggle/input` and `/kaggle/working`, so an archive copied from Drive into the
working directory is handled identically. Uncompressed tar is deliberate:
dense float arrays generally gain little from gzip while compression adds a
large CPU and wall-time cost.

For sparse tuning and the matched BM25+ control, run
`notebooks/archive/retrieval/kaggle_sparse_bm25_plus_screening.ipynb`. It builds and verifies two
VnCoreNLP index caches, evaluates a predefined 12-case BM25 grid
(`k1` in `0.6/0.9/1.2/1.5`, `b` in `0.4/0.6/0.75`) plus the fixed BM25+ control
on the same persisted seed-42 development split, and writes two portable
outputs:

```text
/kaggle/working/retrieval_cache_bm25_plus_vncorenlp_delta1.tar
/kaggle/working/sparse_tuning_bm25_and_bm25_plus.tar.gz
```

The first file is the reusable cache accepted by the multi-dense notebook. The
second contains comparison tables, metrics, configs, split IDs, and run
provenance. The BM25 grid winner is selected by Recall@100, then Recall@50,
then fixed top-3 F2. BM25+ remains fixed at `k1=1.2`, `b=0.75`, and
`delta=1.0`; preprocessing, candidate depth, split, and output cutoffs remain
matched. Treat the winning grid score as development selection, not an unbiased
test estimate.

For user-facing Kaggle notebooks, use the repository scripts consistently. Run
the exact-token audit before selecting a chunk budget:

```python
!python scripts/audit_token_lengths.py \
  --model-name intfloat/multilingual-e5-base \
  --document-prefix "passage: " \
  --query-prefix "query: " \
  --corpus data/dataset/parquet/legal-corpus.parquet \
  --queries data/dataset/parquet/train.parquet \
  --thresholds 512,1024 \
  --output /kaggle/working/results/e5_token_lengths.json
```

The article-truncation control remains the default in `configs/dense.yaml`.
Run the fixed tokenizer-window treatment with:

```python
!python scripts/run_experiment.py \
  --config configs/dense.yaml \
  --experiment-name dense_e5_token_window_512_64_seed42 \
  --set retrieval.dense.chunking.method=token_window \
  --set retrieval.dense.chunking.max_tokens=512 \
  --set retrieval.dense.chunking.overlap_tokens=64 \
  --output-root /kaggle/working/results
```

Both commands accept explicit Kaggle input paths when the files are not copied
under repository-local `data/`.

After the fixed-window control is measured, run the recursive-separator baseline
with all other settings unchanged:

```python
!python scripts/run_experiment.py \
  --config configs/dense.yaml \
  --experiment-name dense_e5_recursive_token_512_64_seed42 \
  --set retrieval.dense.chunking.method=recursive_token \
  --set retrieval.dense.chunking.max_tokens=512 \
  --set retrieval.dense.chunking.overlap_tokens=64 \
  --set retrieval.dense.chunking.minimum_fill_ratio=0.5 \
  --output-root /kaggle/working/results
```

Audit Khoản boundaries before running the structure treatment:

```python
!python scripts/audit_clause_parser.py \
  --corpus data/dataset/parquet/legal-corpus.parquet \
  --seed 42 \
  --samples-per-status 30 \
  --output-dir /kaggle/working/results/khoan_parser_audit_seed42
```

Then run Khoản-aware dense retrieval with the same E5 budget, overlap, and max
aggregation as the fixed-window baseline:

```python
!python scripts/run_experiment.py \
  --config configs/dense.yaml \
  --experiment-name dense_e5_khoan_512_64_seed42 \
  --set retrieval.dense.chunking.method=khoan \
  --set retrieval.dense.chunking.max_tokens=512 \
  --set retrieval.dense.chunking.overlap_tokens=64 \
  --output-root /kaggle/working/results
```

After the Khoản run, audit Điểm boundaries and run the Điểm-plus-Khoản-lead-in
treatment without changing the model or retrieval settings:

```python
!python scripts/audit_point_parser.py \
  --corpus data/dataset/parquet/legal-corpus.parquet \
  --seed 45 \
  --sample-law-count 50 \
  --exclude-summary /kaggle/working/results/khoan_parser_audit_50laws_seed44/summary.json \
  --samples-per-status 30 \
  --output-dir /kaggle/working/results/diem_parser_audit_seed45

!python scripts/run_experiment.py \
  --config configs/dense.yaml \
  --experiment-name dense_e5_diem_512_64_seed42 \
  --set retrieval.dense.chunking.method=diem \
  --set retrieval.dense.chunking.max_tokens=512 \
  --set retrieval.dense.chunking.overlap_tokens=64 \
  --output-root /kaggle/working/results
```

Use CLI flags for model trials instead of duplicating configuration files.
Evaluate BGE-M3 with the non-structural fixed token-window control before the
legal-structure treatments:

```bash
!python scripts/run_experiment.py \
  --config configs/dense.yaml \
  --experiment-name dense_bge_m3_token_window_512_64_seed42 \
  --model-name BAAI/bge-m3 \
  --query-prefix "" \
  --document-prefix "" \
  --max-seq-length 512 \
  --encode-batch-size 4 \
  --devices 2 \
  --set retrieval.dense.chunking.method=token_window \
  --set retrieval.dense.chunking.max_tokens=512 \
  --set retrieval.dense.chunking.overlap_tokens=64 \
  --output-root /kaggle/working/results
```

Then keep the 512/64 budget fixed and switch only to the winning Điểm
representation:

```bash
!python scripts/run_experiment.py \
  --config configs/dense.yaml \
  --experiment-name dense_bge_m3_diem_512_64_seed42 \
  --model-name BAAI/bge-m3 \
  --query-prefix "" \
  --document-prefix "" \
  --max-seq-length 512 \
  --encode-batch-size 4 \
  --devices 2 \
  --set retrieval.dense.chunking.method=diem \
  --set retrieval.dense.chunking.max_tokens=512 \
  --set retrieval.dense.chunking.overlap_tokens=64 \
  --output-root /kaggle/working/results
```

Only after that run, test BGE-M3's longer context with 1,024/128. This second
run changes both encoder and token-window budget relative to E5 and is therefore
a context-length ablation, not a model-only comparison:

```bash
!python scripts/run_experiment.py \
  --config configs/dense.yaml \
  --experiment-name dense_bge_m3_diem_1024_128_seed42 \
  --model-name BAAI/bge-m3 \
  --query-prefix "" \
  --document-prefix "" \
  --max-seq-length 1024 \
  --encode-batch-size 4 \
  --devices 2 \
  --set retrieval.dense.chunking.method=diem \
  --set retrieval.dense.chunking.max_tokens=1024 \
  --set retrieval.dense.chunking.overlap_tokens=128 \
  --output-root /kaggle/working/results
```

If a Kaggle T4 reports CUDA out-of-memory at 1,024 tokens, lower only
`--encode-batch-size` from 4 to 2 or 1; do not change chunk size, overlap, split,
or retrieval depth in that retry.

## Hybrid retrieval

The initial hybrid run combines BM25 and Điểm-aware dense retrieval with
equal-weight WRRF (`rrf_k=60`). The portable config uses regex/NFKC BM25 and E5;
if its matching dense embeddings already exist, the validated cache is reused:

```python
!python scripts/run_experiment.py \
  --config configs/hybrid.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --train-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet \
  --experiment-name hybrid_regex_e5_diem_wrrf60_equal_seed42 \
  --output-root /kaggle/working/results
```

To use BGE-M3 while retaining Điểm 512/64 and the same fusion settings:

```python
!python scripts/run_experiment.py \
  --config configs/hybrid.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --train-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet \
  --experiment-name hybrid_regex_bge_m3_diem_wrrf60_equal_seed42 \
  --model-name BAAI/bge-m3 \
  --query-prefix "" \
  --document-prefix "" \
  --max-seq-length 512 \
  --encode-batch-size 4 \
  --devices 2 \
  --output-root /kaggle/working/results
```

The best measured VnCoreNLP BM25 treatment can replace the portable regex
branch by additionally setting `word_segmenter=vncorenlp` and an explicit local
JAR path. Keep the same path used by the standalone VnCoreNLP run so the hybrid
comparison changes only fusion:

```python
  --set retrieval.bm25.preprocessing.tokenizer.word_segmenter=vncorenlp \
  --set retrieval.bm25.preprocessing.tokenizer.vncorenlp_jar_path=/kaggle/working/VnCoreNLP-1.2.jar
```

Each hybrid artifact includes fused `predictions.jsonl` and the untouched BM25
and dense lists in `component_rankings.jsonl`. Tune weights or `rrf_k` only
after preserving the equal-weight run as the fixed starting point.

Pseudo-relevance feedback is disabled by default. Against the selected main
pipeline, the unchanged config is the no-feedback control. Enable RM3 with:

```python
  --set retrieval.bm25.feedback.enabled=true
```

Enable dense Rocchio with:

```python
  --set retrieval.dense.feedback.enabled=true
```

Provide both overrides for the combined treatment and use a distinct
`--experiment-name` for all four states. Keep VnCoreNLP, WRRF20, weights,
candidate depths, epoch-3 checkpoint, and output policy fixed.
`retrieval_feedback.json` records pseudo-relevant article IDs and RM3 expansion
terms. Do not reuse a LightGBM model or threshold across feedback treatments;
feedback changes sparse/dense ranks and the downstream feature distribution.

`notebooks/archive/retrieval/kaggle_rm3_rocchio_ablation.ipynb` is retained as a deferred
Rocchio-only screen, not an active recommended run. It defines a controlled
2-by-3 grid: 3 or 5 positive feedback aids and beta 0.10, 0.25, or 0.50, with
alpha 1, gamma 0, no negative feedback, and first-pass depth 20. If profiling
later makes the treatment viable, it can train a fresh five-fold query-grouped
OOF LightGBM per feature distribution and select public/private submissions.
Do not launch this full notebook under the current Kaggle budget: the owner
reported on 2026-10-09 that the Rocchio screen stalled before a usable result.

RM3 was removed from this Kaggle screen after the owner-reported 2026-10-08 log
showed the conservative profile reproduce the selected epoch-3 threshold/
fallback-2 F2 `0.608053`, while the following larger profile did not begin
loading the reranker until `43212` seconds, approximately the 12-hour Kaggle
limit. The log did not contain an OOM exception; this is recorded as an observed
runtime failure, not proof of memory exhaustion. Larger RM3 profiles require a
separate efficiency treatment, such as feedback-term document-frequency caps or
optimized postings scoring, before being restored to the end-to-end notebook.
Rocchio likewise requires a retrieval-only timing profile before its six-case
screen is restored. Until then both feedback mechanisms remain disabled and the
selected baseline is epoch-3 reranking plus OOF LightGBM and query-adaptive
score-gap final-set selection. The global-threshold and fixed-top-2 outputs
remain required controls.

### Multi-dense peer notebook

`notebooks/archive/retrieval/kaggle_multi_dense_weight_selection.ipynb` accepts a list of peer
dense components without a privileged anchor. The active two-model run is
`mainguyen9/vietlegal-harrier-0.6b` plus
`intfloat/multilingual-e5-large`. Each entry carries its own model identifier,
prompt/prefix, remote-code setting, cache, and WRRF weight. The corresponding reusable configuration is
`configs/hybrid_reranker_multi_dense.yaml`.

The notebook retrieves standard BM25 and every configured dense component once.
It evaluates five normalized WRRF weight combinations offline from those fixed
top-100 component lists, selects by fixed top-3 development F2 with Recall@50 as
the tie-break, and runs the epoch-3 direct-chunk reranker only for that winner.
It then evaluates a newly trained query-grouped five-fold OOF LightGBM and
creates public/private fixed-top-2 and threshold/fallback-2 submissions both
with and without LightGBM, plus the selected LightGBM score-gap submissions.
Output is archived at
`/kaggle/working/multi_dense_results.tar.gz`.

Preflight requires two GPUs with at least 14 GiB each, at least 24 GiB system
RAM, and 12 GiB free working storage. Artifact directories include a fingerprint
of the active model/prefix list, sparse variant, and selected weights so a later
component list or BM25 variant cannot silently reuse OOF or test outputs from an
earlier case.

The first run keeps `BM25_VARIANT='bm25'`. After that control completes, set
only `BM25_VARIANT='bm25_plus'` in the same multi-dense notebook; the default
delta is `1.0`, and both variant and delta enter the run/cache identity. This
order tests the stronger sparse scorer without confounding it with the change
from one dense model to two. BM25+ is not omitted as a candidate improvement;
it is deliberately sequenced as the next isolated ablation.

Offline article-rank weight selection is an efficient screening approximation:
the final direct-chunk fusion is reconstructed by the selected weights only in
the reranker run. Therefore the weight-grid scores are not evidence that the
same ordering holds after chunk fusion and reranking; the final dev metrics are
reported separately.

For multi-dense reranking, candidate generation deliberately finishes before
the epoch-3 cross-encoder loads. The runner then releases dense encoder models,
the two corpus embedding matrices, cached query embeddings, and full chunk
lists while retaining the selected top-50 chunk candidates and saved component
rankings. The log line
`[experiment] Releasing retrieval resources before reranker load` (or the
corresponding `[inference]` line) is required before reranker checkpoint
materialization. If an older revision remains at partial RoBERTa weight loading
for hours, stop it and rerun with this lifecycle repair; it is not productive
reranking work.

For the active packed-stream batch-256 run, both development evaluation and
public/private inference use a validated JSON retrieval handoff followed by
Python process-image replacement before the cross-encoder is constructed.
This makes process exit, rather than allocator cleanup alone, the CUDA ownership
boundary. The inference handoff preserves each named split's first-stage ranks
and scores, retrieved chunks, component rankings, feedback, and retriever
metadata; public and private query coverage is validated after restart.

The active multi-dense notebook uses three independent retrieval caches:
VnCoreNLP BM25, VietLegal-Harrier corpus embeddings, and multilingual-E5-large
corpus embeddings. A sparse cache stores the ordered `aid` array, retained term
vocabulary, postings offsets/positions/frequencies, retained-vocabulary
document lengths, average document length, vocabulary statistics, corpus
fingerprint, and preprocessing/index key. It does not store query rankings.
A dense cache stores the ordered chunk-parent `aid` mapping in validated
metadata and the float32 corpus embedding matrix, together with corpus and
encoder/chunker fingerprints. It does not store model weights, reconstructed
chunk objects/text, query embeddings, exact-search results, fused rankings, or
reranker scores. Consequently, a dense cache hit avoids corpus encoding but
still requires deterministic rechunking for validation/alignment, model loading
for query encoding, matrix loading, and exact search. First-stage component
rankings are separate experiment artifacts, not part of the embedding cache.

The preferred attachment layout is one Kaggle Dataset containing the three
already-extracted cache roots and their sibling manifests: BM25S,
VietLegal-Harrier, and multilingual-E5-large. The active notebook can read
these immutable files directly under `/kaggle/input`; this avoids tar
extraction, working-disk duplication, and accidentally attaching multiple
versions of the same slug. Do not rebuild dense embeddings merely because the
reranker batch size changed: reranker batching is absent from the dense cache
identity.

Current Kaggle reranker controls and warm-start notebooks load the dense query
encoders from the attached local snapshots
`/kaggle/input/models/lmnhnht125/vietlegal-harrier-0-6b/pytorch/default/1`
and
`/kaggle/input/models/lmnhnht125/multilingual-e5-large/pytorch/default/1`.
Their resolved encoder configs retain `cache_model_name` as the original Hub
identifiers `mainguyen9/vietlegal-harrier-0.6b` and
`intfloat/multilingual-e5-large`. The local path controls weight loading while
the stable identifier controls embedding-cache validation, avoiding both a
network download and an unnecessary corpus-cache rebuild. A missing local
directory fails preflight; the notebooks do not silently fall back online.

Dense `embeddings.npy` files are loaded read-only with NumPy memory mapping.
This preserves the exact float32 matrix while avoiding an eager anonymous-RAM
copy before FAISS prepares its search index. The active notebook no longer runs
a separate full-corpus `--require-existing` preparation pass for a populated
attached cache; the actual experiment remains fail-closed with `require_hit`
and performs the authoritative corpus/chunker/encoder/alignment validation.
New embedding caches also record and verify the matrix SHA-256 checksum. Older
caches without this optional field remain readable for backward compatibility;
their corpus, encoder/chunker identity, shape, dtype, and ordered `aid` mapping
are still validated as before.

The remaining cache limitation is deterministic rechunking. Each embedding
cache stores the matrix and ordered parent `aid` mapping, but not the 205,898
serialized `Chunk` records needed for chunk-level retrieval and reranking. A
cache hit must therefore rerun the shared BGE-M3 Khoản–Điểm 448/64 tokenizer
pipeline. The next cache-format revision should add one shared, immutable chunk
table keyed by the ordered raw-corpus fingerprint and chunker key, then make
both dense embedding caches reference its fingerprint. Store chunk ID, parent
`aid`, `law_id`, chunk index/type, text, character offsets, and token count in a
portable Parquet or JSONL artifact. Keep the current rechunk-and-validate path
as a backward-compatible fallback. Only after that implementation and parity
tests should Harrier and E5 caches be rebuilt; rebuilding them in the current
format provides no scientific or runtime benefit.

Once BM25S target `0` and shared-chunk target `8` are attached alongside the
existing seven dense caches, retrieval caching is operationally complete for
the current protocol. A healthy multi-dense run must show a BM25S cache hit,
one or more shared chunk-cache hits, and embedding-cache hits for Harrier and
multilingual-E5. Do not add query, FAISS-index, reranker-score, or LightGBM
prediction caches without a measured bottleneck. The next useful execution
boundary is a fingerprinted selected-candidate artifact followed by a separate
reranking process, because that enables failure recovery and controlled
reranker ablations without repeating retrieval.

## Hybrid plus cross-encoder reranking

After fixing the hybrid candidates, run the zero-shot BGE reranker over the top
50 candidates with Điểm plus Khoản lead-in representations:

```python
!python scripts/run_experiment.py \
  --config configs/hybrid_reranker.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --train-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet \
  --experiment-name hybrid_vncorenlp_bge_m3_diem_wrrf20_d08_s02_reranker50_seed42 \
  --devices 2 \
  --set retrieval.bm25.preprocessing.tokenizer.word_segmenter=vncorenlp \
  --set retrieval.bm25.preprocessing.tokenizer.vncorenlp_jar_path=/kaggle/working/VnCoreNLP/VnCoreNLP-1.2.jar \
  --output-root /kaggle/working/results
```

Replace the VnCoreNLP JAR path with the verified path used by the standalone
BM25 run. The BGE-M3 dense corpus cache should hit when model, Điểm 512/64
chunking, prefixes, and corpus are unchanged. Cross-encoder scores are not
cached in this first implementation and must be computed for every
query–representation pair. If T4 memory is insufficient, lower only
`reranking.batch_size` while retaining the same candidates and token budgets:

```python
  --set reranking.batch_size=4
```

Most optimized reranker configs use continuous pair batching:

```yaml
reranking:
  batching: global_stream
  outer_pair_batch_size: 1024
  batch_size: 128
```

The active multi-dense end-to-end recovery control is intentionally
`batching: per_query` with `batch_size: 8`; this matches the conservative
pre-optimization execution mode while validating the retrieval-to-reranking
process handoff. `outer_pair_batch_size` bounds each group passed to the scorer, while
`batch_size` is the actual Hugging Face/GPU mini-batch. Keeping the outer size a
multiple of the neural batch size avoids introducing a partially filled batch
at every outer boundary. `global_stream` may combine the tail of one query with
the beginning of the next mini-batch, but restores every score to its original
query before aggregation. Use `--set reranking.batching=per_query` only as a
parity/debug control. The selected direct-chunk, 512-token two-T4 configuration
uses batch 128 after the measured benchmark reported 3.08 times batch-8
throughput, exact sampled top-1/top-3 parity, and 3,659 MiB peak allocated
memory. This setting does not transfer automatically to the 1,024-token
article-rechunk configs, which retain their separately safe batches.
`run_info.json` records batching mode, outer size, neural size, scored-pair
count, and scorer-call count.

For the smallest useful batch-size decision, run
`notebooks/archive/diagnostics/kaggle_reranker_batch_benchmark.ipynb`. It loads the selected
checkpoint once, builds ten deterministic question-length-stratified query
groups with 50 real legal Khoản/Điểm candidates each, warms up batch sizes 8,
64, and 128, and rotates
their execution order for at least four repeats. It stops after four when all
throughput CVs are at most 2%; otherwise it continues until each treatment
accumulates 60 measured seconds, capped at seven repeats. The
artifact reports median pairs/second, coefficient of variation, peak allocated
CUDA memory, score drift, and a reranker-only extrapolation to the 21,900-pair
upper bound (`438 * 50`). The extrapolation excludes checkpoint loading,
retrieval, fusion, chunk preparation, and evaluation. Treat it as sufficient
for choosing the neural batch size when throughput CV is at most 10%, sampled
top-1 agreement against batch 8 is 100%, mean top-3 overlap is at least 99%, mean rank
correlation is at least 0.999, and the candidate has safe memory headroom; otherwise
extend the parity sample or retain batch 8. FP16 logits may vary slightly when
the batch shape changes, so maximum absolute logit drift is recorded as a
diagnostic rather than used alone as the acceptance criterion.

The result directory contains reranked `predictions.jsonl`, frozen
`first_stage_predictions.jsonl`, component rankings, resolved config, metrics,
split IDs, and both retriever and reranker metadata in `run_info.json`.
The CLI also prints fixed top-1 through top-5 metrics directly below the Kaggle
cell and saves them in `metrics_by_output_k.json`. Reranker runs additionally
print and save the best development-tuned score thresholds with top-1 and top-2
fallbacks in `metrics_by_score_threshold.json`; this post-processing does not
invoke the model again.

To test direct evidence reranking, keep the same models and switch only the
candidate source. Dense supplies 100 chunk candidates, chunk-level WRRF selects
50, the cross-encoder scores those 50 query–chunk pairs, and max aggregation to
articles happens afterward:

```python
!python scripts/run_experiment.py \
  --config configs/hybrid_reranker.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --train-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet \
  --experiment-name hybrid_bge_m3_diem_wrrf20_rerank_retrieved_chunks50_seed42 \
  --devices 2 \
  --set retrieval.bm25.preprocessing.tokenizer.word_segmenter=vncorenlp \
  --set retrieval.bm25.preprocessing.tokenizer.vncorenlp_jar_path=/kaggle/working/VnCoreNLP/VnCoreNLP-1.2.jar \
  --set reranking.candidate_source=retrieved_chunks \
  --set reranking.retrieved_chunk_depth=100 \
  --set reranking.candidate_pool_size=50 \
  --set reranking.max_length=1024 \
  --set reranking.batch_size=8 \
  --output-root /kaggle/working/results
```

This reuses the dense corpus cache but performs one additional exact query-to-
chunk search. Its Recall@K is coverage of the selected chunk pool after unique
`aid` projection, not the standard article-level hybrid Recall@K.

## Kaggle overnight verification suite

`notebooks/archive/retrieval/kaggle_overnight_experiments.ipynb` is the archived thin Run-All launcher for
an approximately eight-hour T4x2 verification window. It uses explicit
`!python scripts/...` commands, validates the attached Parquet files, installs
the dense and Vietnamese extras, and runs these cases in order:

The setup intentionally retains the simple Kaggle workflow: clone, `%cd` into
the repository, install extras with `!python -m pip`, and invoke repository
entry points as `!python scripts/...`. The preflight reads the query Parquet
directly instead of importing `drill_ir` into the already-running notebook
kernel; all project code continues to execute in fresh script subprocesses.

1. VnCoreNLP BM25;
2. BGE-M3 fixed token-window 512/64 dense control;
3. BGE-M3 Điểm 512/64 dense treatment;
4. the selected WRRF20 hybrid first stage;
5. Điểm reranking with pair/document budgets 1024/768;
6. a reranker document-budget control that freezes the dense Điểm 512/64 first
   stage and pair max 1,024 while lowering only reranker oversize fallback from
   768 to 512;
7. an end-to-end efficiency treatment that retains natural Điểm units, lowers
   only their oversize token-window fallback ceiling from 512 to 448 for dense
   retrieval, and uses reranker pair/document budgets 512/448;
8. an optional reranker-structure control that retains the same dense Điểm
   448/64 first stage and changes only the reranker representation to fixed
   token windows, started only if the preceding cells finish within six hours;
9. direct reranking of 50 retrieved/fused Điểm chunks followed by max
   aggregation to `aid`, without reopening full candidate articles.

Each cell skips a case whose `metrics_by_output_k.json` already exists, displays
its fixed-k and threshold tables immediately, and preserves completed results if
a later case is interrupted. Dense cache reuse makes the hybrid and reranker
first stages inexpensive after the matching Điểm dense run. Cross-encoder pair
scores are not checkpointed, so an interrupted reranker case itself must still
restart. `DiemChunker.max_tokens=448` is a ceiling, not a fixed chunk size:
Điểm plus Khoản lead-in representations at or below 448 tokens remain intact,
and only oversized units use overlapping token-window fallback. Case 7 can
therefore change dense candidates only for units above that ceiling, while also
changing reranker context relative to case 5; interpret it as an end-to-end
efficiency treatment, not as a pure reranker-length ablation. The final cell
builds `overnight_scoreboard.csv` and archives the full
results directory as `/kaggle/working/drill_overnight_results.tar.gz`.

The independent hierarchical structure suite is
`notebooks/archive/retrieval/kaggle_khoan_diem_experiments.ipynb`. It mirrors the same controls,
split, models, WRRF parameters, output-k sweep, reranker budgets, direct-evidence
case, and optional token-window reranker control, but selects `khoan_diem` for
the structure-aware dense and reranker stages. Its reranker base configuration
is `configs/hybrid_reranker_khoan_diem.yaml`, and its final archive is
`/kaggle/working/drill_khoan_diem_results.tar.gz`. Keep the original notebook
results as the `diem` comparison rather than overwriting them.

Less common leaves can be overridden with repeatable typed flags, for example
`--set retrieval.dense.search.query_batch_size=32`. Explicit convenience flags
take precedence over `--set`, and the final resolved configuration is written to
the result directory.

`configs/dense.yaml` uses `devices: auto`. With two visible Kaggle T4 GPUs,
Sentence Transformers receives both `cuda:0` and `cuda:1` for parallel corpus
and query encoding; with one GPU or CPU it falls back deterministically. Set
`devices: 2` only when failure on fewer devices is preferred over fallback.

Both path arguments are optional. The CLI resolves data in this order:

1. an explicitly supplied path;
2. `data/<filename>` for local execution;
3. the known `wedev-vlsp` Kaggle path;
4. a recursive lookup under `/kaggle/input`, accepted only if exactly one file
   with the expected name exists.

Therefore, after attaching the Kaggle dataset, this shorter command is valid:

```bash
!drill-validate
```

The command prints the resolved corpus and query paths before reading them. If
Kaggle mounts more than one matching dataset version, pass explicit paths to
avoid an ambiguous or scientifically incorrect selection.

The repository scripts remain supported without installation:

```bash
!python scripts/validate_data.py \
  --corpus /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --queries /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet
```

If `ModuleNotFoundError: drill_ir.data` appears after pulling an older revision,
verify that `src/drill_ir/data/` exists in the Kaggle checkout and pull the
revision containing the root-anchored `/data/` ignore rule. The previous
unanchored `data/` rule accidentally excluded the Python data package from Git.

## Hardware profiles

Experiments should expose hardware choices in configuration. Support at least:

```yaml
runtime:
  accelerator: auto       # cpu, cuda, or auto
  devices: auto           # 1, 2, or auto
  mixed_precision: false  # set explicitly per experiment
  batch_size: null        # stage-specific value should be recorded
  num_workers: 2
```

The preferred Kaggle profile should use both available NVIDIA T4 GPUs where the
stage benefits from parallelism. Likely candidates are corpus encoding,
cross-encoder training, and large reranking batches. BM25, data parsing, metric
calculation, and small inference jobs are normally CPU-bound or too small to
benefit and should not acquire GPUs unnecessarily.

Multi-GPU support must not silently change the scientific result. Preserve
input order and the mapping from vector positions to `aid`, gather distributed
outputs deterministically, avoid duplicate samples introduced by distributed
samplers, and record world size, per-device batch size, effective global batch
size, precision mode, GPU model, and runtime.

Use the simplest suitable strategy:

- independent data-parallel encoding/reranking shards for inference workloads;
- distributed data parallel for training when training is actually required;
- a deterministic single-GPU fallback for debugging and environments with one
  GPU;
- CPU fallback for correctness tests and stages that do not require CUDA.

Do not assume two GPUs are present merely because the config requests them.
Validate availability at startup and fail with a clear message or use an
explicitly configured fallback policy.

## Paths and portability

Do not hard-code Kaggle mount paths in core modules. Pass dataset, cache, model,
and output paths through CLI arguments or configuration. Environment-specific
path resolution may live in a thin notebook cell or launcher script.

The current Kaggle dataset locations are:

```text
/kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet
/kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet
```

Store these values in a Kaggle-specific data config or CLI arguments, not as
defaults embedded in loaders. A local config can point to the future local
`data/` directory while invoking the same experiment command.

Corpus embeddings and model caches may be reused between runs when their
metadata matches the dataset checksum, preprocessing version, model identifier,
and relevant encoding configuration. Never reuse an unverified cache.

The implemented dense cache keys corpus embeddings by a SHA-256 fingerprint of
ordered `(aid, law_id, text)` values plus the document-encoding configuration.
Query prefixes are deliberately excluded because queries are not stored in the
corpus cache. Each run records cache hit/miss and embedding shape in
`run_info.json`.

## Reranker fine-tuning on Kaggle

For the selected checkpoint-1234 treatment, start with the scheduler-five
training notebook in the [maintained notebook index](../notebooks/README.md#start-here).
The three-epoch scheduler notebook below is a matched control.

For the matched fixed-window/reference-off follow-up, run
`notebooks/training/kaggle_finetune_reranker_fixed_refoff_3epochs.ipynb` on a
Kaggle T4x2 image. Attach `WeDev-VLSP`, the Vietnamese reranker warm start,
VietLegal-Harrier, multilingual-E5-large, and verified caches with slugs
`bm25s_vncorenlp`, `bge_m3_token_window448_chunks`,
`vietlegal_harrier_0_6b_token_window448`, and
`multilingual_e5_large_token_window448`. The notebook fails closed when a cache
is missing; it does not silently rebuild corpus embeddings. No development
handoff, public/private test data, reference graph, or old reference-on mining
dataset is required.

The preparation notebook searches the complete output of
`kaggle_pool50_epoch1_fixed_refoff_lightgbm_submission.ipynb` for expanded
caches under `/kaggle/input/notebooks`. The measured output did not retain its
BM25 cache, because the compact result archive intentionally excluded caches.
Missing components are therefore rebuilt under its own Kaggle work directory;
present fixed-window components are reused. The later cache loaders verify
fingerprints before mining, so an arbitrary same-named directory is not
accepted as valid evidence.

The notebook mines the seed-42 train side in isolated retrieval and teacher
subprocesses, then runs the validated pointwise-MIL DDP trainer for three
epochs. Its terminal success marker is `TRAINING_COMPLETE`, and model snapshots
remain beneath
`/kaggle/working/reranker_fixed448_pool50_refoff_pointwise_mil_3epochs/`.
`fixed448_pool50_refoff_pointwise_mil_3epochs_metrics.tar.gz` contains compact
provenance and metrics only; it intentionally excludes checkpoint weights.
Evaluate the checkpoints later with a newly generated matching fixed-window/
reference-off handoff. Do not reuse
`drill-dev-handoff-pool50-refon-articlemilv1`, whose contract belongs to the
historical hierarchical/reference-on treatment.

To run the scheduler-only control in a separate Kaggle session, use
`notebooks/training/kaggle_finetune_reranker_fixed_refoff_3epochs_sched5.ipynb`
with the same inputs. It runs three epochs with
`scheduler_total_epochs=5` and writes only to the distinct
`reranker_fixed448_pool50_refoff_pointwise_mil_3epochs_sched5` work directory.
Do not change any other flag between the `3/3` and `3/5` sessions.

To avoid loading the dense retrievers again during fine-tuning, first run
`notebooks/preparation/kaggle_prepare_fixed448_train_handoff.ipynb`. Attach the
complete R3-retuned fixed-window submission notebook output plus Harrier and
multilingual-E5. This preparation-only notebook reuses its four caches, encodes
the 1,752 train-side queries, and writes
`fixed448_train_retrieval_handoff.tar.gz`; it performs neither teacher scoring
nor training. Attach that output to the three-epoch fine-tuning notebook. The
fine-tuning notebook verifies the handoff contract and SHA-256 values, skips all
sparse/dense cache and model discovery, starts directly with the teacher phase,
and then trains. The Vietnamese reranker warm start remains required because it
is both the mining teacher and the adaptation initialization.

Before committing GPU hours to the full corpus, run
`notebooks/archive/diagnostics/kaggle_smoke_finetune_reranker.ipynb`. It uses one synthetic query,
one positive, five negatives, one GPU, and one optimizer step. Passing verifies
the FlagEmbedding/CUDA/tokenization/backpropagation/model-save path only; it
does not exercise retrieval, hard-negative mining, two-GPU DDP, or provide a
scientific metric.
The notebook also contains a level-2 check with two query groups, near-budget
passages, one two-GPU DDP optimizer step, checkpoint reload, and finite-logit
inference validation. Even level 2 remains a plumbing test rather than a
retrieval or quality experiment.

`notebooks/archive/training/kaggle_finetune_reranker_448.ipynb` is the archived Run-All launcher for the
first supervised trial. It validates the 512/448 pair budget, mines five hybrid
hard negatives per seed-42 training query, fine-tunes
`BAAI/bge-reranker-v2-m3` for two epochs with the official FlagEmbedding
encoder-only trainer, and evaluates the final checkpoint on the untouched
438-query development split. Core mining logic remains in
`src/drill_ir/reranking/training.py`; the notebook calls the thin
`scripts/prepare_reranker_training.py` entry point.

Mining writes `reranker_train_448.jsonl`, a separate audit JSONL, and metadata
that must report 1,752 written training queries and 438 excluded development
queries before training starts. The final archive includes the model,
train-data provenance, resolved evaluation config, predictions, fixed-cutoff
metrics, and newly tuned threshold metrics. Do not reuse a zero-shot score
threshold with the fine-tuned checkpoint.

`notebooks/archive/training/kaggle_finetune_khoan_diem_dual_candidate.ipynb` is the archived controlled
follow-up for the best fixed zero-shot setting: Khoản–Điểm 448/64 with a
512/448 reranker budget. It mines one train-only dataset and fine-tunes one
shared checkpoint, then evaluates that identical checkpoint with
`article_rechunk` and `retrieved_chunks` candidate flows. This isolates the
inference candidate flow from independently trained weights. Both branches
still max-aggregate reranker chunk scores to unique article IDs; they differ in
whether top-50 selection occurs before or after article aggregation.
The notebook pins FlagEmbedding 1.4.2, verifies the final model config and
weights before evaluation, retains epoch checkpoint directories, and includes
the complete model directory among its working artifacts. Do not archive the
entire work directory: it may include dense embedding caches, the final model,
duplicate epoch checkpoints, and result artifacts, and one observed Kaggle run
created a 3.6-GB partial gzip before exhausting disk space and preventing
papermill from saving the executed notebook. Package metrics/config/predictions
separately, then package only the selected checkpoint if it must be downloaded.
The archived notebook's final cell now creates only
`drill_finetuned_khoan_diem_dual_metrics.zip`; it does not tar `WORK`.
Its final cells select the
candidate flow and threshold/fallback only from the development results, infer
the official public and private JSON files with the selected fine-tuned
checkpoint, and produce both fixed top-2 and threshold submission ZIPs. A
separate validation cell checks the ZIP member name, payload keys, complete and
unique query-ID coverage, non-empty predictions, and integer article IDs before
the artifacts are archived.

`notebooks/archive/training/kaggle_finetune_fpt_article_bce.ipynb` is the false-negative-aware
recovery experiment. It calls `scripts/prepare_fpt_reranker_training.py` to
mine full-article labelled pairs using the published FPT.AI top-30, skip-first-5,
random-semi-hard policy, then calls `scripts/train_cross_encoder_bce.py` through
two-GPU `torchrun`. The training command uses an explicit PyTorch DDP loop with
the Hugging Face one-logit reranker and pointwise BCE rather than the earlier
FlagEmbedding grouped objective. The notebook first runs that exact path for
one optimizer step on both GPUs; the full run starts only after the smoke model
update and provenance are completed. Smoke weights are deliberately not saved
to avoid consuming several gigabytes before the real run. The notebook
checks the 1,752/438 split invariant, exposes deterministic audit samples before
training, retains both epoch checkpoints, and compares matched zero-shot,
epoch-1, and epoch-2 development results. It intentionally does not load the
public or private test JSON: test inference remains a separate action after a
fine-tuned checkpoint actually beats its matched zero-shot control.

This reproduction is expected to be substantially slower than the earlier
grouped run. A typical query contributes one or more positive pairs plus five
or ten negative pairs, while the effective batch remains 16 and the sequence
budget increases to 1,024. Do not estimate its completion time from the old
110-steps-per-epoch run. Preserve the mining JSONL/metadata and both epoch
checkpoints so an interrupted evaluation does not require retraining.

The BCE trainer saves epoch 1 and epoch 2 normally, then exposes epoch 2 at the
final model root through hard links when supported. This keeps the convenient
final-model path without a third physical copy of the multi-gigabyte weights.
Before the full run, it also refuses to start unless estimated space for both
epoch snapshots plus a 2 GiB reserve is available.
The FPT notebook's final ZIP contains only metrics, predictions, scoreboard,
provenance, and mining metadata/audit; it excludes checkpoints, model caches,
dense embeddings, and the large optimization JSONL.

`notebooks/archive/training/kaggle_finetune_main_retrieved_chunks_bce.ipynb` is aligned with the
selected main pipeline. It calls `scripts/prepare_direct_chunk_bce_training.py`,
trains pointwise BCE at pair length 512, and compares matched zero-shot,
epoch-1, and epoch-2 checkpoints on the same direct top-50 retrieved chunks.
Negative chunks exactly match the inference candidate unit; positive chunks
are weakly selected from gold articles and must be inspected through the audit
JSONL. Its final archive contains only results, metadata, and audit records—not
embedding caches or duplicate model checkpoints. Use this notebook for the
main fine-tuning decision and retain the article FPT notebook as a control.

`notebooks/archive/training/kaggle_finetune_main_retrieved_chunks_bce_epochs3_4.ipynb` is the
controlled longer-training follow-up. It preserves the same seed, mined-pair
protocol, pointwise-BCE objective, effective batch size, learning rate, and
inference pipeline, but trains for four epochs. The current trainer retains one
loadable model snapshot for every completed epoch; this notebook evaluates
epochs 3 and 4 alongside the same zero-shot control. Its work directory, result
case names, scoreboard, and small metrics archive are separate from the
two-epoch run. Do not compare intermediate checkpoints as a single learning
curve across the two notebooks because their linear schedules have different
total step counts.

The BCE trainer supports exact epoch-boundary continuation with
`--resume-from-checkpoint`. Every epoch checkpoint is permanently usable for
inference, while only the latest keeps the much larger optimizer, scheduler,
scaler, and per-rank RNG state. Resume validates the dataset SHA-256, world
size, batch/accumulation settings, optimizer hyperparameters, sequence length,
seed, steps per epoch, and scheduler horizon before loading state.

To stop after epoch 2 but preserve the exact schedule for a later epoch-4
continuation, predeclare the horizon on the first run:

```python
!torchrun --nproc_per_node 2 scripts/train_cross_encoder_bce.py \
  --model-name-or-path BAAI/bge-reranker-v2-m3 \
  --train-data /kaggle/working/direct_chunks_bce_train.jsonl \
  --output-dir /kaggle/working/reranker_training \
  --max-length 512 --epochs 2 --scheduler-total-epochs 4 \
  --per-device-batch-size 1 --gradient-accumulation-steps 8 \
  --learning-rate 2e-5 --seed 42
```

Then resume from its latest checkpoint, keeping the same output directory when
writable so all epoch models remain together:

```python
!torchrun --nproc_per_node 2 scripts/train_cross_encoder_bce.py \
  --model-name-or-path BAAI/bge-reranker-v2-m3 \
  --resume-from-checkpoint /kaggle/working/reranker_training/checkpoint-STEP \
  --train-data /kaggle/working/direct_chunks_bce_train.jsonl \
  --output-dir /kaggle/working/reranker_training \
  --max-length 512 --epochs 4 --scheduler-total-epochs 4 \
  --per-device-batch-size 1 --gradient-accumulation-steps 8 \
  --learning-rate 2e-5 --seed 42
```

Without a predeclared longer scheduler horizon, an epoch-2 run cannot be called
an exact resume to epoch 4; loading its weights is only a warm start.

`notebooks/archive/submission/kaggle_epoch3_lightgbm_submission.ipynb` consumes the selected
epoch-3 checkpoint from Kaggle Models and the archived epoch-3 development run.
It reproduces the fixed strong pipeline for public/private queries, persists
the reranker, first-stage, sparse, dense, and fused-chunk inputs, evaluates
pointwise LightGBM with five query-grouped out-of-fold splits, fits the final
classifier on all labeled development candidates, and packages both fixed
top-2 and OOF-threshold/fallback-2 submissions. The notebook expects the model
at `/kaggle/input/models/lmnhnht125/drill-reranker-bce-epoch3/pytorch/default/1/checkpoint-epoch3`
and the prior metrics archive under
`/kaggle/input/datasets/lmnhnht125/drill-epoch3-4-experiment-artifacts`.

The notebook defaults `ADAPTIVE_SELECTION` to the selected `"score_gap"`
final-set policy and additionally packages
`public_lightgbm_score_gap_results.zip` and
`private_lightgbm_score_gap_results.zip`; use `"disabled"` to reproduce only
the original fixed-top-2 and global-threshold outputs. Both modes retain those
original outputs. The score-gap parameters come from pooled OOF development
tuning, while `oof_metrics.json` separately records its nested-OOF selector
estimate and a clearly labeled, non-deployable oracle-prefix diagnostic.
The notebook validates the exact ZIP list implied by this mode, so score-gap
runs expect six submission ZIPs and disabled runs expect four.

### Enhanced LightGBM feature artifacts

After the measured checkpoint gate selected pool 50 epoch 1, the recommended
Run-All entry point is
`notebooks/experiments/reranking/kaggle_pool50_epoch1_lightgbm_feature_screen.ipynb`. It pins
checkpoint `1208`, consumes the pool-50 frozen handoff, and runs the reranker
only once. It then evaluates `base_v1`, `enhanced_v1`, `enhanced_v2`, and
`enhanced_v3` from the same saved candidate rows and packages the complete dev
run, static table, schema metrics, ablations, and OOF predictions. The earlier
checkpoint-evaluation archives contain metrics only and are not sufficient
LightGBM inputs.

The default LightGBM command now selects `enhanced_v3`. First precompute the
corpus-static article table once from the exact flattened corpus used by the
experiment:

```bash
!python scripts/build_ltr_static_features.py \
  --corpus /kaggle/input/datasets/OWNER/CORPUS_DATASET/legal_corpus.parquet \
  --output /kaggle/working/ltr_static_article_features_v1.jsonl
```

Upload both `ltr_static_article_features_v1.jsonl` and its adjacent manifest as
a versioned Kaggle Dataset. The manifest records hashes and row count; do not
reuse the table with a different corpus revision. Then evaluate a completed
reranking run with:

```bash
!python scripts/evaluate_lightgbm_fusion.py \
  --run-dir /kaggle/working/COMPLETED_RUN \
  --queries /kaggle/input/datasets/OWNER/QUERY_DATASET/train.parquet \
  --output-dir /kaggle/working/lightgbm_enhanced_v3 \
  --feature-schema enhanced_v3 \
  --static-article-features /kaggle/input/datasets/OWNER/LTR_STATIC_DATASET/ltr_static_article_features_v1.jsonl \
  --adaptive-selection score_gap
```

The reranking pipeline computes and saves query-dependent information directly:
per-chunk reranker logits, score dispersion/margins, chunk input positions,
chunk lengths, lexical query coverage, and legal-citation overlap. These fields
belong in `reranker_chunk_candidates.jsonl` and must be regenerated by a new
reranking run; old artifacts intentionally fail the v2/v3 schema check. Only
the eight article-static fields are precomputed and uploaded. This boundary
keeps corpus work reusable while preventing query- or checkpoint-dependent
scores from being mistaken for static inputs.

The evaluator writes split- and gain-based importance plus a query-grouped OOF
feature-group ablation. Use the ablation result, not importance alone, when
removing a group. Keep `enhanced_v1` for historical 41-feature reproduction and
`enhanced_v2` when the enriched reranker artifact exists but the static corpus
table has not yet been built.

Use `--feature-schema base_v1` for the historical base-only treatment. It has
15 columns with the active sparse plus two-dense component layout; because dense
components are schema-derived, a one-dense run correctly has 13 columns and
must not be compared as if it were the same 15-feature treatment.

For reproducibility of the historical checkpoint-1208 branch, run
`notebooks/submission/kaggle_pool50_epoch1_lightgbm_submission.ipynb` for official
public/private inference. Attach the pool-50 fine-tuning notebook output, the
retained `pool50_epoch1_lightgbm_feature_screen` artifact, graph-v3 reference
configuration, retrieval caches/models, corpus/train dataset, and official test
dataset. The notebook fails closed unless the dev run is the 438-query
`pointwise_mil_pool50_adaptation_epoch_1_checkpoint_1208` treatment. It reuses
that run's resolved config, deterministically rebuilds graph v3 from the corpus
and verifies SHA-256 `bd61b6a1923e7628b56937a7ee6ae889a467f8960400f468d56ba07b666bfc0f`,
overrides only environment paths, reranks each test split once, and fits
`enhanced_v2` with seed 42 and the frozen score-gap maximum
cutoffs `{3,4,5}`. The primary deliverables are
`public_lightgbm_score_gap_results.zip` and
`private_lightgbm_score_gap_results.zip`; fixed-top-2 and pooled-threshold ZIPs
are retained as controls and must not be selected after inspecting test scores.
The notebook materializes `/kaggle/working/VnCoreNLP/VnCoreNLP-1.2.jar` before
inference and explicitly overrides the saved development config with that
runtime path. Missing JAR preparation causes BM25 query segmentation to fail
before any public/private retrieval result is produced.

For matched epoch controls, use
`notebooks/submission/kaggle_pool50_epoch4_lightgbm_submission.ipynb` and
`notebooks/submission/kaggle_pool50_epoch5_lightgbm_submission.ipynb`.
They require the same corpus, train/test data, models, caches, graph contract,
and frozen pool-50 development handoff, but load checkpoints `4842` and `6054`
respectively. Unlike the epoch-1 launcher, they do not require an epoch-specific
feature-screen archive: each launcher reranks all 438 frozen development
queries, verifies the previously measured fixed-top-2 F2 (`0.5733512172` for
epoch 4 and `0.5770438214` for epoch 5), then refits `enhanced_v2` before test
inference. Never reuse epoch-1 development chunk scores or its fitted LightGBM
model for these controls. Select among epochs from the predeclared development
protocol only; private scores are final evaluation and must not select an epoch.

To evaluate learned final cardinality without changing retrieval or ranking,
run
`notebooks/submission/kaggle_pool50_epoch1_lightgbm_stopping_submission.ipynb`.
It reproduces the frozen epoch-1 `enhanced_v2` LightGBM run, then invokes
`scripts/run_stopping_submission.py`. For every outer query fold, the stopping
classifier is fit without that fold and its continue threshold is selected
from inner cross-fitted probabilities. Deployment tuning uses cross-fitted
probabilities from all 438 development queries before fitting one final model;
public/private labels are never read. The experimental outputs are
`public_lightgbm_stopping_results.zip` and
`private_lightgbm_stopping_results.zip`. Do not replace score gap unless the
predeclared nested-OOF comparison supports the stopping policy; private scores
remain final robustness evidence only.

To run the single predeclared listwise alternative without repeating retrieval,
reranking, or LightGBM, attach the completed stopping-notebook output and run
`notebooks/submission/kaggle_pool50_epoch1_lightgbm_prefix_utility_submission.ipynb`.
It consumes only the frozen `lightgbm_enhanced_v2` OOF/public/private rankings
and persisted 438 development query IDs, then invokes
`scripts/run_prefix_utility_submission.py` with
`configs/listwise_prefix_utility.yaml`. The outputs are
`public_lightgbm_prefix_utility_results.zip` and
`private_lightgbm_prefix_utility_results.zip`. Inspect nested-OOF F2 before
submitting either ZIP; do not tune Ridge alpha using public/private feedback.

For the closed five-family comparison, run
`notebooks/submission/kaggle_cardinality_policy_nested_screen.ipynb` with the
same completed stopping output. It invokes
`scripts/run_cardinality_policy_screen.py`, writes one case directory and one
public/private ZIP pair per policy, and stores the development-selected winner
in `selected_by_nested_oof.json`. The expected bundle is
`/kaggle/working/cardinality_policy_nested_screen_results.tar.gz`. Submitting
all ZIPs is exploratory repeated evaluation; only nested-OOF may select the
method reported as the controlled winner.

For the focused winner follow-up, run
`notebooks/submission/kaggle_cardinality_multiclass_confirmatory.ipynb` with the
same stopping output and datasets. It produces baseline multiclass,
cost-sensitive multiclass, and multiclass–Ridge ensemble case directories and
six validated ZIPs. The archive
`/kaggle/working/cardinality_multiclass_confirmatory_results.tar.gz` retains
nested fold records, deployment selection, complete JSON model coefficients,
input hashes, predictions, and submissions so the experiment need not rerun.

The same confirmatory notebook can perform a policy-matched fixed-window
control by attaching a completed fixed/ref-off LightGBM output instead of the
hierarchical stopping output. Attach exactly one `lightgbm_enhanced_v2`
artifact. The resolver reads `dev_run_dir` from its provenance and requires the
438-query `split_dev_qids.json` from that exact run, preventing cross-run split
mixing. On the historical-weight fixed run, multiclass–Ridge was the nested-OOF winner.
The newer fixed-window-trained checkpoint-1234 run has owner-reported official
scores recorded in `docs/experiments.md`; treat its Ridge submission as the
current practical private-priority baseline, while keeping hidden-score-based
selection separate from scientific model selection.

For the final non-prefix evidence-set diagnostic, attach that same completed
stopping-notebook output and run
`notebooks/submission/kaggle_final_evidence_subset_selection.ipynb`. It calls
`!python scripts/run_final_evidence_subset.py` using
`configs/final_evidence_subset.yaml`; it does not rerun retrieval, reranking, or
LightGBM. Required inputs are `WeDev-VLSP`, `WeDev-VLSP-test`, and exactly one
stopping output containing `lightgbm_enhanced_v2` plus its 438-query persisted
development split. The output
`/kaggle/working/final_evidence_subset_selection_results.tar.gz` contains four
submission ZIPs, complete nested-OOF predictions, serialized models, tuning,
hashes, oracle diagnostics, and a consolidated record of previously measured
policy scores. Select a new case only from `selected_by_nested_oof.json`; test
labels remain unavailable and Codabench results are reporting-only.

For the matched Table-R4 winner control, use
`notebooks/submission/kaggle_pool50_epoch1_fixed_refoff_lightgbm_submission.ipynb`.
The default `FUSION_PROFILE='r3_retuned'` tests the cross-fitted R3 deployment
ratio BM25/Harrier/E5 `0.15/0.65/0.20`; set it to `historical` only to reproduce
`0.15/0.55/0.30`. Profile-specific experiment and output names prevent stale
historical artifacts from satisfying completion gates. It does not consume
Table-R4 result artifacts. The notebook rebuilds the selected fixed/ref-off
profile from configuration, reuses each
compatible retrieval cache it can discover, and materializes missing caches
under Kaggle working storage. Attach fixed-window shared-chunk, Harrier, E5, and
BM25 caches to reduce runtime; they are not result inputs. The launcher fails
closed unless chunking is token-window 448/64, references and graph path are
disabled, the selected component weights match, and the development candidate
Recall@50 remains at least `0.93`. Historical mode additionally enforces the
exact recorded retrieval/reranker/LightGBM gates. It relocates saved cache paths
into the attached Kaggle input, locks completed caches to cache-hit mode for
public/private inference, reruns fusion and checkpoint-1208 reranking, refits
`enhanced_v2`, and then refits all three confirmatory cardinality policies. The
final archive contains both score-gap and multiclass–Ridge submission ZIPs.
Cached embeddings make retrieval preparation fast, but reranking and model
refits still execute because their candidate ordering and features changed.

If an older aligned run failed with
`DistributedDataParallel object has no attribute preprocess`, pull the repaired
training script and rerun the training cell in the same Kaggle session. Do not
rerun mining when the validated `direct_chunks_bce_train.jsonl`, audit JSONL,
and metadata still exist: the exception happened at optimizer step zero. An
empty or partial model directory is not treated as completion because the
notebook requires final config, weights, provenance, and two valid epoch
checkpoint directories.

## Standalone dense-model screening

The completed dense screen can be reproduced with
`notebooks/archive/retrieval/kaggle_dense_standalone_screening.ipynb` after building or
uploading a verified dense cache archive. Set only `DENSE_TARGET` from 1 through
7 according to the notebook's model table. The notebook discovers either an
expanded cache dataset or `retrieval_cache_<slug>.tar`, extracts archives under
Kaggle working storage, and runs `scripts/run_experiment.py` with
`configs/archive/dense_screening.yaml`. `require_hit=true` prevents an accidental full
corpus re-encoding when the archive, corpus, model prefix, or chunk protocol is
wrong.

Each run is dense-only: no BM25, weighted RRF, or reranker. It writes the usual
config, split IDs, ranking, metrics, and provenance, then packages them as one
downloadable `dense_screening_<slug>.tar.gz`. Use the same target number in
seven cloned notebooks to run the models concurrently. Model weights are still
loaded to encode development queries; the cache removes corpus encoding, which
is the dominant cost. Weight tuning should happen later from saved component
rankings so changing weighted-RRF coefficients does not rerun any encoder.

## Current practical submission baseline

Use
`notebooks/submission/kaggle_pool50_fixed448_refoff_epoch1_ckpt1234_multiclass_ridge_submission.ipynb`
for the current private-priority practical baseline. It validates epoch-1
checkpoint `1234` from the output of
`notebooks/training/kaggle_finetune_reranker_fixed_refoff_3epochs_sched5.ipynb`,
uses fixed windows 448/64, reference expansion off, WRRF10 weights
BM25/Harrier/E5 `0.15/0.65/0.20`, pool 50, `enhanced_v2`, and multiclass–Ridge.
Attach the training notebook output, WeDev-VLSP and WeDev-VLSP-test datasets,
Harrier and E5 model inputs, and Kaggle Secrets `HF_TOKEN` / `GITHUB_TOKEN`.
Compatible BM25, fixed-window chunk, Harrier, and E5 caches are optional; the
notebook reuses verified cache hits and builds missing caches. It saves the full
dev, public/private retrieval and reranker artifacts, LightGBM OOF/features,
policy outputs, submission ZIPs, and checkpoint provenance in a
`_complete_results.tar.gz` archive. The measured public/private scores are
`0.6978/0.6825`; the private-priority designation is post-hoc and must not be
used for further private-test tuning.

The older checkpoint-1208 launchers below remain reproducibility controls for
the earlier hierarchical-bag-trained reranker, not the current baseline.

## Generic CLI public/private submission inference

The generic submission runner fits the configured corpus index once, infers the
public and private JSON query sets separately, then validates and packages each
set. This direct CLI path does not refit the current LightGBM plus multiclass–
Ridge decision pipeline; use the current submission notebook above for that
baseline. For a configured retrieval/reranker-only run, use:

```python
!python scripts/run_submission_inference.py \
  --config configs/hybrid_reranker.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --public-test /kaggle/input/datasets/lmnhnht125/wedev-vlsp-test/public_test.json \
  --private-test /kaggle/input/datasets/lmnhnht125/wedev-vlsp-test/private_test.json \
  --devices 2 \
  --output-dir /kaggle/working/submission_results
```

This creates `public_results.zip` and `private_results.zip`, each containing
only root-level `results.json`. It also retains the full ranked JSONL files,
first-stage rankings for reranker runs, resolved `config.yaml`, and
`run_info.json` under the output directory. The config's `retrieval.output_k`
controls the submitted list length; override it explicitly with `--output-k`
only when applying a policy already selected on train/dev.

To additionally package the dev-selected retrieved-chunks threshold policy,
select the matching candidate source and pass the recorded threshold explicitly:

```python
!python scripts/run_submission_inference.py \
  --config configs/hybrid_reranker.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --public-test /kaggle/input/datasets/lmnhnht125/wedev-vlsp-test/public_test.json \
  --private-test /kaggle/input/datasets/lmnhnht125/wedev-vlsp-test/private_test.json \
  --devices 2 \
  --output-k 2 \
  --score-threshold 4.015625 \
  --threshold-fallback-k 2 \
  --set reranking.candidate_source=retrieved_chunks \
  --output-dir /kaggle/working/submission_results
```

The same inference pass then produces both fixed top-2 ZIPs and additional
`public_threshold_results.zip` / `private_threshold_results.zip`. A threshold
must only be used with the exact model, representation, score precision, and
candidate-source configuration on which it was selected.

For post-competition sensitivity analysis, `--score-thresholds` accepts several
values and creates one ZIP per threshold while reusing the same retrieval and
reranker pass. It is mutually exclusive with the backward-compatible singular
`--score-threshold`. Output names encode both threshold and fallback, for
example `private_threshold_4p234375_fallback2_results.zip`. Sweeping test
submissions is leaderboard probing, not development tuning; report the frozen
development threshold `4.234375` separately from neighboring sensitivity runs.

For `retrieved_chunks`, the runner processes candidate generation atomically per
test split: `retrieve(public)` immediately precedes `retrieve_chunks(public)`,
then the same sequence is applied to private. This ordering is required because
WRRF chunk fusion consumes sparse component ranks from the matching retrieval
batch. All public/private chunk candidates are completed before the
cross-encoder loads, after which both sets are reranked and every threshold ZIP
is derived from the persisted rankings. A regression test with disjoint public
and private qids protects this ordering.

## Query-level retrieval diagnostics

After a labeled development run, generate diagnostics without rerunning any
retriever or reranker:

```python
!python scripts/analyze_query_retrieval.py \
  --result-dir /kaggle/working/multi_dense_selection/selected_dev/RUN_NAME \
  --queries /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet \
  --query-ids /kaggle/working/multi_dense_selection/selected_dev/RUN_NAME/split_dev_qids.json \
  --ranking lightgbm_oof=/kaggle/working/multi_dense_selection/lightgbm_oof/RUN_ID/oof_predictions.jsonl \
  --output-dir /kaggle/working/multi_dense_selection/query_analysis
```

`stage_metrics.csv` compares all discovered components, fusion, actual reranker
input, epoch-3, and optional later rankings. `hard_queries.csv` orders queries
by exact contribution to the macro Recall@50 deficit.
`query_diagnostics.jsonl` retains gold ranks and attribution, and `summary.json`
contains compact aggregate results. The multi-dense notebook runs this audit
automatically and packages the outputs and required development rankings.
Use `notebooks/archive/diagnostics/kaggle_query_recall50_analysis.ipynb` to inspect those artifacts
separately. It accepts one compatible `multi_dense_results.tar.gz`, performs no
model inference, displays only focused tables, and produces the lightweight
`query_recall50_diagnostics.tar.gz` download.

The multi-dense notebook also writes `wall_times.json` using only notebook-level
`time.perf_counter()` calls around subprocesses. It reports coarse wall time for
cache preparation when needed, first-stage retrieval, selected dev retrieval
plus reranking, LightGBM, query analysis, and public/private inference. It does
not import or inspect CUDA, RAM, models, or retrieval internals and therefore
cannot affect model execution. The file is included in
`multi_dense_results.tar.gz`.

To run the fixed-budget distinct-article candidate ablation without changing
the tracked baseline, override the explicit policy leaf:

```python
!python scripts/run_experiment.py \
  --config configs/hybrid_reranker_multi_dense.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --train-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet \
  --output-root /kaggle/working/best_per_aid_ablation \
  --devices 2 \
  --set retrieval.hybrid.chunk_candidate_selection=best_per_aid
```

Keep `reranking.candidate_pool_size=50` and
`reranking.retrieved_chunk_depth=100` fixed for the first comparison. The
resolved config and retriever metadata record the selected policy. This test
maximizes distinct-article coverage within the existing chunk-scored pool; it
is not the later treatment that guarantees the article-level fused top 50.

The archived `notebooks/archive/retrieval/kaggle_multi_dense_weight_selection.ipynb` has returned
to the measured `top_chunks` control after the negative `best_per_aid`
ablation. It uses packed-stream reranking with batch size 256 and writes under
`/kaggle/working/multi_dense_wrrf_reference`, packaging
`multi_dense_wrrf_reference_results.tar.gz`. The notebook retrieves component
rankings once, then screens the Cartesian product of `rrf_k` values
`10/20/40/60` and ten predeclared normalized BM25/Harrier/E5 weight triples
without rerunning encoders. It selects by Recall@50, then Recall@20 and top-3
F2 as deterministic tie-breakers. This is development tuning; the downstream
development scoreboard is diagnostic and must not be described as an unbiased
test estimate. Same-law neighbor expansion remains off. Same-document explicit
reference expansion is enabled for the selected reranker run; the notebook
builds graph v2 deterministically from the attached corpus and tracked mapping
overrides, validates a positive eligible-edge count, and then relies on the
retriever's fail-closed graph loader. Cross-document references remain off.

The same-law neighbor treatment is a separate switch and remains off in that
notebook run. Enable it only in a subsequent matched experiment:

```python
!python scripts/run_experiment.py \
  --config configs/hybrid_reranker_multi_dense.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --train-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet \
  --output-root /kaggle/working/same_law_neighbor_ablation \
  --devices 2 \
  --set retrieval.hybrid.same_law_neighbor_expansion.enabled=true
```

For the first neighbor-only comparison, retain `top_chunks`, seed top five,
radius one, maximum four expansions, depth 100, and candidate pool 50. Do not
combine it with `best_per_aid` until both independent treatments have results.

Build the reviewed v1 article-number mapping and explicit-reference artifact
locally with:

```bash
!python scripts/build_reference_graph.py \
  --corpus data/dataset/parquet/legal-corpus.parquet \
  --overrides configs/reference_mapping_overrides.yaml \
  --output-dir results/reference_graph_v2
```

`reference_mentions.jsonl` retains every resolved, unresolved, and ambiguous
mention for audit. `reference_edges.jsonl` contains one record per distinct
resolved `(source_aid, target_aid, scope)` edge; only records with
`candidate_eligible=true` may be consumed by a retrieval treatment.

Create the fixed review sample with:

```bash
!python scripts/sample_reference_review.py \
  --graph-dir results/reference_graph_v2 \
  --output-dir results/reference_review_v2_seed47 \
  --seed 47
```

The sample deliberately leaves `review_label` and expected-target fields empty
for a reviewer. Run the retrospective recall gate against an existing saved
first-stage artifact with:

```bash
!python scripts/evaluate_reference_expansion.py \
  --train data/dataset/parquet/train.parquet \
  --dev-qids /path/to/dev/split_dev_qids.json \
  --first-stage /path/to/dev/first_stage_predictions.jsonl \
  --reference-edges results/reference_graph_v2/reference_edges.jsonl \
  --output results/reference_graph_v2/recall_gate_seed5_max4.json \
  --cutoff 50 \
  --seed-depth 5 \
  --max-expansions 4
```

This command reads saved rankings and labels only. Its output is a diagnostic
recall gate, not a reranking or final effectiveness result; the companion
`.details.jsonl` records each expansion edge and any recovered or dropped gold.

Local result retention was compacted on 2026-10-29 after graph v3 and the final
pool/reference gate were selected. `results/` retains graph-v3
`reference_edges.jsonl`, its summary, recall-gate details, and the reviewed v3
sample. The superseded graph-v2 tree and the large graph-v3
`reference_mentions.jsonl`/`article_number_mapping.jsonl` build intermediates
were removed; regenerate them deterministically with
`scripts/build_reference_graph.py` when a new mapping audit is required. Large
CUDA traces and retrieval-stage handoff JSON files from the completed Harrier +
BGE control were likewise removed after their compact configs, predictions,
scoreboards, OOF metrics, and query diagnostics were retained. This cleanup
does not change any recorded metric or selected treatment.

Run the implemented same-document reference ablation with the graph attached
or rebuilt in the execution environment:

```bash
!python scripts/run_experiment.py \
  --config configs/hybrid_reranker_multi_dense.yaml \
  --corpus-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/legal-corpus.parquet \
  --train-path /kaggle/input/datasets/lmnhnht125/wedev-vlsp/train.parquet \
  --output-root /kaggle/working/reference_same_document_ablation \
  --devices 2 \
  --set retrieval.hybrid.reference_expansion.enabled=true \
  --set retrieval.hybrid.reference_expansion.graph_path=/kaggle/working/reference_graph_v2/reference_edges.jsonl \
  --set 'retrieval.hybrid.reference_expansion.scopes=[same_document]'
```

For the matched cross-document treatment, change only the output root and
scope to `[cross_document]`. The enabled treatment deliberately fails before
model loading if `graph_path` is absent, unreadable, contains an ineligible
row, or uses an unknown scope. Keep same-law neighbor expansion and
`best_per_aid` disabled for these first comparisons. The resolved config,
retriever metadata, and retrieval feedback artifacts record the graph path,
scope, parameters, and every accepted expansion.

### Harrier + BGE-M3 multi-dense notebook

Run `notebooks/archive/retrieval/kaggle_multi_dense_harrier_bge.ipynb` on Kaggle T4 x2 for the
no-reference dense-peer control. Attach the same corpus, query, reranker, BM25,
Harrier, and chunk-cache inputs as the main multi-dense notebook. Attach a
verified `bge_m3` retrieval cache when available; otherwise the notebook builds
only the missing BGE-M3 cache through `scripts/prepare_retrieval_cache.py` in an
isolated process before the fail-closed experiment run.

The notebook writes working artifacts below
`/kaggle/working/multi_dense_harrier_bge` and packages
`/kaggle/working/multi_dense_harrier_bge_results.tar.gz`. Confirm at startup
that the printed treatment has `bge_m3`, `top_chunks`, `packed_stream`, batch
256, `same_law_neighbor_expansion=false`, and
`reference_expansion.enabled=false`. A comparison with the earlier Harrier +
multilingual-E5 run is a cross-model treatment comparison, not a parity check.

The two follow-up launchers use the same execution contract and separate output
roots:

- `notebooks/archive/retrieval/kaggle_multi_dense_harrier_vietlegal_e5.ipynb` writes
  `/kaggle/working/multi_dense_harrier_vietlegal_e5_results.tar.gz` and requires
  the verified `vietlegal_e5` cache (or builds only that missing cache).
- `notebooks/archive/retrieval/kaggle_multi_dense_harrier_e5_retuned.ipynb` writes
  `/kaggle/working/multi_dense_harrier_e5_retuned_results.tar.gz` and reuses the
  verified `multilingual_e5_large` cache.

Both must print `reference_expansion.enabled=false` and
`same_law_neighbor_expansion=false`. They may run concurrently only in separate
Kaggle sessions because each expects both visible T4 GPUs. Do not run either in
the same session as another GPU experiment.

### Frozen first-stage 2-by-2 gate

Use `notebooks/archive/retrieval/kaggle_main_frozen_first_stage.ipynb` for the final candidate
distribution gate. At the top of its configuration cell, change only:

```python
CANDIDATE_BUDGET = 50               # 50 or 100
ENABLE_REFERENCE_EXPANSION = False  # False or True
```

Run all four combinations. Each treatment writes to
`/kaggle/working/frozen_first_stage_pool{50|100}_ref{off|on}` and creates a
matching `frozen_first_stage_pool{50|100}_ref{off|on}_results.tar.gz`, so a run
cannot reuse or overwrite another treatment's result directory. The notebook
freezes standard BM25S with VnCoreNLP, VietLegal-Harrier and
multilingual-E5-large at component depth 100, WRRF `k=10` with normalized
weights `0.15/0.55/0.30`, `top_chunks`, same-law neighbors disabled, the
epoch-3 checkpoint, and packed-stream batch 256. When enabled, graph v3 is
built deterministically and only `same_document` edges are used with seed
depth five and at most four expansions.

This gate stops after development reranking, fresh OOF diagnostics, query
analysis, and artifact packaging. It intentionally does not run public/private
inference for all four treatments. Compare the fixed epoch-3 metrics and
coverage changes first; treat fresh LightGBM OOF as a downstream diagnostic.
After selecting one candidate distribution, freeze it before mining reranker
training examples.

The notebook's `Gate summary` reports macro Precision, Recall, and F2 at
cutoffs 20/50/100 for both the fused article ranking and the distinct article
IDs represented by the actual reranker chunk pool. These are candidate-stage
diagnostics, not final-output metrics; precision and F2 naturally penalize a
larger candidate set. It also records complete-gold query counts, total and
mean reranker pairs, mean unique article IDs, queries below the configured
pool, fixed epoch-3 policies, and per-stage wall time. The packaged compact
tables are `gate_summary.csv`, `candidate_cost.csv`, `epoch3_summary.csv`, and
`wall_time_summary.csv`.

### Vietnamese warm-start reranker treatments

The active fine-tuning comparison uses only the two pointwise-BCE notebooks:
`notebooks/archive/training/kaggle_finetune_reranker_warmstart_bce.ipynb` for pool 50 and
`notebooks/archive/training/kaggle_finetune_reranker_warmstart_bce_pool100.ipynb` for pool 100.
Both use the pinned `AITeamVN/Vietnamese_Reranker` Kaggle model as a
weights-only initialization, retain five new adaptation snapshots, and
evaluate the warm start plus every snapshot on the matching frozen development
handoff. Pool size is the intended treatment difference.

The pool-50 and pool-100 pairwise notebooks are deferred, not active Run-All
entry points. Repeated observed DDP stalls remained after bounding article bags;
the current pairwise implementation performs separate positive and negative
DDP forwards before one backward, adding a synchronization risk absent from the
pointwise path. No completed matched metric establishes that pairwise quality is
worse. A future revival must first combine both sides into one DDP forward and
pass an isolated multi-GPU smoke test.

The Vietnamese checkpoint has no compatible historical optimizer state, so do
not pass it through `--resume-from-checkpoint`. Exact resume is available only
between checkpoints created inside one of these new runs. The trainer performs
a disk-capacity check before optimization; checkpoint weights remain in the
Kaggle output model directory, while the small metrics archive deliberately
excludes weights, optimizer states, caches, and optimization JSONL.

The completed gate selected `CANDIDATE_BUDGET = 50` and
`ENABLE_REFERENCE_EXPANSION = True`; the main pool-50 pointwise notebook carries
these values as its defaults. Do not change them during the reranker comparison.

The optional `*_pool100.ipynb` variants retain the same graph, WRRF, mining,
warm start, and training settings while changing only the candidate budget and
artifact identity. They are cost/ceiling ablations, not replacements for the
pool-50 main treatments.

Matched checkpoint evaluation freezes retrieval as well as its configuration.
The warm-start evaluation materializes one
`retrieval_stage_handoff.json`; every adaptation epoch in the same notebook
then receives that exact artifact through `DRILL_RETRIEVAL_HANDOFF` and starts
at reranking. Consequently Harrier, E5, BM25, fusion, chunk selection, and
reference expansion run once per treatment rather than once per checkpoint.
This is required both for runtime reliability and for the scientific invariant
that reranker checkpoints are compared on identical first-stage candidates.
The notebook fails closed if a later checkpoint is reached without the frozen
handoff. Handoff manifest schema v2 records and verifies the pool, retrieved
chunk depth, WRRF constant and weights, reference settings, neighbor-expansion
flag, candidate source, and chunk-selection policy in addition to the artifact
checksum and query coverage.

Completed training outputs can be evaluated without rerunning training through
`notebooks/archive/evaluation/kaggle_evaluate_pointwise_mil_pool50_checkpoints.ipynb` and
`notebooks/archive/evaluation/kaggle_evaluate_pointwise_mil_pool100_checkpoints.ipynb`. Their
checkpoint steps are explicit parameters, not directory discovery: the current
pool-50 sequence is `1208,2418,3630,4842,6054`, and the current pool-100
sequence is `1238,2479,3721,4961,6203`. Each notebook consumes the matching
attached fine-tuning notebook output plus the matching frozen development
handoff. It evaluates the warm start followed by epochs 1--5 in six sequential
subprocesses, verifies every result file, and writes CSV/JSON scoreboards. A
completed case is safely reused on notebook restart. There is no fallback that
rebuilds retrieval or mining inside these evaluation notebooks.

The reusable entry point is `scripts/evaluate_reranker_checkpoints.py`. It
checks the handoff checksum, 438-query coverage, and the full frozen retrieval
contract before loading a reranker. It then derives each evaluation config from
the handoff's packaged `config.yaml`, changes only the experiment name,
reranker model path, and the already-frozen packed-stream batch 256 execution
setting. Because `DRILL_RETRIEVAL_HANDOFF` is mandatory for every case, dense
and sparse model paths left in the provenance config are never materialized.

Training consumes the frozen article-bag mining rows with
`--mil-passage-sampling seeded_cycle --mil-max-passages-per-epoch 4`. For each
input row and positive/negative field, SHA-256 deterministically shuffles the
bag into cycles. Each epoch consumes the next non-overlapping slice of at most
four chunks; the final slice may be smaller, and only the following epoch starts
a newly shuffled cycle. Thus a bag of 20 or fewer chunks is completely covered
within the five-epoch run, while larger bags expose 20 distinct chunks before
any repetition. The selection is deterministic across runs and exact
epoch-boundary resumes. This
replaces max-pooling every article chunk inside one DDP training step, which
produced unbounded variable bags and an observed rank stall on shape `[8, 464]`;
the new upper bound is four chunks per model forward. It does not alter mining
artifacts or matched
evaluation: inference continues to score all frozen candidate chunks and max
aggregate them to `aid`. The trainer retains `all` as the backward-compatible
default, records the selected mode in provenance/checkpoints, and rejects a
resume whose sampling mode or maximum differs.

Training loss observability is global across DDP ranks rather than rank-0-only.
At every successful optimizer step, console output and
`training_metrics.jsonl` record the observation-weighted group loss,
rolling-50 successful-step loss, epoch-to-date average loss, pre-clipping
gradient norm, AMP scale, and learning rate. AMP-skipped attempts are recorded
separately with their loss and gradient norm. Each epoch ends with average,
minimum, and maximum attempted-step loss, successful and skipped step counts,
global observation count, wall time, and observations/second. The epoch average
includes AMP-skipped attempts so numerical instability remains visible; rolling
loss includes successful steps only. Exact resume trims records from any
interrupted post-checkpoint epoch before replay, and both active notebooks package
this compact JSONL with their metrics archives.

The fine-tuning loop records training loss only; it does not construct a
separate validation-pair loader and therefore does not report `eval_loss`.
Checkpoint evaluation is a downstream matched retrieval/reranking run reporting
Precision, Recall, F2, and fixed-cutoff/threshold diagnostics. Do not describe
those task metrics as validation loss, and do not select a checkpoint from its
training loss alone.

Attached retrieval handoffs are checked field by field. The first handoff
producer revision wrote schema v1 with no `retrieval_contract`; the following
revision introduced schema v2 with 11 contract fields. The fine-tuning
notebooks accept either version only when they can reconstruct the full contract
from the packaged `config.yaml` and every frozen retrieval parameter matches.
Incomplete or extra v2 metadata uses the same verification path. A real
parameter mismatch still fails closed and now reports the differing fields.
This recovery occurs after training and permits an already completed
five-checkpoint run to proceed to evaluation without retraining.

Matched evaluation retains the frozen `packed_stream` neural batch 256 setting.
Packed retrieved-chunk inference logs before and after forward call 1 and every
25 calls so a stalled CUDA/DataParallel forward can be distinguished from model
loading without changing the protocol. The scorer also disables the
Transformers parameter-materialization progress bar, whose ANSI redraw buffer
previously replayed a stale weight line when a stalled process ended. For
forward call 1 and every 25 calls it emits separate
tokenization start/completion and CUDA forward start/completion records,
including tensor and logit shapes.
All blocking model boundaries additionally use a 30-second heartbeat: dense
checkpoint materialization, reranker tokenizer materialization, reranker CPU
checkpoint materialization, CPU-to-GPU movement, first/periodic tensor transfer,
and first/periodic CUDA forward. Local reranker weight filenames and sizes are
printed before loading. These diagnostics do not copy or hash checkpoint
weights and therefore do not consume the Kaggle working-disk allowance.
Each fine-tuning notebook prints a start/completion record for every evaluation
case with its semantic label, exact model/checkpoint path, handoff availability,
and output directory. This keeps the warm-start control and adaptation epochs
1 through 5 identifiable even when Papermill duplicates library log lines.

For staged execution, run
`notebooks/archive/preparation/kaggle_prepare_reranker_mining_pool50.ipynb` and
`notebooks/archive/preparation/kaggle_prepare_reranker_mining_pool100.ipynb` before the corresponding
pointwise training run. They stop after deterministic teacher mining and create,
respectively,
`/kaggle/working/vietnamese_reranker_mining_pool50_refon.tar.gz` and
`/kaggle/working/vietnamese_reranker_mining_pool100_refon.tar.gz`. Each archive
contains the pointwise rows, shared audit rows, metadata, resolved/frozen
configuration, warm-start digest, wall times, and a manifest with per-file
SHA-256 values. It contains no model weights, embedding caches, or optimizer
state. Pointwise BCE consumes the pointwise rows directly. Shared audit rows are
retained so the deferred pairwise treatment can be reconstructed later without
repeating teacher mining.

The two active pointwise training notebooks search `/kaggle/input` for the matching archive
name before mining. When exactly one is attached, they extract it into their
own working directory, verify candidate budget, treatment ID, graph digest,
warm-start weight digest, and SHA-256 for the training/audit/metadata files,
then skip retrieval and teacher mining. With no attached archive they retain
the self-contained fallback and mine locally; multiple matching archives or
any provenance mismatch fail closed.

Kaggle may expose an uploaded ZIP as loose files instead of preserving the ZIP
or tar archive. The training notebooks therefore first accept the explicit
dataset directory
`/kaggle/input/datasets/lmnhnht125/drill-vietnamese-reranker-mining-pool{50|100}-refon`
when it contains the final training JSONL, audit JSONL, metadata, frozen
selection, resolved contract, and warm-start provenance. They validate the
budget, reference-graph digest, warm-start weight digest, and file hashes before
reuse. A supplied `mining_manifest.json` remains authoritative; when the loose
dataset came from the pre-packaging recovery run, the notebook creates a local
import manifest with computed SHA-256 values. Partial `.tmp` files are never
accepted. Archive discovery remains the fallback after loose-dataset discovery.

Direct-chunk mining originally performed retrieval and teacher scoring in one
process and attempted to release retrieval resources before teacher loading.
That was insufficient: one pool-50 run stopped making progress after 200 mined
queries even though the same pool-100 flow completed in another Kaggle session.
The current CLI therefore orchestrates two fresh subprocesses. The first
process performs retrieval and atomically writes
`direct_chunks_bce_train_retrieval_handoff.jsonl` plus metadata, then exits
completely. A second teacher-only process loads this CPU handoff and never
initializes the dense retriever. The handoff is reusable when the command is
retried from the same working directory, so retrieval is not repeated.

The expected boundary logs are
`[direct-chunk-orchestrator] Starting isolated retrieval process`,
`[direct-chunk-handoff] Saved ...; retrieval process may now exit`, and
`Retrieval process exited; starting a fresh teacher-only process`. Only after
the third message may the reranker checkpoint load. The split changes process
ownership only; candidate order, chunks, teacher model, sampling, and training
rows remain unchanged.

On the first post-handoff Kaggle rerun, `cuda:0` still retained about 14.21 GiB
while `cuda:1` had about 11.85 GiB free; the teacher again selected `cuda:0`
and failed its first 50-pair forward allocation. This shows that closing Python
retrieval owners does not guarantee reclamation of all non-PyTorch CUDA/FAISS
state inside the mining process. The fine-tuning notebooks therefore keep
`runtime.devices=2` for retrieval but pass the mining-only CLI option
`--reranker-device cuda:1`. A successful mining artifact must record
`reranker.scorer.resolved_devices: [cuda:1]`; `resolved_devices` belongs to the
scorer metadata nested inside the reranker run metadata, not to the reranker
mapping itself. This phase-specific pin does not alter candidate
generation, mining labels, optimization, or later matched evaluation.

Long-running stages emit progress at their actual ownership boundary. Hybrid
retrieval logs sparse and dense fit/query start, completion, and elapsed time;
dense encoding retains its model-load messages and progress bar. Packed-stream
cross-encoder inference reports completed queries after the checkpoint becomes
ready, including direct retrieved-chunk reranking. Mining keeps its per-query
progress bar, training keeps optimizer-step/epoch logs, and OOF LightGBM reports
every outer and nested fit. The final all-development LightGBM fit and test
prediction also report separate start/completion messages. These logs are
observability-only: they do not change batching, ordering, scores, seeds, or
artifacts.

Cross-encoder DDP startup additionally logs every rank and PID before and after
loading training rows, tokenizer materialization, checkpoint materialization on
CPU, and the device transfer. Transformers' per-parameter materialization bar is
disabled in this entry point because Papermill/Kaggle can buffer and replay its
ANSI redraws with misleading late timestamps. Absence of the corresponding
rank-tagged completion message now identifies the exact startup boundary that
stalled; a completed smoke test does not by itself prove that the subsequent
fresh full-training process started successfully.

The four selected fine-tuning notebooks do not duplicate the warm-start model
under `/kaggle/working`: five retained epoch snapshots plus the latest Adam state
already approach Kaggle's 20 GiB working-disk quota. Instead, DDP rank 0 and rank
1 sequentially read the training JSONL, tokenizer, checkpoint, and any exact-
resume state from their original paths, with a distributed barrier after each
rank. This avoids concurrent large-file reads without consuming another model-
sized disk copy. GPU transfer, forward/backward, and DDP synchronization remain
parallel because serializing them would materially reduce training throughput.
`RUN_DDP_SMOKE` defaults to `False`: the two-GPU one-step path has already
been validated, while launching a separate smoke `torchrun` immediately before
the real `torchrun` duplicated checkpoint loading and did not guarantee that the
fresh full-training process would start. The smoke remains an explicit debug
switch; skipping it changes no training data, optimizer, schedule, seed, or
checkpoint selection.

MIL training keeps only a compact rank heartbeat: batch start and backward
completion for the first batch and every 100th batch, without tensor-shape
output. The fine-tuning notebooks print every optimizer step with the global
loss summaries documented above. This is observability-only and retains enough
information to locate a DDP stall without flooding the notebook log or changing
sampling, loss, gradients, or checkpoints.
The notebook launcher captures the child process's stdout and stderr into one
merged line-buffered pipe and relays each line through the kernel exactly once.
This preserves live output and exit-code propagation while avoiding the prior
Kaggle/Papermill path where inherited child file descriptors could be collected
and replayed twice.

The notebook sets `OMP_NUM_THREADS=1` explicitly before `torchrun`, matching
PyTorch's safe default without its repeated launcher warning. NCCL process-group
initialization receives the rank's explicit CUDA `device_id`, so barriers never
guess rank-to-device placement. During mixed-precision training,
`GradScaler.step()` may intentionally skip an optimizer update after detecting
non-finite gradients. The scheduler and `global_step` now advance only when the
optimizer update actually occurred; skipped updates are logged with the current
AMP scale. Advancing the scheduler after a skipped update is a protocol error,
not a warning to suppress.

The retained result archives for the current pointwise finalist are
`results/pointwise_mil_pool50_checkpoint_eval_metrics.tar.gz`,
`results/pointwise_mil_pool100_checkpoint_eval_metrics.tar.gz`, and
`results/pool50_epoch1_lightgbm_feature_screen.tar.gz`. Preserve these together
with their manifests, scoreboards, OOF predictions, feature metadata,
importance files, and group-ablation outputs. The first two establish the
fixed-top-2 checkpoint gate; the third establishes the four nested feature
schemas and their nested-OOF selector comparison. Re-running a notebook is not
required merely to write the report, but any new comparison must reuse the
recorded 438-query split, seed 42, frozen pool-50 handoff, checkpoint `1208`,
and identical LightGBM folds unless the changed factor is explicitly the
subject of the experiment.

The official pool-50 submission notebook forces
`runtime.process_handoff_before_reranking=true`. Retrieval for both public and
private queries is written to a checksummed handoff, then `exec` replaces the
retrieval process before loading checkpoint `1208`. This process boundary is
required even after ordinary resource cleanup: an observed in-process run on
2026-10-30 reached reranking with only 115 MiB free on `cuda:0` while
`cuda:1` still had 9,779 MiB free, and the first packed batch of 256 raised a
CUDA OOM. The reranker batch remains 256, matching the checkpoint screen; the
fix changes only GPU resource ownership, not candidates, pair order, scores,
or output policy.

Before launching that run, the notebook now rejects a development artifact
unless its frozen contract matches pool 50, retrieved-chunk packed streaming,
WRRF `k=10`, weights `0.15/0.55/0.30`, maximum length 512, reranker batch 256,
and checkpoint-1208 experiment identity. It also requires every configured
model and retrieval-cache path to exist. After the fresh process has fully read
the public/private retrieval handoff, the temporary handoff files are deleted;
after all inference artifacts and provenance are written, reranker resources
are explicitly closed and both CUDA allocators are emptied. The notebook then
checks per-split row counts and refuses to continue to LightGBM if any handoff
file remains or any feature artifact omits a query.
