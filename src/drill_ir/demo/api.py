"""Single-process API and static frontend for the interactive Kaggle demo."""
from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Callable

import anyio

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from drill_ir.demo.backend import load_backend
from drill_ir.demo.scope import DIRECT_REPLIES, Intent, classify_question

from drill_ir.demo.memory import HistoryTurn, MAX_HISTORY_TURNS, resolve_question

from drill_ir.demo.interaction import clarify_question, related_questions, error_message
from drill_ir.demo.langgraph_workflow import build_demo_graph
from drill_ir.demo.timing import ChatTiming
from drill_ir.rag.context import ContextBudget
from drill_ir.rag.provider import GenerationProvider, LangChainOpenAICompatibleProvider

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)

    @field_validator('question')
    @classmethod
    def trim_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError('Câu hỏi không được để trống')
        return value


def create_app(*, backend_factory: Callable = load_backend, answer_stream=None,
               provider_factory: Callable[[], GenerationProvider] = LangChainOpenAICompatibleProvider.from_env,
               context_budget: ContextBudget | None = None,
               static_dir: Path | None = None, scope_classifier: Callable = classify_question,
               question_resolver: Callable = resolve_question,
               clarification_checker: Callable = clarify_question,
               suggestion_generator: Callable = related_questions) -> FastAPI:
    """Use provider_factory for grounded generation and answer_stream for legacy test fixtures."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.backend = None
        app.state.workflow = None
        try:
            # One model/index instance per process. Run uvicorn with one worker.
            from starlette.concurrency import run_in_threadpool
            app.state.backend = await run_in_threadpool(backend_factory)
            if app.state.backend is not None:
                app.state.workflow = build_demo_graph(
                    backend=app.state.backend,
                    scope_classifier=scope_classifier,
                    question_resolver=question_resolver,
                    clarification_checker=clarification_checker,
                    answer_stream=answer_stream,
                    provider_factory=provider_factory,
                    context_budget=context_budget,
                    suggestion_generator=suggestion_generator,
                )
        except Exception:
            logger.exception('Demo backend initialization failed')
        try:
            yield
        finally:
            backend = app.state.backend
            app.state.backend = None
            app.state.workflow = None
            close = getattr(backend, 'close', None)
            if callable(close):
                await run_in_threadpool(close)

    app = FastAPI(title='DRiLL Legal QA', lifespan=lifespan)
    inference_lock = Lock()

    @app.get('/api/health')
    def health():
        ready = app.state.backend is not None and app.state.workflow is not None
        return {'status': 'ready' if ready else 'unavailable', 'ready': ready}

    @app.post('/api/chat')
    def chat(payload: ChatRequest):
        timing = ChatTiming()
        try:
            with timing.measure('scope'):
                intent = Intent(scope_classifier(payload.question, payload.history))
        except Exception as error:
            logger.warning('Demo scope classification failed (%s)', type(error).__name__)
            raise HTTPException(503, error_message(error, 'scope')) from None
        if intent in DIRECT_REPLIES:
            events = [
                {'type': 'delta', 'text': DIRECT_REPLIES[intent]},
                {'type': 'done', 'kind': 'direct_reply', 'timing': timing.snapshot()},
            ]
            return StreamingResponse(
                iter(json.dumps(event, ensure_ascii=False) + '\n' for event in events),
                media_type='application/x-ndjson',
                headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
            )
        if app.state.backend is None or app.state.workflow is None:
            raise HTTPException(503, 'Pipeline chưa sẵn sàng. Kiểm tra log máy chủ.')
        # The shared GPU pipeline is not reentrant. Reject overlap instead of
        # creating an unbounded queue of expensive work on a demo server.
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(429, 'Hệ thống đang xử lý câu hỏi khác. Vui lòng thử lại.')

        def events():
            def event(event_type, **data):
                return json.dumps({'type': event_type, **data}, ensure_ascii=False) + '\n'

            stage = 'rewrite'
            try:
                if app.state.workflow is None:
                    raise RuntimeError('Legal QA workflow is not initialized')
                graph_input = {
                    'question': payload.question,
                    'history': payload.history,
                    'intent': intent,
                    'timing': timing,
                }
                for chunk in app.state.workflow.stream(
                    graph_input, stream_mode='custom', version='v2',
                ):
                    data = chunk.get('data', {})
                    if data.get('type') == '_stage':
                        stage = data.get('stage', stage)
                        continue
                    if 'type' in data:
                        yield json.dumps(data, ensure_ascii=False) + '\n'
            except Exception as error:
                logger.warning('Demo request failed at %s (%s)', stage, type(error).__name__)
                yield event('error', message=error_message(error, stage), timing=timing.snapshot())

        iterator = events()

        class ChatResponse(StreamingResponse):
            async def __call__(self, scope, receive, send):
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    # Close the generator even when the browser disconnects.
                    # Shield cleanup until an in-flight synchronous step ends.
                    with anyio.CancelScope(shield=True):
                        try:
                            await anyio.to_thread.run_sync(iterator.close)
                        finally:
                            inference_lock.release()

        return ChatResponse(iterator, media_type='application/x-ndjson', headers={
            'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no',
        })

    frontend = static_dir or Path(os.environ.get('DRILL_WEB_DIST', 'demo/dist'))
    if (frontend / 'index.html').is_file():
        app.mount('/', StaticFiles(directory=frontend, html=True), name='frontend')
    return app


app = create_app()
