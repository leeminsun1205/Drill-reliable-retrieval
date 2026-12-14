"""Check bounded conversation context and question resolution without API calls."""
import json
import sys
from types import SimpleNamespace

from drill_ir.demo.memory import HistoryTurn, history_messages, resolve_question


def test_history_pairs_are_bounded_and_ordered():
    history = [HistoryTurn(question=f'Q{i}', answer=f'A{i}') for i in range(7)]
    messages = history_messages(history)
    assert len(messages) == 10
    assert messages[0] == {'role': 'user', 'content': 'Q2'}
    assert messages[-1] == {'role': 'assistant', 'content': 'A6'}


def test_question_without_history_does_not_need_api(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    assert resolve_question('Câu hỏi độc lập', []) == 'Câu hỏi độc lập'


def test_followup_resolution_uses_history_and_configured_model(monkeypatch):
    calls = []
    class Client:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='Ô tô vượt đèn đỏ?'))])
    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAI=Client))
    monkeypatch.setenv('OPENAI_API_KEY', 'fake-key')
    monkeypatch.setenv('OPENAI_MODEL', 'configured-model')
    history = [HistoryTurn(question='Xe máy vượt đèn đỏ?', answer='Trả lời cũ')]
    assert resolve_question('Còn ô tô?', history) == 'Ô tô vượt đèn đỏ?'
    assert calls[0]['model'] == 'configured-model'
    assert calls[0]['messages'][1:3] == history_messages(history)
    assert calls[0]['messages'][-1] == {'role': 'user', 'content': 'Còn ô tô?'}


def test_answer_receives_recent_context_and_current_evidence(monkeypatch):
    calls = []
    class Stream:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def __iter__(self):
            yield SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content='“Bằng chứng mới” [aid=new]'), finish_reason=None,
            )])
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason='stop')])
    class Client:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def create(self, **kwargs):
            calls.append(kwargs)
            return Stream()
    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAI=Client))
    from drill_ir.demo import answering
    from drill_ir.demo.backend import Evidence
    from drill_ir.rag.legal_qa import complete_legal_answer, prepare_legal_answer
    from drill_ir.rag.provider import OpenAICompatibleProvider
    monkeypatch.setenv('OPENAI_API_KEY', 'fake-key')
    monkeypatch.setenv('OPENAI_MODEL', 'configured-model')
    history = [HistoryTurn(question='Xe máy?', answer='Câu trả lời cũ [aid=old]')]
    evidence = Evidence(
        aid='new', text='Bằng chứng mới', law_name='DỰ THẢO LUẬT',
        article_number='1a', article_title='Phạm vi', is_draft=True,
    )
    packed = answering.prepare_answer('Còn ô tô?', [evidence], history)
    result = complete_legal_answer(packed, OpenAICompatibleProvider.from_env)
    assert result.text == '“Bằng chứng mới” [aid=new]'
    messages = calls[0]['messages']
    offline = prepare_legal_answer('Còn ô tô?', [evidence], history=history_messages(history))
    assert messages == list(offline.messages)
    assert messages[1:3] == history_messages(history)
    assert calls[0]['max_tokens'] == 768
    source, = json.loads(messages[-1]['content'])['evidence']
    assert source['aid'] == 'new' and source['text'] == 'Bằng chứng mới'
    assert (source['law_name'], source['article_number'], source['article_title'], source['is_draft']) == ('DỰ THẢO LUẬT', '1a', 'Phạm vi', True)
    assert 'Lịch sử hội thoại chỉ giúp hiểu ngữ cảnh, không phải căn cứ pháp lý.' in messages[0]['content']
