"""Local classifier contract checks, not measured semantic accuracy."""
import pytest

from drill_ir.demo.scope import Intent, classify_question
from drill_ir.demo.memory import HistoryTurn, history_messages


@pytest.mark.parametrize('question', ['Bạn là ai?', 'Bạn làm được gì?', 'ban la ai', 'Xin chào!', 'Who are you?'])
def test_simple_identity_and_greeting_need_no_api(question, monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    assert classify_question(question) == Intent.INTRO


@pytest.mark.parametrize('with_history', [False, True])
@pytest.mark.parametrize('question,label', [
    ('Cách nấu phở?', 'OUT_OF_SCOPE'),
    ('Thời tiết hôm nay thế nào?', 'OUT_OF_SCOPE'),
    ('Tôi bị công ty nợ lương thì phải làm sao?', 'LEGAL'),
    ('Bạn là ai và tôi được hoãn nhập ngũ khi nào?', 'LEGAL'),
    ('Giúp tôi với', 'CLARIFY'),
])
def test_semantic_route_uses_configured_model_and_only_question(question, label, monkeypatch, with_history):
    calls = []
    def invoke(messages, *, timeout_seconds):
        calls.append((messages, timeout_seconds))
        return label
    monkeypatch.setattr('drill_ir.demo.scope.invoke_chat_model', invoke)
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    monkeypatch.setenv('OPENAI_MODEL', 'configured-model')
    history = [HistoryTurn(question='Xe máy vượt đèn đỏ?', answer='Trả lời cũ')] if with_history else []
    assert classify_question(question, history) == Intent(label)
    messages, timeout = calls[0]
    assert timeout == 30.0
    assert messages[1:-1] == history_messages(history)
    assert messages[-1] == {'role': 'user', 'content': question}
