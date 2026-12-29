from types import SimpleNamespace

from google.genai import types
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import AuditLog
from app.services.agent.gemini_agent import run_investigation


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)
        self.closed = False

    def close(self):
        self.closed = True


def make_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return Session(engine)


def test_gemini_agent_returns_final_answer_without_tools():
    db = make_db()
    client = FakeClient([
        SimpleNamespace(function_calls=[], text="There are no matching events.")
    ])
    try:
        result = run_investigation(
            db,
            query="Were any intrusion events recorded?",
            client=client,
        )
        assert result.answer == "There are no matching events."
        assert result.total_tool_calls == 0
        actions = set(
            db.scalars(select(AuditLog.action)).all()
        )
        assert "agent.query.started" in actions
        assert "agent.query.completed" in actions
    finally:
        db.close()


def test_gemini_agent_manually_executes_tool_and_returns_result_to_model():
    db = make_db()
    call = SimpleNamespace(name="get_system_status", args={})
    model_content = types.Content(
        role="model",
        parts=[types.Part.from_function_call(name="get_system_status", args={})],
    )
    client = FakeClient([
        SimpleNamespace(
            function_calls=[call],
            candidates=[SimpleNamespace(content=model_content)],
            text=None,
        ),
        SimpleNamespace(
            function_calls=[],
            text="The system is using SQLite and no sessions are recorded.",
        ),
    ])
    try:
        result = run_investigation(
            db,
            query="Summarize the current system status.",
            client=client,
        )

        assert result.answer.startswith("The system is using SQLite")
        assert result.total_tool_calls == 1
        assert result.tool_calls[0].name == "get_system_status"
        assert result.tool_calls[0].ok is True
        assert len(client.models.calls) == 2
        assert client.models.calls[0]["config"].automatic_function_calling.disable
        second_contents = client.models.calls[1]["contents"]
        assert second_contents[-1].role == "user"
        assert second_contents[-1].parts[0].function_response.name == "get_system_status"
        audit_actions = db.scalars(select(AuditLog.action)).all()
        assert "agent.tool.invoked" in audit_actions
        assert "agent.query.completed" in audit_actions
    finally:
        db.close()


def test_gemini_provider_failure_persists_stage_and_sanitized_detail():
    import json

    db = make_db()

    class FailingModels:
        def generate_content(self, **kwargs):
            raise RuntimeError(
                "403 PERMISSION_DENIED: API key=AIza" + "A" * 35 + " is restricted"
            )

    class FailingClient:
        models = FailingModels()

        def close(self):
            pass

    try:
        try:
            run_investigation(
                db,
                query="Summarize security events.",
                client=FailingClient(),
            )
            assert False, "Expected the provider failure to be raised"
        except RuntimeError:
            pass

        failed = db.scalar(
            select(AuditLog).where(AuditLog.action == "agent.query.failed")
        )
        assert failed is not None
        assert "gemini_generate_content" in failed.message
        assert "[REDACTED_API_KEY]" in failed.message
        assert "AIza" not in failed.message
        context = json.loads(failed.context_json)
        assert context["failure_stage"] == "gemini_generate_content"
        assert context["error_type"] == "RuntimeError"
        assert "[REDACTED_API_KEY]" in context["error_detail"]
    finally:
        db.close()
