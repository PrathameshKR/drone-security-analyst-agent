from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import SurveillanceSession
from app.db.session import get_db
from app.schemas.agent import AgentQueryRequest, AgentQueryResponse, AgentToolCallRead
from app.services.agent.gemini_agent import run_investigation

router = APIRouter()


@router.post("/agent/query", response_model=AgentQueryResponse)
def query_agent(
    payload: AgentQueryRequest,
    db: Session = Depends(get_db),
) -> AgentQueryResponse:
    """Ask Gemini to investigate stored surveillance evidence using read-only tools."""
    if not settings.gemini_api_key:
        raise HTTPException(
            status_code=503,
            detail="Gemini is not configured. Set GEMINI_API_KEY in the environment.",
        )

    if payload.session_id and db.get(SurveillanceSession, payload.session_id) is None:
        raise HTTPException(status_code=404, detail="Surveillance session not found")

    try:
        result = run_investigation(
            db,
            query=payload.query,
            session_id=payload.session_id,
            max_tool_calls=payload.max_tool_calls,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="The Gemini investigation could not be completed. Check server logs using the X-Correlation-ID.",
        ) from exc

    return AgentQueryResponse(
        answer=result.answer,
        model=result.model,
        session_id=result.session_id,
        tool_calls=[
            AgentToolCallRead(
                name=call.name,
                arguments=call.arguments,
                ok=call.ok,
                error=call.error,
            )
            for call in result.tool_calls
        ],
        total_tool_calls=result.total_tool_calls,
        correlation_id=result.correlation_id,
    )
