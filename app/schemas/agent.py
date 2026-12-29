from pydantic import BaseModel, Field


class AgentQueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    session_id: str | None = Field(default=None, min_length=1, max_length=36)
    max_tool_calls: int = Field(default=6, ge=1, le=6)


class AgentToolCallRead(BaseModel):
    name: str
    arguments: dict
    ok: bool
    error: str | None = None


class AgentQueryResponse(BaseModel):
    answer: str
    model: str
    session_id: str | None
    tool_calls: list[AgentToolCallRead]
    total_tool_calls: int
    correlation_id: str | None
