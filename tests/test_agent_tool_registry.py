from app.services.agent.tool_registry import AgentToolRegistry, ToolCallBudget


def test_tool_registry_exposes_bounded_read_only_surveillance_tools():
    registry = AgentToolRegistry()
    tools = registry.describe_tools()
    names = {tool["name"] for tool in tools}

    assert names == {
        "get_system_status",
        "search_sessions",
        "search_events",
        "search_tracks",
        "get_track_history",
        "get_frame_evidence",
        "get_video_timeline",
        "get_zone_configuration",
    }
    assert all(tool["read_only"] for tool in tools)
    assert all(not tool["requires_confirmation"] for tool in tools)
    assert registry.max_tool_calls_per_investigation == 6


def test_tool_declarations_include_json_argument_schemas():
    declarations = AgentToolRegistry().list_declarations()
    by_name = {tool["name"]: tool for tool in declarations}

    assert by_name["search_events"]["parameters"]["type"] == "object"
    assert "session_id" in by_name["search_events"]["parameters"]["properties"]
    assert by_name["get_track_history"]["parameters"]["properties"]["track_id"][
        "type"
    ] == "integer"


def test_registry_validates_arguments_and_enforces_call_budget():
    registry = AgentToolRegistry()
    budget = ToolCallBudget(max_calls=2)

    unknown = registry.execute(None, "not_registered", {}, budget=budget)
    invalid = registry.execute(None, "get_frame_evidence", {}, budget=budget)
    exhausted = registry.execute(None, "get_system_status", {}, budget=budget)

    assert unknown["error"] == "unknown_tool"
    assert invalid["error"] == "invalid_arguments"
    assert exhausted["error"] == "tool_call_budget_exhausted"
    assert budget.calls_used == 2
