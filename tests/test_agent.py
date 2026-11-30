"""Agent v0: tools, provider config, the approval loop, and the API.

No network: every model reply comes from `ScriptedProvider`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from fresnel.agent import (
    Agent,
    Reply,
    ScriptedProvider,
    SessionStore,
    ToolCall,
    Workspace,
)
from fresnel.agent.providers import (
    OpenAICompatible,
    ProviderConfig,
    ProviderError,
    describe_config,
    list_models,
    parse_reply,
)
from fresnel.agent.tools import TOOLS, ToolError, apply_ops
from fresnel.graph.schema import Graph
from fresnel.runtime import control

SFT = "01JF0ARITH0SFT00000000001"
ADD_ARITH = [
    {"op": "add_node", "id": "data", "type": "data.arithmetic"},
    {
        "op": "add_node",
        "id": "model",
        "type": "models.nano_gpt",
        "params": {"n_layer": 1},
    },
]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(control, "FRESNEL_HOME", tmp_path)
    return tmp_path


@pytest.fixture
def ws(home: Path) -> Workspace:
    return Workspace(home)


def call(name: str, cid: str = "c1", **args: Any) -> ToolCall:
    return ToolCall(id=cid, name=name, arguments=args)


def calls(*tcs: ToolCall, text: str = "") -> Reply:
    return Reply(text=text, tool_calls=list(tcs))


# -- tools -------------------------------------------------------------------


def test_every_tool_has_an_object_schema() -> None:
    for t in TOOLS.values():
        s = t.schema()["function"]
        assert s["parameters"]["type"] == "object"
        assert set(s["parameters"]["required"]) <= set(s["parameters"]["properties"])
        assert t.risk in ("read", "edit", "act")
    assert TOOLS["launch_run"].risk == "act"
    assert TOOLS["edit_graph"].risk == "edit"


def test_read_tools_on_examples(ws: Workspace) -> None:
    palette = TOOLS["list_node_types"].call(ws, {"category": "training"})
    assert {n["type"] for n in palette["Training"]} >= {"train.sft", "train.grpo"}
    graphs = TOOLS["list_graphs"].call(ws, {})
    assert any(g["id"] == SFT for g in graphs)
    doc = TOOLS["read_graph"].call(ws, {"graph_id": SFT})
    assert doc["problems"] == []
    assert "pos" not in doc["graph"]["nodes"][0]
    assert (
        "import fresnel" in TOOLS["compile_graph"].call(ws, {"graph_id": SFT})["source"]
    )


def test_edit_graph_creates_and_reports_problems(ws: Workspace) -> None:
    out = TOOLS["edit_graph"].call(ws, {"graph_id": "mine", "ops": ADD_ARITH})
    assert out["nodes"] == 2
    assert ws.store.exists("mine")
    out = TOOLS["edit_graph"].call(
        ws,
        {
            "graph_id": "mine",
            "ops": [
                {"op": "set_param", "node": "model", "name": "n_layer", "value": None}
            ],
        },
    )
    assert "n_layer" not in ws.store.get("mine").node("model").params


def test_edit_graph_copy_from(ws: Workspace) -> None:
    source = ws.store.get(SFT)
    out = TOOLS["edit_graph"].call(
        ws,
        {
            "graph_id": "copy",
            "copy_from": SFT,
            "ops": [{"op": "set_param", "node": "train", "name": "steps", "value": 7}],
        },
    )
    assert out["nodes"] == len(source.nodes) and out["problems"] == []
    assert ws.store.get("copy").node("train").params["steps"] == 7
    assert "steps" not in ws.store.get(SFT).node("train").params or (
        ws.store.get(SFT).node("train").params["steps"] != 7
    )
    with pytest.raises(ToolError, match="already exists"):
        TOOLS["edit_graph"].call(ws, {"graph_id": "copy", "copy_from": SFT, "ops": []})


def test_apply_ops_errors_are_tool_errors() -> None:
    g = Graph(id="g")
    with pytest.raises(ToolError, match="no node"):
        apply_ops(g, [{"op": "set_param", "node": "x", "name": "a", "value": 1}])
    with pytest.raises(ToolError, match="missing field"):
        apply_ops(g, [{"op": "add_node", "id": "a"}])
    with pytest.raises(ToolError, match="unknown op"):
        apply_ops(g, [{"op": "explode"}])
    g2 = apply_ops(g, [*ADD_ARITH, {"op": "remove_node", "id": "data"}])
    assert [n.id for n in g2.nodes] == ["model"]


def test_new_nodes_go_right_of_a_laid_out_graph(ws: Workspace) -> None:
    base = ws.store.get(SFT)
    xmax = max(n.pos[0] for n in base.nodes)
    g = apply_ops(
        base, [{"op": "add_node", "id": "lens2", "type": "interp.logit_lens"}]
    )
    assert g.node("lens2").pos[0] > xmax


def test_control_unknown_run(ws: Workspace) -> None:
    with pytest.raises(ToolError, match="no run"):
        TOOLS["control_run"].call(ws, {"run_id": "nope", "command": "pause"})
    with pytest.raises(ToolError):
        TOOLS["control_run"].call(ws, {"run_id": "nope", "command": "explode"})
    assert TOOLS["list_runs"].call(ws, {}) == []


# -- provider ----------------------------------------------------------------


def test_provider_config_from_env() -> None:
    both = {"OPENROUTER_API_KEY": "sk-or-SECRET", "OPENAI_API_KEY": "sk-oa-SECRET"}
    cfg = ProviderConfig.from_env(both)
    assert cfg.kind == "openrouter" and cfg.model
    assert (
        ProviderConfig.from_env(both | {"FRESNEL_AGENT_PROVIDER": "openai"}).kind
        == "openai"
    )
    cfg = ProviderConfig.from_env({"OPENAI_API_KEY": "o", "FRESNEL_AGENT_MODEL": "m"})
    assert (cfg.kind, cfg.model) == ("openai", "m")
    assert cfg.headers() == {"Authorization": "Bearer o"}
    with pytest.raises(ProviderError, match="no provider configured"):
        ProviderConfig.from_env({})
    with pytest.raises(ProviderError, match="not configured"):
        ProviderConfig.from_env({"OPENAI_API_KEY": "o"}, kind="azure")
    assert describe_config({})["configured"] is False
    described = describe_config(both)
    assert [p["kind"] for p in described["providers"]] == ["openrouter", "openai"]
    assert "SECRET" not in json.dumps(described)


AZURE = {
    "AZURE_OPENAI_API_KEY": "az",
    "AZURE_OPENAI_ENDPOINT": "https://res.openai.azure.com/",
    "AZURE_OPENAI_DEPLOYMENT": "gpt4o-prod",
    "AZURE_OPENAI_DEPLOYMENTS": "gpt4o-prod, mini",
}


def test_azure_config() -> None:
    cfg = ProviderConfig.from_env(AZURE)
    assert cfg.kind == "azure"
    assert cfg.models == ("gpt4o-prod", "mini")
    assert cfg.headers() == {"api-key": "az"}
    assert cfg.chat_url() == (
        "https://res.openai.azure.com/openai/deployments/gpt4o-prod/chat/completions"
        "?api-version=2024-10-21"
    )
    assert "/deployments/mini/" in cfg.with_model("mini").chat_url()
    # Azure deployments come from config: no network.
    assert [m["id"] for m in list_models("azure", AZURE)] == ["gpt4o-prod", "mini"]


def test_list_models_parses_and_filters() -> None:
    class Resp:
        status_code = 200

        def __init__(self, body: dict[str, Any]) -> None:
            self.body = body

        def json(self) -> dict[str, Any]:
            return self.body

    seen: list[str] = []

    def fake_get(url: str, **kw: Any) -> Resp:
        seen.append(url)
        return Resp(
            {
                "data": [
                    {
                        "id": "b/tools",
                        "name": "B",
                        "context_length": 8000,
                        "supported_parameters": ["tools", "temperature"],
                    },
                    {"id": "a/notools", "supported_parameters": ["temperature"]},
                    {"id": "text-embedding-3-small"},
                    {"id": "gpt-4.1"},
                ]
            }
        )

    ids = [
        m["id"]
        for m in list_models("openrouter", {"OPENROUTER_API_KEY": "k"}, get=fake_get)
    ]
    assert ids == ["b/tools", "gpt-4.1", "text-embedding-3-small"]
    assert seen[-1] == "https://openrouter.ai/api/v1/models"
    ids = [
        m["id"] for m in list_models("openai", {"OPENAI_API_KEY": "o"}, get=fake_get)
    ]
    assert "text-embedding-3-small" not in ids and "gpt-4.1" in ids


def test_parse_reply() -> None:
    r = parse_reply(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "a",
                                "function": {
                                    "name": "list_runs",
                                    "arguments": '{"limit": 3}',
                                },
                            },
                            {
                                "id": "b",
                                "function": {"name": "x", "arguments": "{not json"},
                            },
                        ],
                    }
                }
            ]
        }
    )
    assert r.text == ""
    assert r.tool_calls[0].arguments == {"limit": 3}
    assert (
        r.tool_calls[1].arguments == {} and r.tool_calls[1].raw_arguments == "{not json"
    )
    with pytest.raises(ProviderError):
        parse_reply({"error": {"message": "bad key"}})


# -- loop --------------------------------------------------------------------


def make(
    ws: Workspace, *replies: Reply, autonomy: str = "ask"
) -> tuple[Agent, str, ScriptedProvider]:
    provider = ScriptedProvider(replies)
    agent = Agent(provider, ws)
    sid = agent.store.create(autonomy).id
    return agent, sid, provider


def kinds(agent: Agent, sid: str) -> list[str]:
    return [e.kind for e in agent.store.get(sid).events]


def test_read_tools_run_without_asking(ws: Workspace) -> None:
    agent, sid, provider = make(ws, calls(call("list_runs")), Reply(text="no runs yet"))
    s = agent.send(sid, "any runs?")
    assert s.status == "idle"
    assert kinds(agent, sid) == ["user", "tool_call", "tool_result", "assistant"]
    # The model saw the system prompt, the question, and the tool result.
    roles = [m["role"] for m in provider.seen[-1]]
    assert roles == ["system", "user", "assistant", "tool"]


def test_doomed_edit_fails_without_asking(ws: Workspace) -> None:
    bad = [{"op": "set_param", "node": "nope", "name": "a", "value": 1}]
    agent, sid, _ = make(
        ws,
        calls(call("edit_graph", graph_id="g", ops=bad)),
        Reply(text="that node does not exist"),
    )
    s = agent.send(sid, "edit it")
    assert s.status == "idle" and not s.queue
    result = next(e for e in s.events if e.kind == "tool_result")
    assert not result.data["ok"] and "no node" in str(result.data["result"])
    assert "approval" not in kinds(agent, sid)
    assert not ws.store.exists("g")


def test_edit_waits_for_approval_then_continues(ws: Workspace) -> None:
    agent, sid, _ = make(
        ws,
        calls(call("edit_graph", graph_id="mine", ops=ADD_ARITH)),
        Reply(text="done"),
    )
    s = agent.send(sid, "build me a graph", {"graph_id": "mine"})
    assert s.status == "waiting" and s.pending and s.pending["name"] == "edit_graph"
    assert not ws.store.exists("mine")
    assert "graph_id='mine'" in s.messages[1]["content"]

    s = agent.resolve(sid, approve=True)
    assert s.status == "idle"
    assert ws.store.exists("mine")
    assert kinds(agent, sid)[-3:] == ["approval", "tool_result", "assistant"]


def test_rejection_goes_back_to_the_model(ws: Workspace) -> None:
    agent, sid, provider = make(
        ws,
        calls(call("edit_graph", graph_id="mine", ops=ADD_ARITH)),
        Reply(text="ok, not changing it"),
    )
    agent.send(sid, "edit")
    s = agent.resolve(sid, approve=False, note="too big")
    assert s.status == "idle" and not ws.store.exists("mine")
    assert (
        "rejected" in provider.seen[-1][-1]["content"]
        and "too big" in provider.seen[-1][-1]["content"]
    )


def test_auto_runs_edits_but_launch_still_asks(ws: Workspace) -> None:
    agent, sid, _ = make(
        ws,
        calls(
            call("edit_graph", "e1", graph_id="mine", ops=ADD_ARITH),
            call("launch_run", "l1", graph_id="mine"),
        ),
        Reply(text="unreachable in this test"),
        autonomy="auto",
    )
    s = agent.send(sid, "go")
    assert ws.store.exists("mine")
    assert s.status == "waiting" and s.pending and s.pending["name"] == "launch_run"
    # Rejecting it: nothing launched.
    agent.resolve(sid, approve=False)
    assert TOOLS["list_runs"].call(ws, {}) == []


def test_suggest_mode_offers_only_read_tools(ws: Workspace) -> None:
    agent, sid, _ = make(
        ws,
        calls(call("edit_graph", graph_id="m", ops=ADD_ARITH)),
        Reply(text="ok"),
        autonomy="suggest",
    )
    s = agent.send(sid, "edit it")
    assert s.status == "idle" and not ws.store.exists("m")
    results = [e for e in s.events if e.kind == "tool_result"]
    assert results and not results[0].data["ok"]


def test_tool_errors_are_returned_not_raised(ws: Workspace) -> None:
    agent, sid, _ = make(
        ws,
        calls(call("read_graph", graph_id="nope"), call("no_such_tool", "c2")),
        Reply(text="sorry"),
    )
    s = agent.send(sid, "read nope")
    oks = [e.data["ok"] for e in s.events if e.kind == "tool_result"]
    assert oks == [False, False] and s.status == "idle"


def test_provider_error_marks_session(ws: Workspace) -> None:
    class Broken(ScriptedProvider):
        def complete(self, messages: Any, tools: Any) -> Reply:
            raise ProviderError("401 bad key")

    agent = Agent(Broken([]), ws)
    sid = agent.store.create().id
    s = agent.send(sid, "hi")
    assert s.status == "error" and s.events[-1].data["text"] == "401 bad key"


def test_session_provider_and_model_choice(ws: Workspace) -> None:
    built: list[tuple[str | None, str | None]] = []

    class Named(ScriptedProvider):
        def __init__(self, kind: str, model: str) -> None:
            super().__init__([Reply(text=f"hi from {model}")])
            self.name, self.model = kind, model

    def factory(kind: str | None, model: str | None) -> Named:
        built.append((kind, model))
        return Named(kind or "openrouter", model or "default-model")

    agent = Agent(None, ws, factory=factory)
    sid = agent.store.create().id
    s = agent.send(sid, "hi")
    assert (s.provider, s.model) == ("openrouter", "default-model")  # default pinned
    agent.configure(sid, provider="azure", model="mini")
    s = agent.send(sid, "again")
    assert built[-1] == ("azure", "mini")
    assert s.events[-1].data["text"] == "hi from mini"
    assert any(e.kind == "info" and "azure:mini" in e.data["text"] for e in s.events)
    # Switching provider without a model resets the model to that provider's default.
    assert agent.configure(sid, provider="openai").model == ""


def test_sessions_persist(ws: Workspace) -> None:
    agent, sid, _ = make(ws, Reply(text="hello"))
    agent.send(sid, "hi there")
    store = SessionStore(ws.home)
    assert store.list()[0]["title"] == "hi there"
    assert store.get(sid).events[-1].data["text"] == "hello"
    with pytest.raises(Exception, match="invalid"):
        store.path("../x")


# -- API ---------------------------------------------------------------------


def test_api_session_roundtrip(home: Path) -> None:
    from fastapi.testclient import TestClient

    from api.main import app

    app.state.agent_provider = ScriptedProvider(
        [
            calls(call("edit_graph", graph_id="api_g", ops=ADD_ARITH)),
            Reply(text="built"),
        ]
    )
    try:
        c = TestClient(app)
        assert "tools" in c.get("/agent/config").json()
        sid = c.post("/agent/sessions", json={"autonomy": "ask"}).json()["id"]

        def wait(status: str) -> dict[str, Any]:
            for _ in range(100):
                s = c.get(f"/agent/sessions/{sid}").json()
                if s["status"] == status and not s["busy"]:
                    return s
                time.sleep(0.02)
            raise AssertionError(f"never reached {status}: {s['status']}")

        assert (
            c.post(
                f"/agent/sessions/{sid}/messages", json={"text": "build"}
            ).status_code
            == 202
        )
        s = wait("waiting")
        assert s["queue"][0]["name"] == "edit_graph"
        assert (
            c.post(f"/agent/sessions/{sid}/messages", json={"text": "x"}).status_code
            == 409
        )

        with c.websocket_connect(f"/ws/agent/{sid}") as socket:
            tick = socket.receive_json()
            assert tick["status"] == "waiting" and tick["events"][0]["kind"] == "user"

        assert (
            c.post(
                f"/agent/sessions/{sid}/approval", json={"approve": True}
            ).status_code
            == 202
        )
        s = wait("idle")
        assert s["events"][-1]["data"]["text"] == "built"
        assert c.get("/graphs/api_g").status_code == 200
        assert (
            c.patch(f"/agent/sessions/{sid}", json={"autonomy": "auto"}).json()[
                "autonomy"
            ]
            == "auto"
        )
        assert c.delete(f"/agent/sessions/{sid}").status_code == 204
        assert c.get(f"/agent/sessions/{sid}").status_code == 404
    finally:
        del app.state.agent_provider
        if hasattr(app.state, "agent"):
            del app.state.agent


def test_azure_accepts_openai_library_names() -> None:
    # the spellings the `openai` AzureOpenAI client reads, in any case
    env = {
        "azure_open_ai_api_key": "k",
        "Azure_Endpoint": "https://res.openai.azure.com/openai/deployments/x/",
        "OPENAI_API_VERSION": "2024-06-01",
        "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4o",
    }
    cfg = ProviderConfig.from_env(env, kind="azure")
    assert cfg.base_url == "https://res.openai.azure.com"
    assert cfg.api_version == "2024-06-01"
    assert cfg.chat_url() == (
        "https://res.openai.azure.com/openai/deployments/gpt-4o/chat/completions"
        "?api-version=2024-06-01"
    )


def test_azure_without_deployment_is_offered_but_asks_for_one() -> None:
    env = {
        "AZURE_OPENAI_API_KEY": "k",
        "AZURE_ENDPOINT": "https://res.openai.azure.com",
    }
    cfg = ProviderConfig.from_env(env, kind="azure")
    assert cfg.model == "" and cfg.models == ()
    with pytest.raises(ProviderError, match="deployment"):
        OpenAICompatible(cfg)
    assert OpenAICompatible(cfg.with_model("my-dep")).model == "my-dep"


@pytest.mark.parametrize(
    "endpoint, base",
    [
        ("https://openai-gw.corp.example/", "https://openai-gw.corp.example"),
        ("https://gw.corp.example/llm/azure", "https://gw.corp.example/llm/azure"),
        ("https://gw.corp.example/llm/openai", "https://gw.corp.example/llm"),
        (
            "https://r.openai.azure.com/openai/deployments/x/chat",
            "https://r.openai.azure.com",
        ),
    ],
)
def test_azure_internal_endpoints_kept(endpoint: str, base: str) -> None:
    env = {"AZURE_API_KEY": "k", "AZURE_ENDPOINT": endpoint, "API_VERSION": "v1"}
    cfg = ProviderConfig.from_env(env, kind="azure").with_model("dep")
    assert (
        cfg.chat_url()
        == f"{base}/openai/deployments/dep/chat/completions?api-version=v1"
    )


def test_reply_content_as_parts_becomes_text() -> None:
    body = {
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "text", "text": "hello "},
                        {"type": "text", "text": "there"},
                    ]
                }
            }
        ]
    }
    assert parse_reply(body).text == "hello there"
