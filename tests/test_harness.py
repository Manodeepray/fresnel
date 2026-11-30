"""Agent harness: plugins, checkpoints, evaluation, datasets, skills, profiles, tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import fresnel.registry as registry  # noqa: E402
import fresnel.runtime.control as control  # noqa: E402
from fresnel.agent import Agent, ScriptedProvider, SessionStore, Workspace  # noqa: E402
from fresnel.agent.profiles import PROFILES, get_profile  # noqa: E402
from fresnel.agent.providers import Reply, ToolCall  # noqa: E402
from fresnel.agent.skills import all_skills, parse  # noqa: E402
from fresnel.agent.tools import TOOLS, ToolError, precheck  # noqa: E402
from fresnel.lib.models import nano_gpt  # noqa: E402
from fresnel.lib.tasks import arithmetic  # noqa: E402
from fresnel.lib.train import sft  # noqa: E402
from fresnel.runtime import checkpoints, datasets, plugins  # noqa: E402
from fresnel.runtime.evaluation import evaluate_checkpoint  # noqa: E402

PLUGIN = (Path(__file__).parent / "fixtures" / "plugin_lowercase.py").read_text()
BROKEN = PLUGIN.replace("fresnel_plugins.lowercase.", "fresnel_plugins.broken.")
PLUGIN_TEST = """
from fresnel_plugins.lowercase import lowercase_chars

def test_lowercases(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("Hello World " * 40)
    ds = lowercase_chars(str(p), block_size=8)
    assert "H" not in ds.stoi and "h" in ds.stoi
"""


@pytest.fixture(scope="module")
def home(tmp_path_factory: Any) -> Any:
    """A home with one tiny SFT run (checkpoint + graph.json)."""
    home = tmp_path_factory.mktemp("home")
    mp = pytest.MonkeyPatch()
    mp.setattr(control, "FRESNEL_HOME", home)
    torch.manual_seed(0)
    task = arithmetic(n_digits=2, block_size=16)
    model = nano_gpt(task, n_layer=2, n_head=2, d_model=32, block_size=16)
    sft(
        model,
        task,
        steps=3,
        batch_size=4,
        eval_every=0,
        checkpoint_every=0,
        warmup_steps=1,
        control=control.ControlFile(run_id="r1", home=home),
    ).start()
    graph = {
        "name": "tiny sft",
        "nodes": [
            {"id": "d", "type": "data.arithmetic", "params": {"block_size": 16}},
            {"id": "t", "type": "train.sft", "params": {}},
        ],
    }
    (home / "runs" / "r1" / "graph.json").write_text(json.dumps(graph))
    yield home
    mp.undo()


@pytest.fixture
def clean_plugins() -> Any:
    """Undo a plugin install's global effects (registry, modules, sys.path)."""
    before = set(registry.all_nodes())
    yield
    for name in set(registry.all_nodes()) - before:
        registry._REGISTRY.pop(name)
    for mod in [m for m in sys.modules if m.startswith("fresnel_plugins")]:
        del sys.modules[mod]
    for d in list(registry._PLUGIN_DIRS):
        registry._PLUGIN_DIRS.remove(d)
        if str(d) in sys.path:
            sys.path.remove(str(d))


# -- checkpoints & evaluation ---------------------------------------------------


def test_checkpoints_listed_and_refs_guarded(home: Path) -> None:
    refs = [c["ref"] for c in checkpoints.list_checkpoints(home)]
    assert "run:r1/final" in refs
    assert checkpoints.list_checkpoints(home)[0]["trainer"] == "train.sft"
    with pytest.raises(checkpoints.CheckpointError):
        checkpoints.checkpoint_path("/etc/passwd", home)
    with pytest.raises(checkpoints.CheckpointError):
        checkpoints.checkpoint_path("run:nope/final", home)


def test_evaluate_checkpoint(home: Path) -> None:
    out = evaluate_checkpoint("run:r1/final", n=8, home=home)
    assert out["val_loss"] > 0
    assert 0.0 <= out["val_accuracy"] <= 1.0
    assert out["samples"] and {"prompt", "expected", "got", "ok"} <= set(
        out["samples"][0]
    )


# -- datasets --------------------------------------------------------------------


def test_dataset_download_guards(home: Path) -> None:
    with pytest.raises(datasets.DatasetError):
        datasets.download("file:///etc/passwd", "x", home=home)
    with pytest.raises(datasets.DatasetError):
        datasets.download("https://example.com/a.txt", "../evil", home=home)
    assert datasets.list_datasets(home) == []


def test_dataset_download_writes_text(home: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(datasets, "_fetch_url", lambda url, cap: "abc " * 100)
    out = datasets.download("https://example.com/a.txt", "tiny", home=home)
    assert Path(out["path"]).read_text().startswith("abc")
    assert [d["name"] for d in datasets.list_datasets(home)] == ["tiny"]


# -- plugins --------------------------------------------------------------------


def test_plugin_install_registers_node(home: Path, clean_plugins: Any) -> None:
    out = plugins.install("lowercase", PLUGIN, PLUGIN_TEST, home=home)
    assert out["nodes"] == ["plugin.lowercase_chars"]
    assert out["inspect_functions"] == ["inspect_norms"]
    assert registry.has_node("plugin.lowercase_chars")
    assert str(plugins.plugin_dir(home).resolve()) in plugins.pythonpath(home)
    listed = plugins.list_plugins(home)
    assert listed[0]["nodes"] == ["plugin.lowercase_chars"] and not listed[0]["error"]
    # the inspect function runs on a real checkpoint
    fn = plugins.inspect_function("lowercase", "inspect_norms")
    norms = fn(checkpoints.load_model("run:r1/final", home=home))["norms"]
    assert len(norms) == 3  # embed + 2 layers


def test_plugin_compiles_into_a_script(home: Path, clean_plugins: Any) -> None:
    from fresnel.graph.compile import compile_graph
    from fresnel.graph.schema import Graph

    plugins.install("lowercase", PLUGIN, PLUGIN_TEST, home=home)
    raw = json.loads(Path("examples/graphs/nanogpt_logit_lens.json").read_text())
    for node in raw["nodes"]:
        if node["type"] == "data.char_dataset":
            node["type"] = "plugin.lowercase_chars"
            node["params"].pop("split", None)
    graph = Graph.from_dict(raw)
    assert "fresnel_plugins.lowercase" in compile_graph(graph)


@pytest.mark.parametrize(
    "code, test, why",
    [
        ("import not_a_module_xyz\n", "", "failed to import"),
        ("x = 1\n", "", "no nodes"),
        (BROKEN, "def test_x():\n    assert False\n", "test failed"),
        (
            BROKEN.replace("broken.lowercase_chars", "broken.missing"),
            "",
            "does not exist",
        ),
    ],
)
def test_plugin_rejected_is_not_installed(
    home: Path, clean_plugins: Any, code: str, test: str, why: str
) -> None:
    with pytest.raises(plugins.PluginError, match=why):
        plugins.install("broken", code, test, home=home)
    assert not (plugins.plugin_dir(home) / "fresnel_plugins" / "broken.py").exists()
    assert not registry.has_node("plugin.lowercase_chars")


# -- skills & profiles ----------------------------------------------------------


def test_skills_builtin_and_user_override(home: Path) -> None:
    names = set(all_skills(home))
    assert {"train-and-evaluate", "inspect-checkpoint", "write-node"} <= names
    (home / "skills").mkdir(exist_ok=True)
    (home / "skills" / "mine.md").write_text(
        "---\nname: build-graph\ndescription: mine\n---\nbody"
    )
    skill = all_skills(home)["build-graph"]
    assert (skill.source, skill.body) == ("user", "body")
    (home / "skills" / "mine.md").unlink()
    assert parse("no frontmatter", "x", "user").name == "x"


def test_profiles_restrict_tools() -> None:
    assert {"general", "inspect", "planner"} <= set(PROFILES)
    planner = {t.name for t in get_profile("planner").allowed()}
    assert planner and all(TOOLS[n].risk == "read" for n in planner)
    inspect = {t.name for t in get_profile("inspect").allowed()}
    assert "inspect_lens" in inspect and "write_node" in inspect
    assert "launch_run" not in inspect
    assert get_profile("nope").name == "general"
    assert "load_skill" in get_profile("inspect").system_prompt()


def test_planner_cannot_call_act_tools(home: Path) -> None:
    ws = Workspace(home)
    reply = Reply(
        text="",
        tool_calls=[ToolCall(id="c1", name="launch_run", arguments={"graph_id": "g"})],
    )
    agent = Agent(
        provider=ScriptedProvider([reply, Reply(text="ok")]),
        workspace=ws,
        store=SessionStore(home),
    )
    s = agent.store.create("auto", profile="planner")
    s = agent.send(s.id, "launch it")
    assert s.status == "idle"  # never waited for approval
    result = next(e for e in s.events if e.kind == "tool_result")
    assert not result.data["ok"] and "unavailable" in str(result.data["result"])
    assert "planner" in s.messages[0]["content"]


# -- tools -----------------------------------------------------------------------


def test_lab_tools_against_a_checkpoint(home: Path) -> None:
    ws = Workspace(home)
    ref = "run:r1/final"
    assert TOOLS["evaluate_checkpoint"].call(ws, {"ref": ref, "n": 8})["samples"]
    lens = TOOLS["inspect_lens"].call(ws, {"ref": ref, "text": "12+07="})
    assert len(lens["layers"]) == 3
    attn = TOOLS["inspect_attention"].call(ws, {"ref": ref, "text": "12+07="})
    assert "patterns" not in attn and attn["n_heads"] == 2
    patch = TOOLS["inspect_patching"].call(
        ws, {"ref": ref, "clean": "12+07=", "corrupt": "13+07="}
    )
    assert "results" in patch
    d = TOOLS["inspect_direction"].call(
        ws,
        {
            "ref": ref,
            "positive": ["19+01=", "28+05="],
            "negative": ["11+02=", "20+03="],
        },
    )
    assert "direction" not in d and "layer" in d
    w = TOOLS["inspect_weights"].call(ws, {"ref": ref, "compare_to": ref})
    assert all("svals" not in row for row in w["matrices"])
    with pytest.raises(ToolError):
        TOOLS["inspect_lens"].call(ws, {"ref": "/etc/passwd", "text": "x"})
    assert "evaluate_checkpoint" in TOOLS["load_skill"].call(
        ws, {"name": "train-and-evaluate"}
    )
    assert "class" in TOOLS["read_node_source"].call(ws, {"type": "data.arithmetic"})


def test_act_tool_prechecks(home: Path) -> None:
    ws = Workspace(home)
    with pytest.raises(ToolError, match="http"):
        precheck(ws, "download_dataset", {"source": "/etc/passwd", "name": "x"})
    with pytest.raises(ToolError, match="syntax"):
        precheck(
            ws, "write_node", {"name": "ok_name", "code": "def (", "test_code": "x=1"}
        )
    with pytest.raises(ToolError, match="test_code"):
        precheck(ws, "write_node", {"name": "ok_name", "code": "x=1", "test_code": ""})
    assert TOOLS["download_dataset"].risk == "act" and TOOLS["write_node"].risk == "act"


def test_plugin_template_installs_and_removes(
    home: Path, clean_plugins: Any, tmp_path: Path
) -> None:
    """The human starter template passes the same checks the agent's code must."""
    t = plugins.template("repeat_text")
    out = plugins.install(
        "repeat_text", t["code"], t["test_code"], home=home, author="user"
    )
    assert out["nodes"] == ["plugin.repeat_text"]
    listed = {p["name"]: p for p in plugins.list_plugins(home)}
    assert listed["repeat_text"]["author"] == "user"
    assert listed["repeat_text"]["inspect_functions"] == ["inspect_resid_norms"]
    src = plugins.read_plugin("repeat_text", home)
    assert "def repeat_text" in src["code"] and "def test_" in src["test_code"]
    # Reinstall with the node renamed: the old type leaves the registry.
    renamed = t["code"].replace('"plugin.repeat_text"', '"plugin.repeat_text2"')
    plugins.install("repeat_text", renamed, home=home)
    assert registry.has_node("plugin.repeat_text2")
    assert not registry.has_node("plugin.repeat_text")
    gone = plugins.remove("repeat_text", home)
    assert gone["nodes"] == ["plugin.repeat_text2"]
    assert not registry.has_node("plugin.repeat_text2")
    with pytest.raises(plugins.PluginError, match="no plugin"):
        plugins.read_plugin("repeat_text", home)
    with pytest.raises(plugins.PluginError):
        plugins.template("Bad-Name")


def test_plugins_api(home: Path, clean_plugins: Any) -> None:
    from fastapi.testclient import TestClient

    from api.main import app

    c = TestClient(app)
    t = c.get("/plugins/template", params={"name": "repeat_api"}).json()
    r = c.post(
        "/plugins",
        json={"name": "repeat_api", **{k: t[k] for k in ("code", "test_code")}},
    )
    assert r.status_code == 200, r.text
    assert any(
        p["name"] == "repeat_api" and p["author"] == "user"
        for p in c.get("/plugins").json()
    )
    assert "plugin.repeat_api" in str(c.get("/nodes").json())
    assert c.get("/plugins/repeat_api").json()["code"] == t["code"]
    bad = c.post("/plugins", json={"name": "broken_api", "code": "import nope_xyz\n"})
    assert bad.status_code == 422 and "failed to import" in bad.json()["detail"]
    assert c.delete("/plugins/repeat_api").status_code == 200
    assert c.get("/plugins/repeat_api").status_code == 404
    assert "plugin.repeat_api" not in str(c.get("/nodes").json())
