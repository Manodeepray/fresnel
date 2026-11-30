# Plugins (`fresnel/runtime/plugins.py`, `fresnel/registry.py`)

## What it is

A way to add **new node types and new Inspector analyses without editing
FRESNEL**. A plugin is one Python file:

```
<FRESNEL_HOME>/plugins/fresnel_plugins/<name>.py   # the module
<FRESNEL_HOME>/plugins/tests/test_<name>.py        # its test, kept for reference
```

It can hold three things:

- **library functions**: the real work, usable from plain Python;
- **node declarations** (`@register_node`) whose `target` is
  `fresnel_plugins.<name>.<function>`;
- **Inspector functions** `inspect_<what>(adapter, **kwargs) -> dict`, which the
  agent's `inspect_plugin` tool runs on any checkpoint.

A complete working example is `tests/fixtures/plugin_lowercase.py`: a dataset
node over lowercased text, plus `inspect_norms`.

## Why it exists

The `transformers`-style expandability goal (CLAUDE.md §4), and the agent's
"write a new node" ability, which you asked to be *install after approval*.
Plugins keep the load-bearing rule: a node is a thin declaration over a library
function, and codegen just emits an import. Nothing about compile or launch is
special-cased.

## How it works

1. **Install** (`install`, `plugins.py:250`). This is the only way a plugin
   arrives, and the agent's `write_node` tool calls it after you approve:
   - writes the code into a fresh staging dir;
   - runs a checker **in a separate Python process** (`_CHECK`, `:195`). The
     checker imports the module, then lists the nodes it registered. It
     requires each node's `target` to be a function inside this plugin, and
     the descriptors to serialise;
   - runs the plugin's pytest, also out of process;
   - only on a pass, copies the module into place, then loads or reloads it in
     the server (`registry.reload_plugin`, `registry.py:172`).

   Untested code is never imported into the server process.
2. **Load** (`registry.load_plugins`, `registry.py:141`). This puts the plugin
   dir on `sys.path` and imports every `fresnel_plugins/*.py`. A module that
   fails to import goes into `plugin_errors()` (`:182`) and is skipped. The
   dir is remembered, so later `load_builtin_nodes()` calls (`:114`) pick up
   new plugins. `plugins.enable(home)` (`plugins.py:53`) is called by the API
   at startup, by the CLI, and by `launch.prepare`.
3. **Run.** `launch` sets the child's `PYTHONPATH` to `plugins.pythonpath(home)`
   (`plugins.py:58`), so the compiled `run.py` can `import fresnel_plugins.<name>`.
4. **List** (`list_plugins`, `:164`): each plugin's module, its node types,
   its `inspect_*` functions, its import error, if any, and its **author**
   (`agent` or `user`, kept in `<home>/plugins/meta/<name>.json`).
5. **Reinstall** unloads the module's old node types first
   (`registry.unload_plugin`, `registry.py:182`), so a renamed node does not
   linger. **Remove** (`remove`, `plugins.py:332`) deletes the module, its saved
   test and meta, and unloads its nodes from the palette at once.

## By hand: the node editor (added 2026-12-01)

Every node the agent writes is saved (`<home>/plugins/fresnel_plugins/`), and
you can write your own the same way. In the Canvas palette:

- **`+ new`** opens the node editor (`ui/src/components/NodeEditor.tsx`). It
  starts from a working template (`plugins.template`, `plugins.py:95`): a
  library function, a thin node class, an `inspect_*` example, and a test.
  **test & install** posts to `POST /plugins`, which calls the same `install`
  the agent uses (author `user`).
- The left column lists **saved nodes**, the agent's and yours, with who wrote
  them. Open one to read, edit and reinstall it, or delete it.
- In the palette, plugin nodes carry an `agent · edit` / `you · edit` tag and
  are also grouped under **my nodes**.

Endpoints (`api/plugins.py`): `GET /plugins` (`:37`), `GET /plugins/template`
(`:43`), `GET /plugins/{name}` (`:52`), `POST /plugins` (`:61`),
`DELETE /plugins/{name}` (`:70`).

## Security

A plugin is ordinary Python with **your** permissions. The out-of-process test
proves it works; it does not prove it is harmless. That is why the agent's
`write_node` is an `act` tool and always asks: read the code in the approval
panel before approving. The node editor's install is the same: anyone who can reach the API
can run code, so serve with `--token` on shared networks (`remote.md`).

## How to rebuild it from scratch

1. Give the registry a list of plugin dirs and a `load_plugins(dir)` that
   imports `fresnel_plugins/*.py`, catching errors per module.
2. Make the launcher add the dir to `PYTHONPATH`.
3. Write `install`: stage the file, run an import-and-check script and pytest
   with `subprocess.run`, then copy the file into place and reload it.

## How to extend it

- Write a plugin by hand: drop a file in `<home>/plugins/fresnel_plugins/`
  and restart the server, or call `fresnel.runtime.plugins.install(...)` from
  Python to get the checks.
- Copy `tests/fixtures/plugin_lowercase.py` as a starting point. The agent's
  `write-node` skill embeds the same file.
- Replacing a plugin reloads its module. A node type you *removed* stays
  registered until the server restarts.

## Your notes
