---
name: build-graph
description: Build or modify an experiment graph correctly (node types, ports, params, validation).
---
- Call `list_node_types` first: it is the only source of node types, ports and
  params. Unknown params fail validation by design.
- Prefer copying an example (`edit_graph(graph_id=new, copy_from=example, ops=...)`)
  over building from nothing.
- Ops: add_node, remove_node, set_param (null resets), connect, disconnect, rename.
  Connections go `from: "<node>.<out_port>"` to `to: "<node>.<in_port>"`; port
  kinds must match.
- Trainers chained by their model ports become stages of one run (a pipeline).
- To continue from an earlier run use `models.from_checkpoint` with a ref like
  `run:latest-sft` or `run:<id>/final`.
- After editing, read the returned problems and fix them before launching.
