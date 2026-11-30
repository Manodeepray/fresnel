# Remote: train on a GPU machine, use the UI from your laptop

## What it is

The backend (API, runs, checkpoints, metrics) lives on the GPU machine. Your
browser stays on your laptop. Nothing heavy crosses the network: the UI is
static files, and live metrics are small JSON ticks.

## The recommended setup (SSH tunnel)

On the GPU machine, once:

```bash
git clone <repo> fresnel && cd fresnel
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"          # CUDA torch: see install.md
cd ui && npm install && npm run build && cd ..   # or build on your laptop and copy ui/dist over
```

Start the server inside tmux (or screen) so it survives disconnects:

```bash
tmux new -s fresnel
fresnel serve                     # listens on 127.0.0.1:8000 only
```

On your laptop:

```bash
ssh -N -L 8000:localhost:8000 you@gpu-box
# open http://localhost:8000
```

VS Code / Cursor Remote-SSH does the same tunnelling for you: open the
forwarded port from the Ports panel.

**What survives what:**
- Closing your laptop or dropping SSH: runs keep training (each run is its own
  process, started with `start_new_session`). Reconnect and reattach from the
  Runs or Training tab.
- Restarting `fresnel serve`: runs are untouched. The server never owns a run.
- Rebooting the GPU machine kills runs. Resume from their last checkpoint
  (`models.from_checkpoint` with `run:<id>`).

## Without a tunnel (exposed port)

```bash
fresnel serve --host 0.0.0.0 --port 8000
# FRESNEL on http://0.0.0.0:8000/?token=…
```

A random token is generated and printed. Open that URL once and the token is
stored in a cookie. Scripts send `Authorization: Bearer <token>`. Pass
`--token` to choose your own.

**Prefer the tunnel.** This API compiles and launches Python. Anyone who has
the token can run code on the GPU machine, and the connection is plain HTTP.
Use the exposed mode only on a network you trust, or put it behind a reverse
proxy with TLS.

## How it works

- `fresnel serve` (`fresnel/cli.py`, `cmd_serve`) → `api/serve.py`
  `create_app`: mounts the API at `/api` and `ui/dist` at `/`. The UI already
  calls `/api/...` (the same paths the Vite dev proxy uses), so it needs no
  configuration.
- Loopback: `TrustedHostMiddleware` rejects requests whose `Host` isn't
  localhost, which blocks DNS-rebinding attacks from web pages.
- Exposed: `TokenGate` checks every HTTP request and WebSocket handshake.
- Paths: `FRESNEL_HOME` is absolute and the metrics DB resolves against it, so
  starting the server from another directory still finds every run.

Tests: `tests/test_serve.py`.

## Your notes

