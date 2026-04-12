"""
mpc_server/server.py

MCP server + HTTP UI proxy for Metastable Propositional Calculus.

HTTP endpoints (localhost:7771):
  GET  /             → index.html
  GET  /models       → JSON catalogue {ollama:[…], anthropic:[…], google:[…]}
  POST /             → MPC actions (compile, read_claims, budget_estimate,
                       compile_sequence, free_energy_surface, ground_state)
  POST /setenv       → Persist an API key to .env (writes ANTHROPIC_API_KEY
                       or GOOGLE_API_KEY to the file alongside server.py)

MCP tools (stdio):  compile_text · read_claims · budget_estimate
"""
from __future__ import annotations

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types

import mpc_core
from mpc_core.router import DEFAULT_MODEL, all_models
from mpc_core.thermodynamics import free_energy_surface

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent.parent / "static"
_ENV_FILE   = Path(__file__).parent.parent / ".env"
_UI_PORT    = 7771


# ── .env helpers ──────────────────────────────────────────────────────────────

def _load_env_file():
    """Load variables from .env into os.environ (simple parser, no dependency)."""
    if not _ENV_FILE.exists():
        return
    for line in _ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


def _save_env_key(key_name: str, key_value: str):
    """Upsert a key=value line in the .env file."""
    lines = _ENV_FILE.read_text().splitlines() if _ENV_FILE.exists() else []
    updated = False
    for i, line in enumerate(lines):
        if line.strip().startswith(key_name + "="):
            lines[i] = f"{key_name}={key_value}"
            updated = True
            break
    if not updated:
        lines.append(f"{key_name}={key_value}")
    _ENV_FILE.write_text("\n".join(lines) + "\n")
    os.environ[key_name] = key_value


def _api_key_for(model: str, payload: dict) -> str:
    """Resolve the correct API key for a given model from payload → env."""
    if model.lower().startswith("gemini"):
        return (payload.get("google_api_key") or
                os.environ.get("GOOGLE_API_KEY", ""))
    return (payload.get("api_key") or
            os.environ.get("ANTHROPIC_API_KEY", ""))


# ── HTTP server ───────────────────────────────────────────────────────────────

class _UIHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors()
        self.end_headers()

    def do_GET(self):
        # ── /models catalogue ────────────────────────────────────────────────
        if self.path.rstrip("/") == "/models":
            data = json.dumps(all_models()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)
            return

        # ── Static files ─────────────────────────────────────────────────────
        path = self.path.lstrip("/") or "index.html"
        file_path = _STATIC_DIR / path
        if file_path.exists() and file_path.is_file():
            data = file_path.read_bytes()
            ct   = "text/html" if path.endswith(".html") else "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body   = self.rfile.read(length)

        # ── /setenv — persist API key to .env ────────────────────────────────
        if self.path.rstrip("/") == "/setenv":
            try:
                payload   = json.loads(body)
                key_name  = payload.get("key_name",  "ANTHROPIC_API_KEY")
                key_value = payload.get("key_value", "")
                if key_value:
                    _save_env_key(key_name, key_value)
                    out = json.dumps({"ok": True, "key_name": key_name}).encode()
                else:
                    out = json.dumps({"ok": False, "error": "empty value"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self._cors()
                self.end_headers()
                self.wfile.write(out)
            except Exception as exc:
                self._json_error(500, str(exc))
            return

        # ── / — MPC actions ──────────────────────────────────────────────────
        try:
            payload  = json.loads(body)
            action   = payload.get("action")
            model    = payload.get("model", DEFAULT_MODEL)
            api_key  = _api_key_for(model, payload)

            kwargs = dict(
                model=model,
                api_key=api_key,
                E_star=float(payload.get("E_star", 20.0)),
                alpha=float(payload.get("alpha",  1.0)),
                temperature=float(payload.get("temperature", 1.0)),
            )

            if action == "compile":
                result        = mpc_core.compile(payload["text"], **kwargs)
                response_data = result.to_dict()

            elif action == "compile_sequence":
                result        = mpc_core.compile_sequence(payload["texts"], **kwargs)
                response_data = result.to_dict()

            elif action == "read_claims":
                response_data = mpc_core.read_claims(
                    payload["claims"], api_key=api_key, model=model,
                    E_c=float(payload.get("E_c", 1.0)),
                    E_s=float(payload.get("E_s", 3.0)),
                )

            elif action == "budget_estimate":
                est = mpc_core.budget_estimate(
                    payload["N"],
                    payload["d_avg"],
                    payload["epsilon_min"],
                    float(payload.get("alpha",  1.0)),
                    float(payload.get("E_star", 20.0)),
                )
                response_data = {
                    "N": est.N,
                    "N_max": est.N_max if est.N_max != float("inf") else None,
                    "margin": est.margin if est.margin != float("inf") else None,
                    "interpretation": est.interpretation,
                }
            elif action == "free_energy_surface":
                # Build epsilon matrix from a pre-existing compile result
                # OR recompile from text
                if "text" in payload:
                    result  = mpc_core.compile(payload["text"], **kwargs)
                    compat  = result.compatibility_matrix
                    hyps    = result.hypotheses
                else:
                    # Accept raw epsilon matrix directly
                    N_local = int(payload.get("N", 4))
                    raw_eps = payload.get("epsilon_matrix", [[0]*N_local]*N_local)
                    surface = free_energy_surface(
                        raw_eps,
                        n_T=int(payload.get("n_T", 20)),
                        n_E=int(payload.get("n_E", 20)),
                    )
                    response_data = surface
                    self._send_json(response_data)
                    return

                # Build N×N matrix from CompatibilityEntry list
                N_local = len(hyps)
                ids     = [h.id for h in hyps]
                idx     = {hid: i for i, hid in enumerate(ids)}
                eps_mat = [[0.0] * N_local for _ in range(N_local)]
                for e in compat:
                    if e.hi in idx and e.hj in idx:
                        i, j = idx[e.hi], idx[e.hj]
                        eps_mat[i][j] = e.epsilon
                        eps_mat[j][i] = e.epsilon

                surface = free_energy_surface(
                    eps_mat,
                    n_T=int(payload.get("n_T", 20)),
                    n_E=int(payload.get("n_E", 20)),
                )
                surface["hypothesis_ids"] = ids
                response_data = surface

            elif action == "ground_state":
                # Solve spin-glass ground state from epsilon matrix
                raw_eps = payload.get("epsilon_matrix", [])
                from mpc_core.thermodynamics import find_ground_state
                gs = find_ground_state(raw_eps)
                response_data = gs

            else:
                self._json_error(400, f"Unknown action: {action}")
                return

            self._send_json(response_data)

        except Exception as exc:
            logger.exception("UI proxy error")
            self._json_error(500, str(exc))

    def _send_json(self, data):
        import math
        
        def _sanitize(obj):
            if isinstance(obj, float) and (math.isinf(obj) or math.isnan(obj)):
                return None
            if isinstance(obj, dict):
                return {k: _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize(v) for v in obj]
            return obj
            
        out = json.dumps(_sanitize(data)).encode()
        self.send_response(200)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(out)))
        self._cors()
        self.end_headers()
        self.wfile.write(out)

    def _json_error(self, code, msg):
        out = json.dumps({"error": msg}).encode()
        self.send_response(code)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(out)))
        self._cors()
        self.end_headers()
        self.wfile.write(out)


def _start_http_server():
    httpd = HTTPServer(("127.0.0.1", _UI_PORT), _UIHandler)
    print(f"MPC reference UI → http://localhost:{_UI_PORT}", flush=True)
    httpd.serve_forever()


# ── MCP tools ─────────────────────────────────────────────────────────────────

app = Server("mpc-server")

@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="compile_text",
            description=(
                "Analyse a passage of text using Metastable Propositional Calculus. "
                "Extracts hypotheses, assigns MPC phases (c/s/k/r), builds the "
                "compatibility/frustration matrix, computes free energy via QuTiP, "
                "solves spin-glass ground state, and returns Theorem 6.1 bound."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text":        {"type": "string"},
                    "model":       {"type": "string", "default": DEFAULT_MODEL},
                    "E_star":      {"type": "number", "default": 20.0},
                    "alpha":       {"type": "number", "default": 1.0},
                    "temperature": {"type": "number", "default": 1.0},
                },
                "required": ["text"],
            },
        ),
        types.Tool(
            name="compile_sequence",
            description=(
                "Analyse a multi-step reasoning trace using MPC. "
                "Maintains a cross-step Entity Ledger to track canonical entities, "
                "their phase evolution, and accumulated historical depth (η_i) across steps."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "texts":       {"type": "array", "items": {"type": "string"}},
                    "model":       {"type": "string", "default": DEFAULT_MODEL},
                    "E_star":      {"type": "number", "default": 20.0},
                },
                "required": ["texts"],
            },
        ),
        types.Tool(
            name="read_claims",
            description="Assign MPC phases to a list of claims.",
            inputSchema={
                "type": "object",
                "properties": {
                    "claims": {"type": "array", "items": {"type": "string"}},
                    "model":  {"type": "string", "default": DEFAULT_MODEL},
                    "E_c":    {"type": "number", "default": 1.0},
                    "E_s":    {"type": "number", "default": 3.0},
                },
                "required": ["claims"],
            },
        ),
        types.Tool(
            name="budget_estimate",
            description=(
                "Compute Theorem 6.1 bound N_max = O(√(2E*/αε_min d_avg)). "
                "No API call required."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "N":           {"type": "integer"},
                    "d_avg":       {"type": "number"},
                    "epsilon_min": {"type": "number"},
                    "alpha":       {"type": "number", "default": 1.0},
                    "E_star":      {"type": "number", "default": 20.0},
                },
                "required": ["N", "d_avg", "epsilon_min"],
            },
        ),
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    model   = arguments.get("model", DEFAULT_MODEL)

    try:
        if name == "compile_text":
            result = mpc_core.compile(
                arguments["text"],
                api_key=api_key,
                model=model,
                E_star=arguments.get("E_star", 20.0),
                alpha=arguments.get("alpha", 1.0),
                temperature=arguments.get("temperature", 1.0),
            )
            return [types.TextContent(type="text", text=json.dumps(result.to_dict(), indent=2))]

        elif name == "compile_sequence":
            result = mpc_core.compile_sequence(
                arguments["texts"],
                api_key=api_key,
                model=model,
                E_star=arguments.get("E_star", 20.0),
                alpha=arguments.get("alpha", 1.0),
                temperature=arguments.get("temperature", 1.0),
            )
            return [types.TextContent(type="text", text=json.dumps(result.to_dict(), indent=2))]

        elif name == "read_claims":
            result = mpc_core.read_claims(
                arguments["claims"],
                api_key=api_key,
                model=model,
                E_c=arguments.get("E_c", 1.0),
                E_s=arguments.get("E_s", 3.0),
            )
            return [types.TextContent(type="text", text=json.dumps(result, indent=2))]

        elif name == "budget_estimate":
            est = mpc_core.budget_estimate(
                arguments["N"],
                arguments["d_avg"],
                arguments["epsilon_min"],
                arguments.get("alpha",  1.0),
                arguments.get("E_star", 20.0),
            )
            return [types.TextContent(type="text", text=json.dumps({
                "N": est.N,
                "N_max":   round(est.N_max, 2) if est.N_max != float("inf") else "∞",
                "margin":  round(est.margin, 2) if est.margin != float("inf") else "∞",
                "interpretation": est.interpretation,
                "parameters": {
                    "d_avg": est.d_avg, "epsilon_min": est.epsilon_min,
                    "alpha": est.alpha, "E_star": est.E_star,
                },
            }, indent=2))]

        else:
            return [types.TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as exc:
        logger.exception("Tool error")
        return [types.TextContent(type="text", text=f"Error: {exc}")]


# ── Entry point ───────────────────────────────────────────────────────────────

async def _run_mcp():
    async with stdio_server() as streams:
        await app.run(streams[0], streams[1], app.create_initialization_options())


def main():
    logging.basicConfig(level=logging.WARNING)
    _load_env_file()

    ui_thread = threading.Thread(target=_start_http_server, daemon=True)
    ui_thread.start()

    import asyncio
    asyncio.run(_run_mcp())


if __name__ == "__main__":
    main()
