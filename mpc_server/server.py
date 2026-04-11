"""
mpc_server/server.py

MCP server for Metastable Propositional Calculus.

Three tools:
  compile_text    — full MPC analysis of a passage
  read_claims     — per-claim phase assignment
  budget_estimate — Theorem 6.1 N_max bound

Also serves the reference HTML UI on http://localhost:7771 when started
with `mpc-server` (the entry point in pyproject.toml).

Usage:
  mpc-server                        # starts MCP + HTTP on 7771
  ANTHROPIC_API_KEY=sk-… mpc-server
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

logger = logging.getLogger(__name__)

# ── Static file path ─────────────────────────────────────────────────────────
_STATIC_DIR = Path(__file__).parent.parent / "static"
_UI_PORT = 7771


# ── HTTP server for the browser UI ──────────────────────────────────────────

class _UIHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # silence request logging

    def do_GET(self):
        path = self.path.lstrip("/") or "index.html"
        file_path = _STATIC_DIR / path
        if file_path.exists() and file_path.is_file():
            data = file_path.read_bytes()
            ct = "text/html" if path.endswith(".html") else "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors()
        self.end_headers()

    def do_POST(self):
        """Proxy endpoint for the browser widget (avoids CORS)."""
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body)
            action = payload.get("action")
            api_key = payload.get("api_key") or os.environ.get("ANTHROPIC_API_KEY", "")

            if action == "compile":
                result = mpc_core.compile(payload["text"], api_key)
                response_data = result.to_dict()
            elif action == "compile_sequence":
                result = mpc_core.compile_sequence(payload["texts"], api_key)
                response_data = result.to_dict()    
            elif action == "read_claims":
                response_data = mpc_core.read_claims(payload["claims"], api_key)
            elif action == "budget_estimate":
                est = mpc_core.budget_estimate(
                    payload["N"],
                    payload["d_avg"],
                    payload["epsilon_min"],
                    payload.get("alpha", 1.0),
                    payload.get("E_star", 20.0),
                )
                response_data = {
                    "N": est.N,
                    "N_max": est.N_max,
                    "margin": est.margin,
                    "interpretation": est.interpretation,
                }
            else:
                self.send_error(400, "Unknown action")
                return

            out = json.dumps(response_data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self._cors()
            self.end_headers()
            self.wfile.write(out)

        except Exception as exc:
            logger.exception("UI proxy error")
            err = json.dumps({"error": str(exc)}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self._cors()
            self.end_headers()
            self.wfile.write(err)

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")


def _start_http_server():
    httpd = HTTPServer(("127.0.0.1", _UI_PORT), _UIHandler)
    print(f"MPC reference UI → http://localhost:{_UI_PORT}", flush=True)
    httpd.serve_forever()


# ── MCP server ───────────────────────────────────────────────────────────────

app = Server("mpc-server")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="compile_text",
            description=(
                "Analyse a passage of text using Metastable Propositional Calculus. "
                "Extracts propositional units, assigns MPC phases (c/s/k/r), builds "
                "the compatibility/frustration matrix, computes the energy model, "
                "and returns the Theorem 6.1 budget bound.  All energies in k_B T units."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The passage to analyse."},
                    "E_star": {
                        "type": "number",
                        "description": "Energy budget in k_B T units (default 20).",
                        "default": 20.0,
                    },
                    "alpha": {
                        "type": "number",
                        "description": "Substrate efficiency ∈ (0,1] (default 1.0).",
                        "default": 1.0,
                    },
                },
                "required": ["text"],
            },
        ),
        types.Tool(
            name="read_claims",
            description=(
                "Assign an MPC phase to each claim in a list.  Returns per-claim "
                "phase assignments (c/s/k/r) with barrier heights and rationales. "
                "Uses the real compiler — not a keyword matcher."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "claims": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of propositional claims to classify.",
                    },
                    "E_c": {
                        "type": "number",
                        "description": "Committed threshold (default 1.0).",
                        "default": 1.0,
                    },
                    "E_s": {
                        "type": "number",
                        "description": "Suspended threshold (default 3.0).",
                        "default": 3.0,
                    },
                },
                "required": ["claims"],
            },
        ),
        types.Tool(
            name="budget_estimate",
            description=(
                "Compute the Theorem 6.1 bound N_max = O(√(2E*/αε_min d_avg)) — "
                "the maximum number of hypotheses simultaneously sustainable under "
                "a finite metastability budget.  No API call required."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "N": {
                        "type": "integer",
                        "description": "Current hypothesis count.",
                    },
                    "d_avg": {
                        "type": "number",
                        "description": "Average constraint degree (mean interactions per node).",
                    },
                    "epsilon_min": {
                        "type": "number",
                        "description": "Minimum non-zero pairwise frustration in k_B T units.",
                    },
                    "alpha": {
                        "type": "number",
                        "description": "Substrate efficiency ∈ (0,1] (default 1.0).",
                        "default": 1.0,
                    },
                    "E_star": {
                        "type": "number",
                        "description": "Energy budget in k_B T units (default 20.0).",
                        "default": 20.0,
                    },
                },
                "required": ["N", "d_avg", "epsilon_min"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    try:
        if name == "compile_text":
            result = mpc_core.compile(
                arguments["text"],
                api_key,
                E_star=arguments.get("E_star", 20.0),
                alpha=arguments.get("alpha", 1.0),
            )
            return [types.TextContent(
                type="text",
                text=json.dumps(result.to_dict(), indent=2),
            )]

        elif name == "read_claims":
            result = mpc_core.read_claims(
                arguments["claims"],
                api_key,
                E_c=arguments.get("E_c", 1.0),
                E_s=arguments.get("E_s", 3.0),
            )
            return [types.TextContent(
                type="text",
                text=json.dumps(result, indent=2),
            )]

        elif name == "budget_estimate":
            est = mpc_core.budget_estimate(
                arguments["N"],
                arguments["d_avg"],
                arguments["epsilon_min"],
                arguments.get("alpha", 1.0),
                arguments.get("E_star", 20.0),
            )
            return [types.TextContent(
                type="text",
                text=json.dumps({
                    "N": est.N,
                    "N_max": round(est.N_max, 2) if est.N_max != float("inf") else "∞",
                    "margin": round(est.margin, 2) if est.margin != float("inf") else "∞",
                    "interpretation": est.interpretation,
                    "parameters": {
                        "d_avg": est.d_avg,
                        "epsilon_min": est.epsilon_min,
                        "alpha": est.alpha,
                        "E_star": est.E_star,
                    },
                }, indent=2),
            )]

        else:
            return [types.TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as exc:
        logger.exception("Tool error")
        return [types.TextContent(type="text", text=f"Error: {exc}")]


async def _run_mcp():
    async with stdio_server() as streams:
        await app.run(streams[0], streams[1], app.create_initialization_options())


def main():
    """Entry point: start HTTP UI thread then run MCP server on stdio."""
    logging.basicConfig(level=logging.WARNING)

    ui_thread = threading.Thread(target=_start_http_server, daemon=True)
    ui_thread.start()

    import asyncio
    asyncio.run(_run_mcp())


if __name__ == "__main__":
    main()
