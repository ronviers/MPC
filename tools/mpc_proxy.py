#!/usr/bin/env python3
"""
tools/mpc_proxy.py

Lightweight HTTP proxy that adds CORS headers so the browser widget can call
the Anthropic API without a server.  Only needed for standalone HTML use —
the MCP server (mpc-server) has no CORS problem and includes its own proxy.

Usage:
  ANTHROPIC_API_KEY=sk-ant-… python tools/mpc_proxy.py [port]

Default port: 7770 (the MPC server occupies 7771).
"""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 7770
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


class ProxyHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type,x-api-key,anthropic-version")
        self.send_header("Access-Control-Allow-Methods", "POST,OPTIONS")

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors()
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body   = self.rfile.read(length)

        key = (
            self.headers.get("x-api-key")
            or API_KEY
        )
        if not key:
            self._error(401, "No API key — set ANTHROPIC_API_KEY env var or pass x-api-key header")
            return

        req = Request(
            ANTHROPIC_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urlopen(req) as resp:
                data = resp.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self._cors()
                self.end_headers()
                self.wfile.write(data)
        except HTTPError as e:
            body = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)

    def _error(self, code, msg):
        data = json.dumps({"error": msg}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    print(f"MPC proxy → http://localhost:{PORT}  (forwards to Anthropic API)")
    HTTPServer(("127.0.0.1", PORT), ProxyHandler).serve_forever()
