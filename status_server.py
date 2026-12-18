#!/usr/bin/env python3
"""Tiny status server for the Salad Vidu test container.

Stdlib only. Listens on IPv6 :: (Salad Container Gateway requirement),
dual-stack where the OS allows. Endpoints:
  GET /health  -> {"ok": true}            (no auth, for probes)
  GET /status  -> state JSON              (X-Status-Token header if STATUS_TOKEN set)
State is read from $STATE_FILE (default /tmp/vidu-test-state.json), written
by entrypoint.sh as each test stage completes. Never echoes secrets.
"""
import json
import os
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE_FILE = os.environ.get("STATE_FILE", "/tmp/vidu-test-state.json")
TOKEN = os.environ.get("STATUS_TOKEN", "")
PORT = int(os.environ.get("PORT", "8080"))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True})
        if self.path == "/status":
            if TOKEN and self.headers.get("X-Status-Token") != TOKEN:
                return self._send(401, {"error": "bad token"})
            try:
                with open(STATE_FILE) as f:
                    return self._send(200, json.load(f))
            except Exception:
                return self._send(200, {"stage": "starting"})
        return self._send(404, {"error": "not found"})

    def log_message(self, *args):  # keep Salad logs clean
        pass


class Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6

    def server_bind(self):
        # Dual-stack: accept IPv4 too where supported.
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except OSError:
            pass
        super().server_bind()


if __name__ == "__main__":
    Server(("::", PORT), Handler).serve_forever()
