"""The graph-tools server answers a tool call over real stdio pipes, as an MCP client
launches it (regression: on Windows the first call used to stall loading NumPy while
the stdin reader thread was blocked on the pipe)."""

import json
import os
import queue
import subprocess
import sys
import threading
import time

from conftest import REPO

TIMEOUT_S = 30


def _rpc(proc, out_q, msg_id, method, params=None):
    msg = {"jsonrpc": "2.0", "method": method}
    if msg_id is not None:
        msg["id"] = msg_id
    if params is not None:
        msg["params"] = params
    proc.stdin.write((json.dumps(msg) + "\n").encode())
    proc.stdin.flush()
    if msg_id is None:
        return None
    deadline = time.time() + TIMEOUT_S
    while time.time() < deadline:
        try:
            reply = json.loads(out_q.get(timeout=1))
        except queue.Empty:
            continue
        if reply.get("id") == msg_id:
            return reply
    raise TimeoutError(f"no reply to {method} within {TIMEOUT_S}s")


def test_tool_call_over_stdio_pipes():
    env = dict(os.environ, PYTHONPATH=REPO, PYTHONWARNINGS="ignore")
    proc = subprocess.Popen([sys.executable, "-m", "app.mcp_server.graph_tools"], cwd=REPO,
                            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    out_q: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: [out_q.put(line) for line in iter(proc.stdout.readline, b"")],
                     daemon=True).start()
    threading.Thread(target=lambda: [None for _ in iter(proc.stderr.readline, b"")],
                     daemon=True).start()
    try:
        _rpc(proc, out_q, 1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                            "clientInfo": {"name": "test", "version": "0"}})
        _rpc(proc, out_q, None, "notifications/initialized")
        time.sleep(1)                       # let the server's stdin reader go idle first
        reply = _rpc(proc, out_q, 2, "tools/call", {
            "name": "find_ring_cycles",
            "arguments": {"ring_id": "R-bench-1m-20261211T153635-78"}})
        payload = json.loads(reply["result"]["content"][0]["text"])
        assert payload["cycles_found"] == 1
    finally:
        proc.kill()
        proc.wait(timeout=10)
