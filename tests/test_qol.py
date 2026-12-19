"""Quality-of-life server behavior: history restore after a node swap, idle shutdown check.

Run:  python3 -m tests.test_qol
"""
import asyncio
import json
import os
import sys
import time

os.environ.update(STREAM_TOKEN="tok", ENGINE="mock", MOCK_STEP_MS="30", HOST="127.0.0.1", IDLE_SHUTDOWN_MIN="30")
import aiohttp
from aiohttp import web

from stream import stream_server as S
from stream.engine_mock import MockEngine

PORT = 18795
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fails.append(name)


async def next_json(ws, kind, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        m = await ws.receive(timeout=timeout)
        if m.type == aiohttp.WSMsgType.TEXT:
            d = json.loads(m.data)
            if d["type"] == kind:
                return d
    return None


async def main():
    app = S.make_app(MockEngine(height=64, width=48))
    runner = web.AppRunner(app); await runner.setup(); await web.TCPSite(runner, "127.0.0.1", PORT).start()
    url = f"http://127.0.0.1:{PORT}/ws?token=tok"

    check("clean_history drops bad roles/empties, caps length",
          S.clean_history([{"role": "system", "content": "x"}, {"role": "user", "content": " "}, {"role": "user", "content": "hi"},
                           {"role": "assistant", "content": "yo"}, "junk", {"role": "user", "content": 5}]) ==
          [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}] and
          len(S.clean_history([{"role": "user", "content": "a"}] * 100)) == 40)

    async with aiohttp.ClientSession() as http:
        ws = await http.ws_connect(url)
        h = await next_json(ws, "hello")
        check("fresh server reports empty history", h["history_len"] == 0)
        await ws.send_str(json.dumps({"type": "history", "messages": [{"role": "user", "content": "remember me"}, {"role": "assistant", "content": "always"}]}))
        r = await next_json(ws, "history")
        check("history restored into empty server", r and r["restored"] == 2 and len(app["conversation"].history) == 2, r)
        await ws.send_str(json.dumps({"type": "history", "messages": [{"role": "user", "content": "overwrite attempt"}]}))
        await asyncio.sleep(0.4)
        check("history never overwrites an existing conversation", app["conversation"].history[0]["content"] == "remember me")
        await ws.close()
        ws = await http.ws_connect(url)
        h = await next_json(ws, "hello")
        check("reconnect to same server reports history_len", h["history_len"] == 2, h)
        await ws.close()

    # idle shutdown logic
    app["engine_state"]["state"] = "ready"
    now = time.monotonic()
    app["session"] = None
    app["last_active"] = now - 29 * 60
    check("not idle-expired at 29 min", not S.idle_expired(app, now))
    app["last_active"] = now - 31 * 60
    check("idle-expired at 31 min with nobody connected", S.idle_expired(app, now))
    app["session"] = object()
    check("never expires while a session is active", not S.idle_expired(app, now))
    app["session"] = None
    app["engine_state"]["state"] = "loading"
    check("never expires while the model is loading", not S.idle_expired(app, now))
    S.IDLE_SHUTDOWN_MIN = 0
    app["engine_state"]["state"] = "ready"
    check("IDLE_SHUTDOWN_MIN=0 disables it", not S.idle_expired(app, now))
    await runner.cleanup()


asyncio.run(main())
print("\nFAILED: " + ", ".join(fails) if fails else "\nALL PASSED")
sys.exit(1 if fails else 0)
