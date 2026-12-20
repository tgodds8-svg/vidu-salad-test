"""Brain traffic must go through BRAIN_SOCKS_PROXY (the tailnet) when it is set."""
import asyncio
import os
import struct
import sys

from aiohttp import web

from stream import conversation as C

FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILS.append(name)


async def main():
    hits = {"proxy": 0, "brain": 0}

    async def chat(request):
        hits["brain"] += 1
        resp = web.StreamResponse()
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"delta":{"content":"via tailnet"}}]}\n\ndata: [DONE]\n\n')
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 18943).start()

    async def pipe(r, w):
        try:
            while data := await r.read(65536):
                w.write(data)
                await w.drain()
        except Exception:
            pass
        finally:
            w.close()

    async def socks5(reader, writer):  # minimal SOCKS5: no auth, CONNECT only
        hdr = await reader.readexactly(2)
        await reader.readexactly(hdr[1])
        writer.write(b"\x05\x00")
        await writer.drain()
        req = await reader.readexactly(4)
        if req[3] == 1:
            host = ".".join(str(b) for b in await reader.readexactly(4))
        elif req[3] == 3:
            host = (await reader.readexactly((await reader.readexactly(1))[0])).decode()
        else:
            writer.close()
            return
        port = struct.unpack(">H", await reader.readexactly(2))[0]
        hits["proxy"] += 1
        ur, uw = await asyncio.open_connection(host, port)
        writer.write(b"\x05\x00\x00\x01\x00\x00\x00\x00\x00\x00")
        await writer.drain()
        await asyncio.gather(pipe(reader, uw), pipe(ur, writer))

    srv = await asyncio.start_server(socks5, "127.0.0.1", 18944)
    os.environ["BRAIN_SOCKS_PROXY"] = "socks5://127.0.0.1:18944"
    conv = C.Conversation(C.Brain("http://127.0.0.1:18943/v1", "k", "m", "sys", 50), None)
    out = "".join([d async for d in conv.brain.stream(conv._brain_http(), [{"role": "user", "content": "hi"}])])
    check("brain request is routed through the SOCKS5 (tailnet) proxy",
          out == "via tailnet" and hits["proxy"] == 1 and hits["brain"] == 1, (out, hits))
    await conv.close()

    del os.environ["BRAIN_SOCKS_PROXY"]
    conv2 = C.Conversation(C.Brain("http://127.0.0.1:18943/v1", "k", "m", "sys", 50), None)
    out2 = "".join([d async for d in conv2.brain.stream(conv2._brain_http(), [{"role": "user", "content": "hi"}])])
    check("without the proxy variable, traffic is direct", out2 == "via tailnet" and hits["proxy"] == 1, hits)
    await conv2.close()
    srv.close()
    await runner.cleanup()


asyncio.run(main())
print("ALL PASSED" if not FAILS else f"FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
