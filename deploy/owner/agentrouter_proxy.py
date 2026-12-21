"""Loopback HTTPS tunnel for the owner's AgentRouter client on a private network."""

import argparse
import asyncio
import base64
import hmac
from pathlib import Path

DESTINATION = "agentrouter.org"
AUTHORITY = f"{DESTINATION}:443".encode("ascii")
PORT = 8765
HEADER_LIMIT = 4096
CONNECTION_LIMIT = 16
TUNNEL_SECONDS = 630


async def copy_stream(source, destination):
    while chunk := await source.read(65536):
        destination.write(chunk)
        await destination.drain()
    if destination.can_write_eof():
        destination.write_eof()


async def respond(writer, status, headers=b""):
    writer.write(b"HTTP/1.1 " + status + b"\r\n" + headers + b"\r\n")
    await writer.drain()


async def tunnel(reader, writer, credential):
    upstream = None
    try:
        async with asyncio.timeout(5):
            header = await reader.readuntil(b"\r\n\r\n")
        request, *headers = header[:-4].split(b"\r\n")
        auth_headers = [
            value.strip() for line in headers
            for name, divider, value in [line.partition(b":")]
            if divider and name.lower() == b"proxy-authorization"
        ]
        if len(auth_headers) != 1 or not hmac.compare_digest(auth_headers[0], credential):
            await respond(writer, b"407 Proxy Authentication Required",
                          b'Proxy-Authenticate: Basic realm="Clipr"\r\nContent-Length: 0\r\n')
            return
        if request.split() not in ([b"CONNECT", AUTHORITY, b"HTTP/1.0"], [b"CONNECT", AUTHORITY, b"HTTP/1.1"]):
            await respond(writer, b"403 Forbidden", b"Content-Length: 0\r\n")
            return
        try:
            async with asyncio.timeout(15):
                upstream_reader, upstream = await asyncio.open_connection(DESTINATION, 443)
        except (OSError, TimeoutError):
            await respond(writer, b"502 Bad Gateway", b"Content-Length: 0\r\n")
            return
        await respond(writer, b"200 Connection Established")
        async with asyncio.timeout(TUNNEL_SECONDS), asyncio.TaskGroup() as group:
            group.create_task(copy_stream(reader, upstream))
            group.create_task(copy_stream(upstream_reader, writer))
    except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ExceptionGroup):
        pass
    finally:
        if upstream is not None:
            upstream.close()
        writer.close()


async def serve(credential, port):
    active = 0

    async def handle(reader, writer):
        nonlocal active
        if active >= CONNECTION_LIMIT:
            writer.close()
            return
        active += 1
        try:
            await tunnel(reader, writer, credential)
        finally:
            active -= 1

    server = await asyncio.start_server(handle, "127.0.0.1", port, limit=HEADER_LIMIT)
    async with server:
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("password_file", type=Path)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    password = args.password_file.read_bytes().strip()
    if len(password) < 32 or any(c not in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" for c in password):
        parser.error("Expected a URL-safe proxy password of at least 32 characters")
    credential = b"Basic " + base64.b64encode(b"clipr:" + password)
    asyncio.run(serve(credential, args.port))


if __name__ == "__main__":
    main()
