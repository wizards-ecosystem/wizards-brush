"""Call the app's MCP tools from a shell, exactly as an MCP client sees them.

A development and evaluation tool. It speaks streamable HTTP through the `mcp`
SDK's `Client` and adds nothing to the tools: what it prints is what a client
receives.

    python scripts/mcp_cli.py --url http://127.0.0.1:8765/api/mcp tools
    python scripts/mcp_cli.py --url URL call capabilities '{}'
    python scripts/mcp_cli.py --url URL call turn @body.json
    echo '{"job_id": 3}' | python scripts/mcp_cli.py --url URL call job
    python scripts/mcp_cli.py --url URL import-file photo.png '{"tags": ["ref"]}'

`tools` prints the server instructions, then each tool's name, description and
input schema. `call` prints the structured content as JSON (or the text blocks
when there is none), resource links, `is_error`, and saves image content under
`--save-dir`. `import-file` base64-encodes a local image into `import_asset`'s
`data_url`; any other arguments are passed through unchanged.

`--log FILE` appends one JSON line per call: timestamp, tool, arguments with
data URLs elided, is_error, the problem object if any, the characters returned
to the client and the duration.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_URL = "http://127.0.0.1:8000/api/mcp"


def elide(value: Any) -> Any:
    """`value` with every data URL replaced by its media type and length."""
    if isinstance(value, str) and value.startswith("data:"):
        head = value.split(",", 1)[0]
        return f"{head},<{len(value)} chars elided>"
    if isinstance(value, dict):
        return {k: elide(v) for k, v in value.items()}
    if isinstance(value, list):
        return [elide(v) for v in value]
    return value


def parse_arguments(raw: str | None, stdin: Any = None) -> dict[str, Any]:
    """Tool arguments from JSON text, `@file.json`, or stdin when absent or `-`."""
    if raw is None or raw == "-":
        stream = stdin if stdin is not None else sys.stdin
        raw = "" if stream.isatty() else stream.read()
    elif raw.startswith("@"):
        raw = Path(raw[1:]).read_text()
    raw = raw.strip()
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be a JSON object")
    return value


def data_url(path: Path) -> str:
    kind = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def answer_chars(result: Any) -> int:
    """Characters the client receives, image bytes excluded.

    Text blocks and resource links count as sent. Structured content counts
    too, unless a text block already carries the same JSON.
    """
    total = 0
    texts: list[str] = []
    for block in result.content or []:
        kind = getattr(block, "type", "")
        if kind == "text":
            texts.append(block.text)
            total += len(block.text)
        elif kind in ("resource_link", "resource"):
            total += len(block.model_dump_json(exclude_none=True))
    structured = result.structured_content
    if structured is not None:
        encoded = json.dumps(structured)
        duplicated = any(_same_json(text, structured) for text in texts)
        if not duplicated:
            total += len(encoded)
    return total


def _same_json(text: str, value: Any) -> bool:
    try:
        return bool(json.loads(text) == value)
    except (ValueError, TypeError):
        return False


def _client(url: str, token: str | None) -> Any:
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client

    headers = {"X-API-Token": token} if token else None
    http = create_mcp_http_client(headers=headers)
    return Client(streamable_http_client(url, http_client=http)), http


async def list_tools(url: str, token: str | None, out: Any = None) -> None:
    out = out or sys.stdout
    client, http = _client(url, token)
    async with http, client:
        print("# instructions", file=out)
        print(client.instructions or "", file=out)
        cursor = None
        while True:
            page = await client.list_tools(cursor=cursor)
            for tool in page.tools:
                print(f"\n# tool {tool.name}", file=out)
                print(tool.description or "", file=out)
                print(json.dumps(tool.input_schema, indent=2), file=out)
            cursor = page.next_cursor
            if not cursor:
                break


async def call_tool(url: str, token: str | None, tool: str, arguments: dict[str, Any],
                    save_dir: Path, log: Path | None, out: Any = None) -> bool:
    out = out or sys.stdout
    client, http = _client(url, token)
    started = time.monotonic()
    async with http, client:
        result = await client.call_tool(tool, arguments)
    duration = time.monotonic() - started
    saved: list[str] = []
    texts: list[str] = []
    links: list[str] = []
    for index, block in enumerate(result.content or []):
        kind = getattr(block, "type", "")
        if kind == "image":
            save_dir.mkdir(parents=True, exist_ok=True)
            suffix = mimetypes.guess_extension(block.mime_type or "") or ".bin"
            path = save_dir / f"{tool}-{datetime.now(UTC):%Y%m%dT%H%M%S%f}-{index}{suffix}"
            path.write_bytes(base64.b64decode(block.data))
            saved.append(str(path))
        elif kind == "text":
            texts.append(block.text)
        elif kind == "resource_link":
            links.append(f"{block.uri} {block.name or ''}".strip())
    if result.structured_content is not None:
        print(json.dumps(result.structured_content, indent=2), file=out)
        extra = [t for t in texts if not _same_json(t, result.structured_content)]
    else:
        extra = texts
    for text in extra:
        print(text, file=out)
    for link in links:
        print(f"resource_link {link}", file=out)
    for written in saved:
        print(f"saved_image {written}", file=out)
    print(f"is_error {str(bool(result.is_error)).lower()}", file=out)
    if log is not None:
        problem = result.structured_content if result.is_error else None
        if result.is_error and problem is None and texts:
            problem = {"detail": texts[0]}
        entry = {"ts": datetime.now(UTC).isoformat(), "tool": tool,
                 "arguments": elide(arguments), "is_error": bool(result.is_error),
                 "problem": problem, "answer_chars": answer_chars(result),
                 "images": len(saved), "duration_s": round(duration, 3)}
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
    return not result.is_error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--url", default=os.environ.get("BRUSH_MCP_URL", DEFAULT_URL))
    parser.add_argument("--token", default=os.environ.get("BRUSH_API_TOKEN") or None,
                        help="sent as X-API-Token; defaults to $BRUSH_API_TOKEN")
    parser.add_argument("--save-dir", type=Path, default=Path("."),
                        help="where image content is written")
    parser.add_argument("--log", type=Path, default=None, help="append one JSON line per call")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tools", help="print instructions and every tool")
    call = sub.add_parser("call", help="call one tool")
    call.add_argument("tool")
    call.add_argument("arguments", nargs="?", default=None,
                      help="JSON object, @file.json, or - / omitted for stdin")
    imp = sub.add_parser("import-file", help="import a local image with import_asset")
    imp.add_argument("path", type=Path)
    imp.add_argument("arguments", nargs="?", default="{}",
                     help="other import_asset arguments as a JSON object")
    args = parser.parse_args(argv)
    if args.command == "tools":
        asyncio.run(list_tools(args.url, args.token))
        return 0
    if args.command == "call":
        tool, arguments = args.tool, parse_arguments(args.arguments)
    else:
        tool = "import_asset"
        arguments = {**parse_arguments(args.arguments), "data_url": data_url(args.path)}
    ok = asyncio.run(call_tool(args.url, args.token, tool, arguments, args.save_dir, args.log))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
