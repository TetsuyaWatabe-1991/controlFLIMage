"""Minimal MCP client: start set_review_mcp_server.py over stdio and call one tool.

Used by AI sub-agents that redraw ROIs through the set review API.

Usage:
    python mcp_call.py <tool> ['<json arguments>'] --port <port> [--png <path>] [--brief]

Text results are printed; image results are written to --png. ``--brief`` shortens JSON results for
long series: uncaging frames are left out and runs of frames with the same values share one line.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys

SERVER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "set_review_mcp_server.py")


def _runs(rows: list[tuple[int, str]]) -> list[str]:
    """[(frame, text), ...] -> one 'first-last: text' line per run of equal text."""
    out: list[list] = []
    for frame, text in rows:
        if out and out[-1][2] == text:
            out[-1][1] = frame
        else:
            out.append([frame, frame, text])
    return [f"{a}: {t}" if a == b else f"{a}-{b}: {t}" for a, b, t in out]


def _frame_text(f: dict) -> str:
    parts = []
    for key, value in f.items():
        if key in ("index", "frame", "file") or (key == "ignored" and not value):
            continue
        if isinstance(value, dict):
            value = "/".join(f"{k}={round(v, 1) if isinstance(v, float) else v}" for k, v in value.items())
        parts.append(f"{key} {value}")
    return ", ".join(parts)


def brief(obj):
    """Compact copy of an API result (see --brief in the module docstring)."""
    if not isinstance(obj, dict):
        return obj
    out = {}
    for key, value in obj.items():
        if key in ("changed_frames", "moved_frames") and isinstance(value, list):
            out[key] = f"{len(value)} frames"
        elif key in ("frames", "circles", "rectangles") and isinstance(value, list) and value \
                and isinstance(value[0], dict):
            rows = [(f.get("index", f.get("frame", k)), _frame_text(f)) for k, f in enumerate(value)
                    if not str(f.get("phase", "")).lower().startswith("unc")]
            out[key] = _runs(rows)
        else:
            out[key] = brief(value)
    return out


def main(argv: list[str]) -> int:
    args = list(argv)
    is_brief = "--brief" in args
    args = [a for a in args if a != "--brief"]
    png, port = None, "8765"
    if "--port" in args:
        k = args.index("--port")
        port = args[k + 1]
        args = args[:k] + args[k + 2:]
    if "--png" in args:
        k = args.index("--png")
        png = args[k + 1]
        args = args[:k] + args[k + 2:]
    if not args:
        print(__doc__)
        return 2
    tool = args[0]
    arguments = json.loads(args[1]) if len(args) > 1 else {}
    p = subprocess.Popen([sys.executable, SERVER, "--port", port], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True)

    def rpc(i: int, method: str, params: dict) -> dict:
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\n")
        p.stdin.flush()
        return json.loads(p.stdout.readline())

    rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "ai_roi_batch", "version": "0"}})
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    p.stdin.flush()
    res = rpc(2, "tools/call", {"name": tool, "arguments": arguments})["result"]
    for c in res["content"]:
        if c["type"] == "image":
            if png:
                os.makedirs(os.path.dirname(os.path.abspath(png)), exist_ok=True)
            with open(png or "out.png", "wb") as fh:
                fh.write(base64.b64decode(c["data"]))
            print(f"[image saved to {png}]")
        else:
            text = c["text"]
            if is_brief:
                try:
                    text = json.dumps(brief(json.loads(text)), indent=1)
                except ValueError:
                    pass  # not JSON (an error message): print as it is
            print(text)
    if res.get("isError"):
        print("[isError]")
    p.stdin.close()
    p.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
