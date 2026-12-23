"""MCP server (stdio) that lets an AI agent drive the set review API (set_review_api.py).

The server forwards MCP tool calls to the HTTP API of a running viewer or headless API:

    python set_review_viewer.py --pkl <combined_df_respan.pkl> --api-port 8765
    # or: python set_review_api.py --pkl <combined_df_respan.pkl> --port 8765

Register in Claude Code (project .mcp.json or ``claude mcp add``), e.g.:

    claude mcp add set-review -- python <repo>/controlFLIMage/gui_roi_analysis/set_review_mcp_server.py --port 8765

Implements the MCP JSON-RPC methods needed for tools (initialize, tools/list, tools/call,
ping) with the standard library only; messages are newline-delimited JSON on stdin/stdout.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

SERVER_INFO = {"name": "set-review", "version": "0.1.0"}
DEFAULT_PROTOCOL = "2025-06-18"
INSTRUCTIONS = (
    "Controls the FLIM spine set review (Yasuda lab). One 'set' = one uncaged spine imaged over "
    "pre, uncaging (unc) and post frames. Workflow: review_state (numbers) and review_view (image) "
    "of the current set, review_view_frames (enlarged crops with pixel coordinates) to measure, "
    "decide, then review_move_roi / review_set_reject, then review_view again to "
    "check. Coordinates are pixels of the aligned TIFF: dy>0 moves the ROI down, dx>0 right. Keep the "
    "Spine ROI on the uncaged spine head (never on a neighbouring spine), do not let it overlap the "
    "DendriticShaft ROI or the dendrite, keep its size (moves only translate). Moves of 1-3 px are "
    "usually enough. If the auto Spine ROI is crescent-shaped or otherwise unusable, replace it by a "
    "circle (review_set_circle); the shaft ROI can be redrawn as a rectangle along the dendrite "
    "(review_set_rectangle, 5-degree steps); review_set_polygon for anything else. Keep the same "
    "shape and size on every frame of a set: a Spine circle has one radius for all frames, sized so the "
    "head at its largest fits inside (review_spine_radius). Every action is logged with actor 'ai'. When unsure (e.g. uncaging point "
    "between two spines), do not move; say so, or reject only if clearly unusable."
)

FRAMES_SCHEMA = {
    "description": "Frames to move: 'all', 'pre', 'post', 'unc', 'pre+post', a list of frame indices, "
                   "or {'start': i, 'end': j}.",
    "anyOf": [
        {"type": "string"},
        {"type": "array", "items": {"type": "integer"}},
        {"type": "object", "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}}},
    ],
}

TOOLS = [
    {"name": "review_list_sets", "description": "List all sets (index, group, set_label, rejected, current).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "review_state",
     "description": "Current set as numbers: frames with phase, file, ignored, Spine/Shaft ROI centroid and "
                    "area, Spine-Shaft overlap in px; uncaging position; reject state.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "review_view",
     "description": "Image of the current set exactly as the experimenter sees it in the viewer "
                    "(crops of every pre/post frame with Spine and Shaft ROIs, plus the quantification plot).",
     "inputSchema": {"type": "object", "properties": {"dpi": {"type": "integer", "default": 80}}}},
    {"name": "review_view_frames",
     "description": "Enlarged crops of selected frames (default: first/last pre and 6 post frames) with TIFF "
                    "pixel coordinates on the axes, red = Spine ROI (+ = centroid), cyan = Shaft ROI, "
                    "yellow x = uncaging point. Use it to read how many pixels to move (dy down, dx right).",
     "inputSchema": {"type": "object", "properties": {
         "frames": FRAMES_SCHEMA, "half": {"type": "integer", "default": 16,
                                            "description": "Half size of the crop in pixels."},
         "center_y": {"type": "number", "description": "Crop centre (row); default = current Spine ROI centre."},
         "center_x": {"type": "number", "description": "Crop centre (column); give together with center_y."}}}},
    {"name": "review_goto", "description": "Go to a set by index, or by group and set_label.",
     "inputSchema": {"type": "object", "properties": {"index": {"type": "integer"}, "group": {"type": "string"},
                                                       "set_label": {"type": "number"}}}},
    {"name": "review_move_roi",
     "description": "Translate the ROI of the selected frames by whole pixels (shape kept), save it where the "
                    "ROI edit window reads it, and re-quantify the set. dy>0 down, dx>0 right; max 20 px.",
     "inputSchema": {"type": "object", "required": ["dy", "dx"], "properties": {
         "dy": {"type": "integer"}, "dx": {"type": "integer"}, "frames": FRAMES_SCHEMA,
         "roi_type": {"type": "string", "enum": ["Spine", "DendriticShaft"], "default": "Spine"},
         "reason": {"type": "string", "description": "Short reason, written to the action log."}}}},
    {"name": "review_roi_geometry",
     "description": "Shape numbers of the current ROI per frame: centroid, area, equal-area radius, long-axis "
                    "angle (0 = horizontal, 90 = vertical, CCW on screen; 5-degree steps), length, width. "
                    "Use them to change a shape relative to what is there.",
     "inputSchema": {"type": "object", "properties": {
         "roi_type": {"type": "string", "enum": ["Spine", "DendriticShaft"], "default": "Spine"},
         "frames": FRAMES_SCHEMA}}},
    {"name": "review_set_circle",
     "description": "Replace the ROI by a filled circle (e.g. when the auto Spine ROI is crescent-shaped). "
                    "Centre = each frame's current ROI centroid unless cy/cx are given (only the selected "
                    "frames get cy/cx), so per-frame tracking is kept; centres snap to whole pixels. The radius "
                    "is ALWAYS the same on every frame of the set: frames not selected are redrawn with the "
                    "new radius at their own centre. Choose the radius so the spine head at its largest "
                    "(usually post) fits inside; review_spine_radius suggests it. Radius omitted = largest "
                    "current equal-area radius. To move, use review_move_roi. Radius 1..20 px.",
     "inputSchema": {"type": "object", "properties": {
         "radius": {"type": "number"}, "cy": {"type": "number"}, "cx": {"type": "number"},
         "frames": FRAMES_SCHEMA,
         "roi_type": {"type": "string", "enum": ["Spine", "DendriticShaft"], "default": "Spine"},
         "reason": {"type": "string"}}}},
    {"name": "review_spine_radius",
     "description": "Measure the spine head (half-maximum region around the current Spine ROI centre, shaft "
                    "ROI excluded) on each frame and suggest one circle radius for the set = head at its "
                    "largest + 1.5 px (3..6 px). Frames marked leaked (head region ran into the neck, dendrite "
                    "or a neighbour) are not used; 'capped' means check visually. Place the Spine ROI centres "
                    "first, then call this, then review_set_circle with the suggested radius.",
     "inputSchema": {"type": "object", "properties": {
         "frames": FRAMES_SCHEMA, "margin_px": {"type": "number", "default": 1.5},
         "max_px": {"type": "number", "default": 6.0}}}},
    {"name": "review_set_rectangle",
     "description": "Replace the ROI by a rotated filled rectangle (default roi_type DendriticShaft). "
                    "angle_deg = direction of the long side (0 horizontal, 90 vertical, CCW on screen), rounded "
                    "to 5 degrees. Omitted values come from each frame's current ROI, so one value (angle, "
                    "width, length or centre) can be changed alone. Length/width 1..80 px.",
     "inputSchema": {"type": "object", "properties": {
         "length": {"type": "number"}, "width": {"type": "number"}, "angle_deg": {"type": "number"},
         "cy": {"type": "number"}, "cx": {"type": "number"}, "frames": FRAMES_SCHEMA,
         "roi_type": {"type": "string", "enum": ["Spine", "DendriticShaft"], "default": "DendriticShaft"},
         "reason": {"type": "string"}}}},
    {"name": "review_set_polygon",
     "description": "Replace the ROI by a filled polygon. points = [[y, x], ...] (>= 3) in TIFF pixels, or "
                    "offsets from each frame's current ROI centroid when relative_to_centroid is true.",
     "inputSchema": {"type": "object", "required": ["points"], "properties": {
         "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
         "relative_to_centroid": {"type": "boolean", "default": False}, "frames": FRAMES_SCHEMA,
         "roi_type": {"type": "string", "enum": ["Spine", "DendriticShaft"], "default": "Spine"},
         "reason": {"type": "string"}}}},
    {"name": "review_undo", "description": "Undo the last ROI change (move or shape) of the current set and re-quantify.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "review_set_reject", "description": "Reject (true) or un-reject (false) the current set.",
     "inputSchema": {"type": "object", "required": ["rejected"], "properties": {
         "rejected": {"type": "boolean"}, "reason": {"type": "string"}}}},
    {"name": "review_toggle_ignore_frame",
     "description": "Ignore one pre/post frame in the quantification, or include it again (same as clicking a tile).",
     "inputSchema": {"type": "object", "required": ["frame"], "properties": {"frame": {"type": "integer"}}}},
]

ROUTES = {  # tool -> (http method, path)
    "review_list_sets": ("GET", "/api/sets"),
    "review_state": ("GET", "/api/state"),
    "review_view": ("GET", "/api/render"),
    "review_view_frames": ("POST", "/api/render_frames"),
    "review_goto": ("POST", "/api/goto"),
    "review_move_roi": ("POST", "/api/move_roi"),
    "review_roi_geometry": ("POST", "/api/roi_geometry"),
    "review_set_circle": ("POST", "/api/set_circle"),
    "review_spine_radius": ("POST", "/api/spine_radius"),
    "review_set_rectangle": ("POST", "/api/set_rectangle"),
    "review_set_polygon": ("POST", "/api/set_polygon"),
    "review_undo": ("POST", "/api/undo"),
    "review_set_reject": ("POST", "/api/set_reject"),
    "review_toggle_ignore_frame": ("POST", "/api/toggle_ignore_frame"),
}


def http_call(base_url: str, method: str, path: str, body: dict | None = None, timeout: float = 600.0):
    """Call the review API. Returns (content_type, bytes)."""
    data = json.dumps(body or {}).encode("utf-8") if method == "POST" else None
    req = urllib.request.Request(base_url + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.headers.get("Content-Type", ""), exc.read()


def call_tool(name: str, args: dict, base_url: str, http=http_call) -> dict:
    """MCP tools/call result for one tool."""
    if name not in ROUTES:
        return {"content": [{"type": "text", "text": f"unknown tool {name}"}], "isError": True}
    method, path = ROUTES[name]
    if name == "review_view":
        path += f"?dpi={int(args.get('dpi', 80))}"
    try:
        ctype, body = http(base_url, method, path, args if method == "POST" else None)
    except (urllib.error.URLError, ConnectionError, OSError) as exc:
        return {"content": [{"type": "text", "text": (
            f"cannot reach the set review API at {base_url} ({exc}). Start it with "
            "'python set_review_viewer.py --pkl <pkl> --api-port <port>' or set_review_api.py.")}],
            "isError": True}
    if ctype.startswith("image/"):
        return {"content": [{"type": "image", "data": base64.b64encode(body).decode("ascii"), "mimeType": ctype}]}
    text = body.decode("utf-8", errors="replace")
    is_error = False
    try:
        is_error = isinstance(json.loads(text), dict) and "error" in json.loads(text)
    except json.JSONDecodeError:
        pass
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def handle(msg: dict, base_url: str, http=http_call) -> dict | None:
    """One JSON-RPC message -> response (None for notifications)."""
    mid, method = msg.get("id"), msg.get("method")
    if mid is None:  # notification (e.g. notifications/initialized)
        return None
    if method == "initialize":
        proto = (msg.get("params") or {}).get("protocolVersion") or DEFAULT_PROTOCOL
        result = {"protocolVersion": proto, "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO,
                  "instructions": INSTRUCTIONS}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        p = msg.get("params") or {}
        result = call_tool(p.get("name", ""), p.get("arguments") or {}, base_url, http)
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=int(os.environ.get("SET_REVIEW_API_PORT", 8765)))
    a = ap.parse_args()
    base_url = f"http://127.0.0.1:{a.port}"
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle(msg, base_url)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
