# AI ROI batch runs: how to run and resume

Batch runs in which AI sub-agents redraw Spine/Shaft ROIs of copied sets through the set review API
(`../set_review_api.py`, `../set_review_mcp_server.py`). The original session is only read.

## Files

| File | Purpose |
|---|---|
| `ai_roi_batch.py` | prepare / status / reset / serve / stop / prompt / collect (see its docstring) |
| `mcp_call.py` | MCP client the sub-agents call: `python mcp_call.py <tool> '<json>' --port N [--png path]` |
| `prompt_template.txt` | Sub-agent instructions (one-radius circle rule, shaft rectangle, exclusion) |
| `make_report.py` | HTML report (exclusion agreement, post/pre vs the experimenter, images) |
| `test_ai_roi_batch.py` | Headless tests: `python test_ai_roi_batch.py` |

Output folder (data side), e.g. `G:\ImagingData\Tetsuya\_analysis\roi_failure_taxonomy\sonnet_rest\`:
`selection.csv` (set -> batch), `batch_XX\` (sandbox + `batch_sets.csv` with the hidden human reject),
`manual_reference\` (human Spine masks), `agent_reports\batch_XX.md` (written by each agent at the end =
batch done), `agent_png\batch_XX\`, `api_logs\`, `api_ports.json`.

## Run / resume

```powershell
cd C:\Users\yasudalab\Documents\Tetsuya_GIT\controlFLIMage\gui_roi_analysis\ai_roi_batch
$OUT = "G:\ImagingData\Tetsuya\_analysis\roi_failure_taxonomy\sonnet_rest"

python ai_roi_batch.py status --out $OUT          # done / finished_no_report / partial / pending
python ai_roi_batch.py reset --out $OUT --batch batch_07 batch_09   # every "partial" batch
python ai_roi_batch.py serve --out $OUT           # starts servers for all pending/partial batches
python ai_roi_batch.py prompt --out $OUT --batch batch_07   # prompt text for one sub-agent
```

Then start one sub-agent per pending batch (Claude Code: Agent tool, model sonnet) with the printed
prompt. When all are done:

```powershell
python ai_roi_batch.py stop --out $OUT
python ai_roi_batch.py collect --out $OUT         # writes human_rejects.csv for the report
python make_report.py $OUT "AI interpretation text"   # writes $OUT\report.html and $OUT\summary.csv
```

States:

* **done**: the agent wrote `agent_reports\batch_XX.md`.
* **finished_no_report**: every set has a circle and rectangle, or was rejected, but no report was
  written (e.g. the session ended). The ROIs are usable; write a short report by hand, or reset and rerun
  the batch.
* **partial**: the agent stopped midway. Run `reset`, which rebuilds the batch from the session, then
  rerun it.
* **pending**: not started yet.

Rules kept by every run: never write into the original session folder; human edits and rejects are
hidden from the AI; Spine circles have one radius (same pixel area) on every frame of a set.

Startup safety: `serve` refuses a port that is already in use (a leftover server would serve a
different sandbox), then waits until every server it started really accepts connections before
reporting success. A server that dies while importing (out of memory, missing DLL) is left out of
`api_ports.json` and `serve` exits with the tail of its `api_logs\<batch>.log` — never start
sub-agents for a batch that `serve` did not report as `listening`. The wait is 90 s by default;
`AI_ROI_SERVE_TIMEOUT_SEC` overrides it (used by the tests).

Memory: each server loads its own sandbox, so do not leave finished runs serving. Run `stop` for a
run as soon as its batches are done; dozens of live servers exhaust memory and the next `serve`
fails at import time.

Path safety: `prepare` redirects every path into `<session>\tif\` to the batch sandbox, whatever the
separator style or drive alias in the session pickle (`G:\...`, `G:/...\tif\...`, `\\RY-LAB-WS04\...`),
and refuses to build a batch that still points into the session. `serve` refuses a sandbox that points
into the session (batches built before this fix, e.g. `sonnet_20261031`, `sonnet_20261102`: run `reset` first).

## After the batches: the per-set review sheet (always)

Every Sonnet ROI run is followed by a per-set review sheet, built by
`render_set_timeseries.py` from the quantification's `set_selection.csv`:

    python render_set_timeseries.py --selection <analysis>\set_selection.csv ^
        --condition-map "cnt_=control gRNA,grin1_=Grin1 gRNA,camkii_=CaMKII gRNA"

It writes one PNG per set (every pre frame, the first and last uncaging frame, the post frames,
with the final ROIs and the uncaging cross on each frame, plus that set's trace) and an
`index.html` that is also the review tool: Include / Exclude / Redraw ROI per set, the same on the
keyboard, a counter, a filter, and **Download decisions CSV**. Build it for the analysis that holds
every set; the others are subsets. A quantification driver should call
`render_set_timeseries.run(...)` at the end of its main variant so the sheet cannot be forgotten
and always matches the figures (see
`ForUse\temporal_use_1\20261210_1128_1130_Grin1_AIroi_quant.py`, `SHEET_FOR`).

The panel draws at most `--max-frames` tiles (18 by default, 6 per row) and keeps the post
frames through `--priority-min` (35 min) in full before thinning. In a ~70 min run the early
frames alone fill all 18 tiles, so **nothing after 35 min is shown** and a late ROI that has
slid off the spine cannot be seen. Use `--max-frames 36` (the drivers' `SHEET_MAX_FRAMES`) for
a run longer than the priority window, or `--priority-min inf` to thin the whole post series
evenly. `set_review_viewer.py` takes the same two options as `--max-review-frames` /
`--review-priority-min`.

Folding the decisions back in:

1. `--apply-decisions <csv> --selection <csv>` writes `<selection>_reviewed.csv`
   (`human_included` / `human_excluded` / `needs_human_roi`), or a driver calls
   `apply_decisions` on its own table (`DECISIONS_CSV` in the driver above).
2. Redraw the sets marked `redraw`: `serve --batches <batch>` for the batch that holds each one,
   then one sub-agent per set, scoped to that set's index. **Scope the agent to one index** and
   have it write a `<batch>_redraw.md` report: the batch's own report is keyed by group name and
   rewriting it would lose the other sets' confidence.
3. Re-apply with `redraw_done=True` (`--redraw-done`), which returns those sets as `roi_redrawn`.

A human `include` must not overturn a gate that rests on the FLIM header rather than on the
images: `uncaging_not_delivered` means `Power=0`/`nPulses=0`, i.e. no stimulus was ever given.
The driver keeps those out and prints them (`PROTECTED_REASONS`).

## Showing how an agent built an ROI (`render_roi_history.py`)

Every API edit is logged to `<run>\<batch>\set_review_api_log.csv` with its full geometry and the
agent's own `reason` string, but the mask files keep only two states: `*_roi_mask.bak_api_*.tif`
(the RESPAN prefill, written once before the first API call) and `*_roi_mask.tif` (the final ROI).
The states in between are **not** on disk.

They do not need to be. `render_roi_history.py` replays the log through the same geometry helpers
`set_review_api` uses, so every intermediate mask is rebuilt exactly, and `verify_replay` checks
the last step against the final mask on disk (IoU must be 1.0000; the report says so when it is
not, instead of presenting an incomplete history).

    python render_roi_history.py --run sonnet100 --batch batch_01 \
        --group water_4_pos1__highmag_6_ --set-label 0 --out <data-side dir>
    python render_roi_history.py --picks picks.csv --out <data-side dir>   # run,batch,group,set_label[,note]
    python render_roi_history.py --self-test                                # 18 tests

It writes one PNG per set plus an HTML report. In the PNG, **columns are the set's time axis**
(first pre, last pre, first post, a post frame halfway through, the last post frame inside the
25-35 min window) and **rows are the edits in the order they were made**, starting from the RESPAN
prefill and ending with the human ROI. Each row carries what that edit actually changed - measured
from the masks, in pixels (radius, area, centre shift for the Spine circle; length, width, angle
for the shaft rectangle), not read off the call - and the `reason` the agent gave. The human ROI is
repeated dotted on every row.

It also writes a second PNG per set, `trace_*.png`: the spine signal over time for **every** state
of the ROI - the prefill in blue, the intermediate states in grey, the final AI ROI in dark yellow,
the human ROI dashed red - in two panels, Spine ROI mean over its pre mean (what the delta is taken
from) and Spine/DendriticShaft over its pre mean (the usual volume proxy, which moves between steps
too because the shaft ROI is edited as well). The 25-35 min window is shaded.

The HTML adds, per set, the delta F/F0 of the RESPAN / AI / human ROI, the mean IoU against the
human ROI, the step table (with the delta the set would have had if the agent had stopped after
each step), and the agent's own lines from `agent_reports\<batch>.md`.
`make_roi_history_note_20261117.py` is a worked example that also picks the sets by a stated rule
rather than by hand.
