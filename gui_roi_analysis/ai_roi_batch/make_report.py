"""HTML report of an AI ROI batch run: exclusion agreement and ROI comparison with the experimenter.

Usage:
    python make_report.py <out_root> ["AI interpretation text"]

Reads <out_root>/selection.csv (session path), human_rejects.csv (written by ai_roi_batch.py collect),
the batch_*/ sandboxes and manual_reference/. Writes <out_root>/report.html and summary.csv.
The AI value is the mean Spine intensity in the ROI from the aligned TIFF (mean post / mean pre), which
equals the FLIM quantification for the experimenter's ROIs.
"""
import base64
import glob
import html
import io
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from set_review_api import roi_geometry_2d  # noqa: E402

R = Path(sys.argv[1])
sel = pd.read_csv(R / "selection.csv")
if "kind" not in sel.columns:
    sel["kind"] = "-"
HUMAN_CSV = Path(sel["session"].iloc[0]) / "combined_df_respan_intensity_lifetime_all_frames.csv"
OUT = R / "report.html"
hrej = pd.read_csv(R / "human_rejects.csv")
qh = pd.read_csv(HUMAN_CSV)


def b64(fig, dpi=62):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def post_pre(q, g, sl):
    s = q[(q.group == g) & (q.set_label == sl)]
    if not len(s):
        return np.nan
    v = s["Spine_Ch2_intensity"] / s["nAveFrame"]
    return float(v[s.phase == "post"].mean() / v[s.phase == "pre"].mean())


rows, secs = [], []
for h in hrej.itertuples():
    g, sl, D = h.group, float(h.set_label), R / h.batch
    stem = f"{g}_{sl:.1f}_after_align_full"
    tif = D / "tif"
    kind = sel[(sel.group == g) & (sel.set_label == sl)].kind.iloc[0]
    s_rej = os.path.exists(tif / f"{stem}_rejected.flag")
    log = pd.read_csv(D / "set_review_api_log.csv") if (D / "set_review_api_log.csv").exists() else pd.DataFrame()
    lg = log[(log.group == g) & (log.set_label.astype(float) == sl)] if len(log) else log
    rej_reason = ""
    if len(lg):
        rr = lg[lg.action == "set_reject"]
        if len(rr):
            p = json.loads(rr.params.iloc[-1])
            s_rej = bool(p.get("rejected"))
            rej_reason = p.get("reason", "")
    qs = pd.read_csv(D / "combined_df_respan_intensity_lifetime_all_frames.csv") if (D / "combined_df_respan_intensity_lifetime_all_frames.csv").exists() else pd.DataFrame()
    sp_ai = tifffile.imread(str(tif / f"{stem}_Spine_roi_mask.tif")) > 0
    sh_ai = tifffile.imread(str(tif / f"{stem}_DendriticShaft_roi_mask.tif")) > 0
    bak = glob.glob(str(tif / f"{stem}_Spine_roi_mask.bak_api_*.tif"))
    sp_auto = tifffile.imread(bak[0]) > 0 if bak else sp_ai
    sh_bak = glob.glob(str(tif / f"{stem}_DendriticShaft_roi_mask.bak_api_*.tif"))
    sh_auto = tifffile.imread(sh_bak[0]) > 0 if sh_bak else sh_ai
    sp_h = tifffile.imread(str(R / "manual_reference" / f"{stem}_Spine_roi_mask_manual_reference.tif")) > 0
    phases = [str(p).lower() for p in pd.read_csv(tif / f"{stem}_frame_info.csv").phase]
    pre = [i for i, p in enumerate(phases) if p == "pre"]
    post = [i for i, p in enumerate(phases) if p == "post"]

    def dist(a, b):
        d = []
        for t in pre + post:
            ga, gb = roi_geometry_2d(a[t]), roi_geometry_2d(b[t])
            if ga["centroid_y"] is None or gb["centroid_y"] is None:
                continue  # empty ROI on this frame
            d.append(np.hypot(ga["centroid_y"] - gb["centroid_y"], ga["centroid_x"] - gb["centroid_x"]))
        return float(np.mean(d)) if d else float("nan")

    r = dict(set=f"{g.rstrip('_')} s{sl:g}", group=g.split("_")[0], kind=kind, human_reject=bool(h.human_reject),
             sonnet_reject=s_rej, human=post_pre(qh, g, sl),
             sonnet=post_pre(qs, g, sl) if (len(qs) and not s_rej) else np.nan,
             dist_auto_px=round(dist(sp_auto, sp_h), 1), dist_sonnet_px=round(dist(sp_ai, sp_h), 1) if not s_rej else np.nan,
             reject_reason=rej_reason, prefill_exact=getattr(h, "prefill_exact", True))
    rows.append(r)
    img = tifffile.imread(str(tif / f"{stem}.tif")).astype(float)
    if not s_rej:  # mean intensity in the ROI from the aligned TIFF (same as the FLIM quantification for the human ROIs;
        # avoids the sandbox drift fallback, which lacks the before_align TIFF)
        vv = {t: img[t][sp_ai[t]].mean() for t in pre + post if sp_ai[t].any()}
        r["sonnet_csv"] = r["sonnet"]
        r["sonnet"] = float(np.mean([vv[t] for t in post if t in vv]) / np.mean([vv[t] for t in pre if t in vv]))
        r["sonnet_area_px"] = sorted({int(sp_ai[t].sum()) for t in pre + post})
    frames = [pre[-1]] + [post[i] for i in np.linspace(0, len(post) - 1, num=min(2, len(post))).round().astype(int)]
    gh = roi_geometry_2d(sp_h[pre[0]])
    if gh["centroid_y"] is None:
        gh = roi_geometry_2d(sp_auto[pre[0]])
    if gh["centroid_y"] is None:  # empty tracker ROI (e.g. auto-rejected set): use any ROI, else the image centre
        any_roi = next((m[t] for m in (sp_ai, sp_auto, sp_h) for t in pre + post if m[t].any()), None)
        gh = roi_geometry_2d(any_roi) if any_roi is not None else {}
        if gh.get("centroid_y") is None:
            gh = {"centroid_y": img.shape[1] / 2, "centroid_x": img.shape[2] / 2}
    hh = 15
    y0 = int(np.clip(round(gh["centroid_y"]) - hh, 0, img.shape[1] - 2 * hh))
    x0 = int(np.clip(round(gh["centroid_x"]) - hh, 0, img.shape[2] - 2 * hh))
    ys, xs = slice(y0, y0 + 2 * hh), slice(x0, x0 + 2 * hh)
    layers = [("Auto", sp_auto, sh_auto, "#ff8c00"), ("Sonnet" + (" (EXCLUDED)" if s_rej else ""), sp_ai, sh_ai, "#e00000"),
              ("Human" + (" (EXCLUDED)" if h.human_reject else ""), sp_h, sh_auto, "#00b000")]
    fig, axes = plt.subplots(3, len(frames), figsize=(1.7 * len(frames), 5.3))
    for ri, (lab, sp, sh, col) in enumerate(layers):
        for ci, t in enumerate(frames):
            ax = axes[ri, ci]
            cc = img[t][ys, xs]
            ax.imshow(cc, cmap="gray", vmin=np.percentile(cc, 1), vmax=np.percentile(cc, 99.7), interpolation="nearest")
            for m_, c_ in ((sh, "cyan"), (sp, col)):
                if m_[t][ys, xs].any():
                    ax.contour(m_[t][ys, xs].astype(float), levels=[.5], colors=c_, linewidths=1.2)
            ax.set_xticks([])
            ax.set_yticks([])
            if ri == 0:
                ax.set_title(f"#{t} {phases[t]}", fontsize=7)
            if ci == 0:
                ax.set_ylabel(lab, fontsize=7, color=col)
    fig.tight_layout()
    cap = (f"human {r['human']:.2f} / Sonnet {r['sonnet']:.2f}" if np.isfinite(r["sonnet"]) else "Sonnet excluded")
    reason = f"<p class='rs'>Sonnet exclusion reason: {html.escape(rej_reason)}</p>" if s_rej and rej_reason else ""
    secs.append(f'<div class="case"><h3>{html.escape(r["set"])} <span class="k">[{kind}]</span></h3>'
                f'<img src="data:image/png;base64,{b64(fig)}"><p class="cap">{cap}; centre distance to human: auto {r["dist_auto_px"]} px'
                f'{", Sonnet " + str(r["dist_sonnet_px"]) + " px" if np.isfinite(r["dist_sonnet_px"]) else ""}</p>{reason}</div>')

df = pd.DataFrame(rows)
df.to_csv(R / "summary.csv", index=False)
conf = pd.crosstab(df.human_reject.map({True: "Human: excluded", False: "Human: kept"}),
                   df.sonnet_reject.map({True: "Sonnet: excluded", False: "Sonnet: drew ROIs"}))
both = df[~df.human_reject & ~df.sonnet_reject & df.sonnet.notna() & df.human.notna()]
mad = float((both.sonnet - both.human).abs().mean())
med = float((both.sonnet - both.human).abs().median())
r_ = float(np.corrcoef(both.sonnet, both.human)[0, 1]) if len(both) > 2 else np.nan
by_kind = both.assign(absdiff=(both.sonnet - both.human).abs()).groupby("kind").agg(
    n=("absdiff", "size"), mean_abs_diff=("absdiff", "mean"), dist_auto=("dist_auto_px", "mean"), dist_sonnet=("dist_sonnet_px", "mean")).round(2)
stats = dict(n_sets=len(df), n_both_kept=len(both), mean_abs_diff=round(mad, 3), median_abs_diff=round(med, 3), pearson_r=round(r_, 3))
print(conf.to_string())
print(stats)
print(by_kind.to_string())
INTERP = sys.argv[2] if len(sys.argv) > 2 else ""
CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;color:#222;background:#fff;line-height:1.45}
h1{font-size:21px} h2{font-size:17px;margin-top:24px} h3{font-size:13px;margin:0 0 3px 0} .k{color:#777;font-weight:normal}
.case{border:1px solid #ddd;border-radius:6px;padding:8px;margin:6px;background:#fafafa;display:inline-block;vertical-align:top;width:250px}
.case img{width:100%} .cap,.rs{font-size:11.5px;margin:3px 0} .rs{color:#a00}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0} td,th{border:1px solid #ccc;padding:3px 6px} th{background:#f0f0f0}
.ai{background:#f1ecff;border-left:4px solid #7a5cff;padding:6px 8px}"""
show = df[["set", "kind", "human_reject", "sonnet_reject", "human", "sonnet", "dist_auto_px", "dist_sonnet_px"]].round(2)
doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>AI ROI batch report</title><style>{CSS}</style></head><body>
<h1>Claude sub-agents redrawing Spine / Shaft ROIs: {html.escape(str(HUMAN_CSV.parent))} ({len(df)} sets, one-radius circle rule)</h1>
<p>Copies in batches; Spine ROI reset to the auto prefill; human edits and exclusions hidden from the AI. Circle rule set by the experimenter: one radius on every frame, sized so the spine at its largest fits inside. Values: spine post/pre = mean post / mean pre of the mean Ch2 intensity in the ROI (aligned TIFF). Centre distance = mean over pre and post frames.</p>
<p class="ai">Prepared by Claude (AI, Anthropic). Labelled interpretations are the AI's reading, not confirmed by the experimenter.
The original session was not modified.</p>
<h2>Exclusion: human vs Sonnet</h2>{conf.to_html(border=0)}
<h2>Sets used by both: spine post/pre</h2>
<p>n = {stats['n_both_kept']}; mean |Sonnet - human| = {stats['mean_abs_diff']}, median = {stats['median_abs_diff']}, Pearson r = {stats['pearson_r']}.</p>
{by_kind.to_html(border=0)}
<p class="ai"><b>AI interpretation (Claude):</b> {html.escape(INTERP)}</p>
<h2>All sets</h2>{show.to_html(index=False, border=0)}
<h2>Images (orange = auto, red = Sonnet, green = human; cyan = shaft ROI)</h2>{''.join(secs)}
</body></html>"""
OUT.write_text(doc, encoding="utf-8")
print(OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")
