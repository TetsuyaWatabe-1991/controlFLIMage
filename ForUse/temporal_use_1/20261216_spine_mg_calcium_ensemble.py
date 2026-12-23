"""Single-spine model of Mg block, calcium and GCaMP6s during glutamate uncaging (Claude Opus 5.5, updated 2026-12-16).

Uncertain constants are drawn from published ranges (or stated assumptions) instead of being fixed. Every draw is
weighted by how well it reproduces the GCaMP F/F0 measured in 0 and 2 mM Mg. Nothing else is fitted: the values
measured in 0.1 and 0.3 mM Mg are only compared with the prediction.
  * GCaMP6s: rate-limited binding, brightness 63x from empty to full, and GCaMP takes up calcium.
  * Ca outside as in each experiment (4 or 2 mM).
  * F/F0 is always the first light-free 256 ms frame after the first pulse or train, measured and simulated.

Run:
    python 20261216_spine_mg_calcium_ensemble.py
"""
from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(r"G:/ImagingData/Tetsuya/20261118/gcamp_protocol_summary")
PLOT_1119 = Path(r"G:/ImagingData/Tetsuya/20261119/Analysis/Plot/plot_ch1_sum_ff0_uncaging_1to3.py")
CSV_B3 = Path(r"G:/ImagingData/Tetsuya/20261119/Analysis/B3_test_pos1_d1__TimeCourse.csv")
N_DRAWS, N_KEEP, SEED = 60000, 1000, 1
MG_MM = [0, 0.01, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0]
PULSES = [1, 5, 10, 20]
FARADAY, RT_F = 96485.0, 8.314 * 305.15 / 96485 * 1e3      # C/mol, mV
FRAME_S, N_FRAMES, DT = 0.256, 10, 2.5e-4
KD, HILL, BRIGHT = 144.0, 2.9, 63.0                         # GCaMP6s: nM, -, F(full)/F(empty)
#: Single NMDA channel 46 pS (Spruston 1995) x open probability 0.3 (Jahr 1992), both as used by Nimchinsky 2004.
NMDA_NS_PER_RECEPTOR = 0.046 * 0.3
#: Uncertain constants: low, high, log scale. "P" = published range, "A" = assumption.
RANGES = {
    "r_neck": (23, 1000, True),       # P: spine neck, MOhm (Acker 2016: 23-521; Beaulieu-Laroche & Harnett 2018: about 300-1000)
    "r_dend": (100, 500, True),       # A: local dendrite, MOhm
    "g_ampa1": (0.2, 2.5, True),      # P: AMPA conductance opened by one pulse = one release, nS (Beaulieu-Laroche & Harnett 2018)
    "n_nmda": (5, 30, True),          # P: NMDA receptors per spine (Spruston 1995, cited in Bartol 2015)
    "p_bind": (0.1, 0.6, False),      # A: share of free receptors that bind per pulse; gives 0.5-18 NMDA receptors (Nimchinsky 2004: 0.5-19)
    "tau_nmda": (0.05, 0.15, False),  # P: around 100 ms (Nimchinsky 2004), s
    "ca_share": (0.086, 0.128, False),  # P: Ca part of the NMDA current, 10.7 +- 2.1 % (Garaschuk 1996), taken at -70 mV and 2 mM Ca
    "volume": (0.03, 0.24, True),     # P: spine head, um3 (Bartol 2015 mean 0.03; Nimchinsky 2004 0.08; largest class 0.16 +- 0.08)
    "kappa": (16, 80, True),          # P: own (endogenous) calcium buffer (Sabatini 2002, Bartol 2015)
    "tau_ca": (0.02, 0.04, True),     # P: calcium removal without indicator, s (Sabatini 2002, Bartol 2015)
    "ca_rest": (50, 100, False),      # P: values used in papers, nM
    "gcamp": (5, 130, True),          # P: GCaMP3 in neurons 5.4-130 uM (Rose 2014 review)
    "k_off": (1.0, 2.0, True),        # P: GCaMP6s, 1/s (Chen 2013; Helassa 2016: half-time 346 ms at 37 C)
    "k_max": (5, 50, True),           # A: fastest GCaMP6s switching on, 1/s
}


def draw(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Random sets of the uncertain constants."""
    out = {}
    for k, (lo, hi, log) in RANGES.items():
        out[k] = np.exp(rng.uniform(np.log(lo), np.log(hi), n)) if log else rng.uniform(lo, hi, n)
    out["g_ampa"] = out["g_ampa1"] / out["p_bind"]            # all AMPA receptors of the spine, nS
    out["g_nmda"] = out["n_nmda"] * NMDA_NS_PER_RECEPTOR      # all NMDA receptors of the spine, nS
    return out


def unblock(v: np.ndarray, mg_mm: float) -> np.ndarray:
    """Share of NMDA receptor conductance free of Mg (Jahr-Stevens)."""
    return 1 / (1 + mg_mm / 3.57 * np.exp(-0.062 * v))


def ghk(v: np.ndarray, ca_out_mm: float) -> np.ndarray:
    """GHK driving term for Ca (mM)."""
    f = 2 * np.where(np.abs(v) < 1e-3, 1e-3, v) / RT_F
    return f * (5e-5 - ca_out_mm * np.exp(-f)) / (1 - np.exp(-f))


def simulate(p: dict[str, np.ndarray], mg_mm: float, ca_out_mm: float, n_pulses: int, hz: float, trace: bool = False) -> dict:
    """One train on every parameter set: F/F0 of the frames, peak voltage and peak free Ca."""
    n = len(p["r_neck"])
    ratio = p["k_max"] / p["k_off"]
    k_half = KD * (ratio + 1) ** (1 / HILL)                 # keeps the half-maximum at KD

    def ready(ca: np.ndarray) -> np.ndarray:
        return ca ** HILL / (ca ** HILL + k_half ** HILL)

    x0 = ready(p["ca_rest"])
    b0 = p["k_max"] * x0 / (p["k_max"] * x0 + p["k_off"])
    ceiling = ratio / (ratio + 1)
    light = lambda b: 1 + (BRIGHT - 1) * b / ceiling         # noqa: E731
    f0 = light(b0)
    ca_scale = p["ca_share"] * 70 / -ghk(np.full(1, -70.0), 2.0)[0]
    amp, des, bound, nmda = (np.zeros(n) for _ in range(4))
    v_d, v, ca, b = np.full(n, -70.0), np.full(n, -70.0), p["ca_rest"].copy(), b0.copy()
    peak_v, peak_ca, frames = v.copy(), ca.copy(), np.zeros((N_FRAMES, n))
    steps, k, log = int(round(FRAME_S / DT)), 0, []
    for s in range(steps * N_FRAMES):
        while k < n_pulses and s * DT >= k / hz - 1e-9:
            amp += p["p_bind"] * np.clip(1 - amp - des, 0, 1)
            bound += p["p_bind"] * (1 - bound)
            k += 1
        ga, gn = p["g_ampa"] * amp, p["g_nmda"] * nmda
        for _ in range(3):                                  # spine voltage follows the currents at once
            u = unblock(v, mg_mm)
            f = (v - v_d) * 1e3 / p["r_neck"] + (ga + gn * u) * v
            v = v - np.clip(f / (1e3 / p["r_neck"] + ga + gn * u * (1 + 0.062 * v * (1 - u))), -8, 8)
        v_d += DT / 0.008 * (-(v_d + 70) + (v - v_d) * p["r_dend"] / p["r_neck"])
        i_ca = -gn * unblock(v, mg_mm) * ca_scale * ghk(v, ca_out_mm)                     # pA, inward positive
        influx = i_ca * 1e-12 / (2 * FARADAY * p["volume"] * 1e-15) * 1e9                    # nM/s before buffering
        db = p["k_max"] * ready(ca) * (1 - b) - p["k_off"] * b
        ca = np.maximum(5.0, ca + DT * ((influx - 4 * p["gcamp"] * 1e3 * db) / (1 + p["kappa"]) - (ca - p["ca_rest"]) / p["tau_ca"]))
        b = np.clip(b + DT * db, 0, 1)
        dec = DT / 0.005 * amp
        amp, des = amp - dec, des + 0.7 * dec - DT / 0.15 * des
        nmda += DT * (bound - nmda) / 0.004
        bound -= DT * bound / p["tau_nmda"]
        peak_v, peak_ca = np.maximum(peak_v, v), np.maximum(peak_ca, ca)
        frames[s // steps] += light(b) / f0 / steps
        if trace:
            log.append((s * DT, np.median(v), np.median(ca), np.median(light(b) / f0), np.median(nmda)))
    return {"frames": frames, "v": peak_v, "ca": peak_ca, "trace": np.array(log)}


def read_out(frames: np.ndarray, n_pulses: int, hz: float) -> np.ndarray:
    """F/F0 as measured: the first frame that does not overlap the train."""
    return frames[int(((n_pulses - 1) / hz + 0.006) // FRAME_S) + 1]


def fit_points() -> pd.DataFrame:
    """Measured F/F0 in 0 mM Mg (20261117) and 2 mM Mg (20261118, 4.0 mW, spines not stimulated before)."""
    r = pd.read_csv(DIR / "reference_session_spines.csv")
    r = r[r.first_in_field].spine_first
    rows = [{"mg_mM": 0.0, "ca_mM": 4.0, "pulses": 1, "hz": 30, "ff0": r.median(), "low": r.min(), "high": r.max(), "n": len(r)}]
    d = pd.read_csv(DIR / "per_grab.csv", keep_default_na=False, na_values=["", "nan"])
    d = d[d.excluded.isna() & (d.power == 66) & ~d.restimulated]
    for (n, hz), s in d.groupby(["n_pulses", "hz"]).spine_first:
        rows.append({"mg_mM": 2.0, "ca_mM": 2.0, "pulses": n, "hz": hz, "ff0": s.median(), "low": s.min(), "high": s.max(), "n": len(s)})
    out = pd.DataFrame(rows)
    # Noise of one value 0.3; the model itself may be 15 % off; spines differ by 45 % (SD), less when several were averaged.
    out["sd"] = np.sqrt(0.3 ** 2 + (0.15 * out.ff0) ** 2 + (0.45 * out.ff0) ** 2 / out.n)
    return out


def comparison_points() -> pd.DataFrame:
    """Measured F/F0 in 0.1 and 0.3 mM Mg (20261119, one spine each). Never used for fitting."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("plot_1119", PLOT_1119)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["plot_1119"] = mod
    spec.loader.exec_module(mod)
    rows = []
    for mg, path in ((0.1, mod.CSV_PATH), (0.3, CSV_B3)):
        for tr in mod.collect_traces(path, 1):
            v = [f for t, f in zip(tr.time_from_uncaging_sec, tr.ff0) if t >= 0 and f == f]
            rows.append({"mg_mM": mg, "pulses": tr.n_pulses, "ff0": v[0], "grab": tr.flim_name, "power": tr.power_percent})
    return pd.DataFrame(rows).sort_values(["mg_mM", "pulses"])


def job(args: tuple) -> dict:
    """simulate() with positional arguments, for the process pool."""
    return simulate(*args)


def main() -> None:
    rng = np.random.default_rng(SEED)
    p = draw(N_DRAWS, rng)
    points = fit_points()
    points.round(3).to_csv(DIR / "simulation_measured_points.csv", index=False)
    with ProcessPoolExecutor(5) as ex:
        runs = [(p, r.mg_mM, r.ca_mM, int(r.pulses), float(r.hz)) for r in points.itertuples()]
        pred = np.array([read_out(s["frames"], a[3], a[4]) for s, a in zip(ex.map(job, runs), runs)])
        assert np.isfinite(pred).all()
        err = (pred - points.ff0.values[:, None]) ** 2 / points.sd.values[:, None] ** 2
        w = np.exp(-0.5 * err.sum(axis=0))
        w /= w.sum()
        print(f"effective number of sets {1 / (w ** 2).sum():.0f}")
        pick = rng.choice(N_DRAWS, 4000, p=w)
        fit = points.copy()
        fit[["model_low", "model_median", "model_high"]] = np.percentile(pred[:, pick], [10, 50, 90], axis=1).T
        fit[["free_low", "free_median", "free_high"]] = np.percentile(pred, [10, 50, 90], axis=1).T
        fit.round(3).to_csv(DIR / "simulation_fit.csv", index=False)
        print(fit.round(2).to_string(index=False))

        keep = rng.choice(N_DRAWS, N_KEEP, p=w)
        q = {k: a[keep] for k, a in p.items()}
        par = pd.DataFrame(q)
        par.round(5).to_csv(DIR / "simulation_parameter_sets.csv", index=False)
        print(par.quantile([0.1, 0.5, 0.9]).round(3).to_string())
        todo = [(ca, mg, n) for ca in (4.0, 2.0) for mg in MG_MM for n in PULSES]
        rows = []
        for (ca, mg, n), r in zip(todo, ex.map(job, [(q, mg, ca, n, 30.0) for ca, mg, n in todo])):
            lo, mid, hi = np.percentile(read_out(r["frames"], n, 30.0), [10, 50, 90])
            rows.append({"ca_out_mM": ca, "mg_mM": mg, "pulses": n, "ff0_low": lo, "ff0_median": mid, "ff0_high": hi,
                         "peak_V_mV": np.median(r["v"]), "V_low": np.percentile(r["v"], 10), "V_high": np.percentile(r["v"], 90),
                         "peak_free_Ca_nM": np.median(r["ca"])})
        out = pd.DataFrame(rows)
        out.round(3).to_csv(DIR / "simulation_mg_peaks.csv", index=False)
        print(out.pivot_table(index=["ca_out_mM", "mg_mM"], columns="pulses", values=["ff0_median", "peak_V_mV", "peak_free_Ca_nM"]).round(1).to_string())
        cases = {"mg0_1": (0.0, 1), "mg2_1": (2.0, 1)}
        tr = list(ex.map(job, [(q, mg, 4.0, n, 30.0, True) for mg, n in cases.values()]))
        np.savez_compressed(DIR / "simulation_traces.npz", **{k: r["trace"][::4].astype("f4") for k, r in zip(cases, tr)})

    # Only now, with the model finished: the values it was not fitted to.
    test = comparison_points().merge(out[out.ca_out_mM == 4], on=["mg_mM", "pulses"])
    test.round(3).to_csv(DIR / "simulation_heldout_points.csv", index=False)
    print(test[["mg_mM", "pulses", "ff0", "ff0_low", "ff0_median", "ff0_high", "power", "grab"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
