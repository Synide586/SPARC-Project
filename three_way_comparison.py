#!/usr/bin/env python3
"""
three_way_comparison.py
-----------------------
Compare ML-MOC (original algorithm), SPARC (new algorithm), and a
reference catalogue (CG18 / VizieR) for open-cluster membership.

Produces:
    <output>_metrics.txt
    <output>_comparison_plots.png

Usage (PowerShell)
------------------
    python three_way_comparison.py `
        --mlmoc   results/NGC_7789_members_new_ngc7789.xls `
        --sparc   results/ngc7789_members.csv `
        --ref     comparison_catalogs/ngc7789_40.csv `
        --cluster NGC_7789 `
        --output  comparison/ngc7789_threeway

Column conventions
------------------
ML-MOC file : id, RA, DEC, plx, pmRA, pmDEC, Gmag, BPmag, RPmag, P
SPARC  file : source_id, ra, dec, plx, pmra, pmdec, gmag, bp_rp, P_final, membership_tier
CG ref file : RA_ICRS, DE_ICRS, pmRA, pmDE, Plx, Gmag, BP-RP, Proba
              (standard VizieR CG18 / CG20 download)

Dependencies
------------
    pip install numpy pandas scipy matplotlib
"""

from __future__ import annotations
import argparse
import os
import warnings
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

# ── Colours ──────────────────────────────────────────────────
C = {
    "mlmoc"  : "#FF9800",
    "sparc"  : "#2196F3",
    "ref"    : "#4CAF50",
    "both"   : "#9C27B0",
    "field"  : "#BDBDBD",
    "missed" : "#F44336",
    "extra"  : "#00BCD4",
}
BG  = "#16213e"; FIG = "#1a1a2e"
TICK = "#aaaacc"; LAB = "#ccccee"; TTL = "#eeeeff"


# ── Sky cross-match ───────────────────────────────────────────
def _xyz(ra, dec):
    r = np.deg2rad(np.asarray(ra,  dtype=float))
    d = np.deg2rad(np.asarray(dec, dtype=float))
    return np.column_stack([np.cos(d)*np.cos(r),
                             np.cos(d)*np.sin(r),
                             np.sin(d)])


def match(ra1, dec1, ra2, dec2, tol_arcsec=1.0):
    tol = 2.0 * np.sin(np.deg2rad(tol_arcsec / 3600) / 2)
    tree = cKDTree(_xyz(ra1, dec1))
    dists, _ = tree.query(_xyz(ra2, dec2), k=1,
                          distance_upper_bound=tol)
    return dists < tol


def rpf(n_matched, n_algo, n_ref):
    rec  = n_matched / n_ref  if n_ref  > 0 else 0.0
    prec = n_matched / n_algo if n_algo > 0 else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0
    return rec, prec, f1


# ── Loaders ───────────────────────────────────────────────────
def load_mlmoc(path):
    try:
        df = pd.read_excel(path, engine="xlrd")
    except Exception:
        df = pd.read_csv(path)
    rn = {"RA":"ra","DEC":"dec","plx":"plx","pmRA":"pmra","pmDEC":"pmdec",
          "Gmag":"gmag","BPmag":"bpmag","RPmag":"rpmag","P":"prob"}
    df = df.rename(columns={k:v for k,v in rn.items() if k in df.columns})
    if "bpmag" in df.columns and "rpmag" in df.columns:
        df["bp_rp"] = df["bpmag"] - df["rpmag"]
    return df


def load_sparc(path):
    df = pd.read_csv(path)
    if "P_final" in df.columns and "prob" not in df.columns:
        df["prob"] = df["P_final"]
    return df


def load_ref(path, ra_col="RA_ICRS", dec_col="DE_ICRS",
             prob_col="Proba", threshold=0.5):
    df = pd.read_csv(path)
    df = df[pd.to_numeric(df[prob_col], errors="coerce") >= threshold].copy()
    df = df.rename(columns={ra_col:"ra", dec_col:"dec"})
    for old, new in [("pmRA","pmra"),("pmDE","pmdec"),("Plx","plx"),
                     ("Gmag","gmag"),(prob_col,"prob")]:
        if old in df.columns:
            df = df.rename(columns={old:new})
    if "BP-RP" in df.columns:
        df["bp_rp"] = pd.to_numeric(df["BP-RP"], errors="coerce")
    return df.reset_index(drop=True)


# ── Metrics ───────────────────────────────────────────────────
def compute_metrics(mlmoc, sparc, ref, tol=1.0):
    ref_in_m = match(mlmoc["ra"], mlmoc["dec"], ref["ra"], ref["dec"], tol)
    ref_in_s = match(sparc["ra"],  sparc["dec"],  ref["ra"], ref["dec"], tol)
    m_in_s   = match(sparc["ra"],  sparc["dec"],  mlmoc["ra"], mlmoc["dec"], tol)

    missed_m = ref[~ref_in_m].reset_index(drop=True)
    n_rec = match(sparc["ra"], sparc["dec"],
                  missed_m["ra"], missed_m["dec"], tol).sum() if len(missed_m) else 0

    rec_m, prec_m, f1_m = rpf(ref_in_m.sum(), len(mlmoc), len(ref))
    rec_s, prec_s, f1_s = rpf(ref_in_s.sum(), len(sparc),  len(ref))

    return {
        "n_mlmoc": len(mlmoc), "n_sparc": len(sparc), "n_ref": len(ref),
        "mlmoc_matched_ref": int(ref_in_m.sum()),
        "mlmoc_missed_ref":  int((~ref_in_m).sum()),
        "sparc_matched_ref": int(ref_in_s.sum()),
        "sparc_missed_ref":  int((~ref_in_s).sum()),
        "mlmoc_recall":  rec_m, "mlmoc_precision": prec_m, "mlmoc_f1": f1_m,
        "sparc_recall":  rec_s, "sparc_precision":  prec_s, "sparc_f1":  f1_s,
        "mlmoc_sparc_overlap": int(m_in_s.sum()),
        "only_in_mlmoc":  int((~m_in_s).sum()),
        "only_in_sparc":  int(len(sparc) - m_in_s.sum()),
        "mlmoc_missed_ref_n": len(missed_m),
        "sparc_recovered_mlmoc_misses": int(n_rec),
        "mlmoc_gmag_min": float(mlmoc["gmag"].min()),
        "mlmoc_gmag_max": float(mlmoc["gmag"].max()),
        "sparc_gmag_min": float(sparc["gmag"].min()),
        "sparc_gmag_max": float(sparc["gmag"].max()),
        "mlmoc_pmra_mean":  float(mlmoc["pmra"].mean()),
        "mlmoc_pmdec_mean": float(mlmoc["pmdec"].mean()),
        "mlmoc_plx_mean":   float(mlmoc["plx"].mean()),
        "sparc_pmra_mean":  float(sparc["pmra"].mean()),
        "sparc_pmdec_mean": float(sparc["pmdec"].mean()),
        "sparc_plx_mean":   float(sparc["plx"].mean()),
        "_ref_in_m": ref_in_m, "_ref_in_s": ref_in_s, "_m_in_s": m_in_s,
    }


def format_report(m, cluster):
    lines = [
        "=" * 65,
        f"  THREE-WAY COMPARISON: {cluster}",
        "=" * 65,
        f"  Datasets:",
        f"    ML-MOC members    : {m['n_mlmoc']}",
        f"    SPARC  members    : {m['n_sparc']}",
        f"    Reference (CG18)  : {m['n_ref']}  (Proba >= 0.5)",
        "",
        f"  ML-MOC vs CG18 Reference:",
        f"    Matched           : {m['mlmoc_matched_ref']}",
        f"    Missed            : {m['mlmoc_missed_ref']}",
        f"    Recall            : {m['mlmoc_recall']:.1%}",
        f"    Precision         : {m['mlmoc_precision']:.1%}",
        f"    F1 Score          : {m['mlmoc_f1']:.3f}",
        f"    G mag range       : {m['mlmoc_gmag_min']:.1f} to {m['mlmoc_gmag_max']:.1f}",
        "",
        f"  SPARC vs CG18 Reference:",
        f"    Matched           : {m['sparc_matched_ref']}",
        f"    Missed            : {m['sparc_missed_ref']}",
        f"    Recall            : {m['sparc_recall']:.1%}",
        f"    Precision         : {m['sparc_precision']:.1%}",
        f"    F1 Score          : {m['sparc_f1']:.3f}",
        f"    G mag range       : {m['sparc_gmag_min']:.1f} to {m['sparc_gmag_max']:.1f}",
        "",
        f"  SPARC improvement over ML-MOC:",
        f"    Recall gain       : {(m['sparc_recall']-m['mlmoc_recall'])*100:+.1f} percentage points",
        f"    F1 change         : {m['sparc_f1']-m['mlmoc_f1']:+.3f}",
        f"    Magnitude depth   : {m['sparc_gmag_max']-m['mlmoc_gmag_max']:+.1f} mag deeper",
        "",
        f"  ML-MOC / SPARC overlap:",
        f"    Stars in both     : {m['mlmoc_sparc_overlap']}",
        f"    Only in ML-MOC    : {m['only_in_mlmoc']}",
        f"    Only in SPARC     : {m['only_in_sparc']}",
        "",
        f"  Recovery of ML-MOC misses by SPARC:",
        f"    Ref stars missed by ML-MOC  : {m['mlmoc_missed_ref_n']}",
        f"    Of those, found by SPARC    : {m['sparc_recovered_mlmoc_misses']}",
        f"    Recovery rate               : {m['sparc_recovered_mlmoc_misses']/max(m['mlmoc_missed_ref_n'],1):.1%}",
        "",
        f"  Mean astrometry (members):",
        f"    ML-MOC: pmRA={m['mlmoc_pmra_mean']:.3f}  pmDEC={m['mlmoc_pmdec_mean']:.3f}  plx={m['mlmoc_plx_mean']:.3f}",
        f"    SPARC:  pmRA={m['sparc_pmra_mean']:.3f}  pmDEC={m['sparc_pmdec_mean']:.3f}  plx={m['sparc_plx_mean']:.3f}",
        "=" * 65,
    ]
    return "\n".join(lines)


# ── Plots ─────────────────────────────────────────────────────
def _ax(ax):
    ax.set_facecolor(BG)
    for sp in ax.spines.values(): sp.set_edgecolor("#2a2a4a")
    ax.tick_params(colors=TICK, labelsize=8)
    ax.xaxis.label.set_color(LAB); ax.yaxis.label.set_color(LAB)
    ax.title.set_color(TTL)
    return ax


def _sc(ax, df, xc, yc, col, lbl, s=5, a=0.65, z=2):
    if xc in df.columns and yc in df.columns:
        x = pd.to_numeric(df[xc], errors="coerce")
        y = pd.to_numeric(df[yc], errors="coerce")
        ok = x.notna() & y.notna()
        ax.scatter(x[ok], y[ok], s=s, c=col, alpha=a, label=lbl,
                   zorder=z, linewidths=0)


def make_plots(mlmoc, sparc, ref, metrics, cluster, out):
    rim = metrics["_ref_in_m"]
    ris = metrics["_ref_in_s"]
    mis = metrics["_m_in_s"]

    ref_only_m  = ref[rim & ~ris]
    ref_only_s  = ref[~rim & ris]
    ref_both    = ref[rim & ris]
    ref_neither = ref[~rim & ~ris]

    fig = plt.figure(figsize=(20, 13))
    fig.patch.set_facecolor(FIG)
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.40, wspace=0.32)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(4)]
    for ax in axes: _ax(ax)
    lkw = dict(fontsize=7, markerscale=1.4, framealpha=0.3,
               labelcolor=LAB, facecolor=FIG)

    # 0: VPD ML-MOC vs SPARC
    ax = axes[0]
    _sc(ax, sparc, "pmra","pmdec", C["sparc"],"SPARC",  s=4, a=0.40, z=1)
    _sc(ax, mlmoc, "pmra","pmdec", C["mlmoc"],"ML-MOC", s=4, a=0.60, z=2)
    ax.set_xlabel("pmRA (mas/yr)"); ax.set_ylabel("pmDEC (mas/yr)")
    ax.set_title("Proper Motion: ML-MOC vs SPARC"); ax.legend(**lkw)

    # 1: CMD ML-MOC vs SPARC
    ax = axes[1]
    _sc(ax, sparc, "bp_rp","gmag", C["sparc"],"SPARC",  s=4, a=0.35, z=1)
    _sc(ax, mlmoc, "bp_rp","gmag", C["mlmoc"],"ML-MOC", s=4, a=0.55, z=2)
    ax.invert_yaxis()
    ax.set_xlabel("BP-RP (mag)"); ax.set_ylabel("G (mag)")
    ax.set_title("CMD: ML-MOC vs SPARC"); ax.legend(**lkw)

    # 2: Parallax histogram
    ax = axes[2]
    bins = np.linspace(0.1, 0.9, 50)
    kw = dict(bins=bins, histtype="step", linewidth=1.8, density=True)
    pm = pd.to_numeric(mlmoc["plx"], errors="coerce").dropna()
    ps = pd.to_numeric(sparc["plx"], errors="coerce").dropna()
    pr = pd.to_numeric(ref["plx"],   errors="coerce").dropna() if "plx" in ref.columns else pd.Series(dtype=float)
    if len(pm)>2: ax.hist(pm, **kw, color=C["mlmoc"], label="ML-MOC")
    if len(ps)>2: ax.hist(ps, **kw, color=C["sparc"],  label="SPARC")
    if len(pr)>2: ax.hist(pr, **kw, color=C["ref"],    label="CG18", linestyle="--")
    ax.set_xlabel("Parallax (mas)"); ax.set_ylabel("Density")
    ax.set_title("Parallax Distribution"); ax.legend(**lkw)

    # 3: Magnitude depth
    ax = axes[3]
    bins_g = np.arange(8, 21, 0.5)
    kw_g = dict(bins=bins_g, histtype="step", linewidth=1.8)
    gm = pd.to_numeric(mlmoc["gmag"], errors="coerce").dropna()
    gs2 = pd.to_numeric(sparc["gmag"], errors="coerce").dropna()
    gr = pd.to_numeric(ref["gmag"],   errors="coerce").dropna() if "gmag" in ref.columns else pd.Series(dtype=float)
    if len(gm)>2:  ax.hist(gm,  **kw_g, color=C["mlmoc"], label=f"ML-MOC  G<={mlmoc['gmag'].max():.1f}")
    if len(gs2)>2: ax.hist(gs2, **kw_g, color=C["sparc"],  label=f"SPARC   G<={sparc['gmag'].max():.1f}")
    if len(gr)>2:  ax.hist(gr,  **kw_g, color=C["ref"],    label="CG18 ref", linestyle="--")
    ax.axvline(18, color="white", lw=0.8, linestyle=":", alpha=0.6)
    ax.set_xlabel("G magnitude"); ax.set_ylabel("Count")
    ax.set_title("Magnitude Depth  (dotted: G=18)"); ax.legend(**lkw)

    # 4: Spatial — ref member recovery
    ax = axes[4]
    _sc(ax, ref_neither,"ra","dec", C["field"], "Missed by both", s=12, a=0.7, z=1)
    _sc(ax, ref_only_m, "ra","dec", C["mlmoc"], "Only ML-MOC",   s=8,  a=0.8, z=2)
    _sc(ax, ref_only_s, "ra","dec", C["sparc"],  "Only SPARC",    s=8,  a=0.8, z=2)
    _sc(ax, ref_both,   "ra","dec", C["both"],   "Both",          s=5,  a=0.5, z=3)
    ax.set_xlabel("RA (deg)"); ax.set_ylabel("Dec (deg)")
    ax.set_title("Spatial: CG18 Member Recovery"); ax.legend(**lkw)

    # 5: CMD coloured by who found each CG18 star
    ax = axes[5]
    _sc(ax, ref_neither,"bp_rp","gmag", C["field"], "Missed by both", s=10, a=0.7, z=1)
    _sc(ax, ref_only_m, "bp_rp","gmag", C["mlmoc"], "Only ML-MOC",   s=8,  a=0.8, z=2)
    _sc(ax, ref_only_s, "bp_rp","gmag", C["sparc"],  "Only SPARC",    s=8,  a=0.8, z=2)
    _sc(ax, ref_both,   "bp_rp","gmag", C["both"],   "Both",          s=4,  a=0.5, z=3)
    ax.invert_yaxis()
    ax.set_xlabel("BP-RP (mag)"); ax.set_ylabel("G (mag)")
    ax.set_title("CMD: CG18 Stars by Who Found Them"); ax.legend(**lkw)

    # 6: Metrics bar chart
    ax = axes[6]
    lbls = ["Recall", "Precision", "F1"]
    mv   = [metrics["mlmoc_recall"], metrics["mlmoc_precision"], metrics["mlmoc_f1"]]
    sv   = [metrics["sparc_recall"],  metrics["sparc_precision"],  metrics["sparc_f1"]]
    x = np.arange(3); w = 0.35
    b1 = ax.bar(x-w/2, mv, w, color=C["mlmoc"], alpha=0.85, label="ML-MOC")
    b2 = ax.bar(x+w/2, sv, w, color=C["sparc"],  alpha=0.85, label="SPARC")
    for b in list(b1)+list(b2):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f"{b.get_height():.2f}", ha="center", va="bottom",
                color=TTL, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lbls, color=LAB)
    ax.set_ylim(0, 1.18); ax.set_ylabel("Score")
    ax.set_title("Metrics vs CG18 Reference"); ax.legend(**lkw)

    # 7: Probability distributions
    ax = axes[7]
    bins_p = np.linspace(0, 1, 26)
    kw_p = dict(bins=bins_p, histtype="step", linewidth=1.8, density=True)
    if "prob" in mlmoc.columns:
        ax.hist(mlmoc["prob"].dropna(), **kw_p, color=C["mlmoc"], label="ML-MOC P")
    if "P_final" in sparc.columns:
        ax.hist(sparc["P_final"].dropna(), **kw_p, color=C["sparc"], label="SPARC P_final")
    if "prob" in ref.columns:
        ax.hist(ref["prob"].dropna(), **kw_p, color=C["ref"], label="CG18 Proba", linestyle="--")
    ax.set_xlabel("Membership Probability"); ax.set_ylabel("Density")
    ax.set_title("Probability Distributions"); ax.legend(**lkw)

    fig.suptitle(f"{cluster}  —  ML-MOC vs SPARC vs CG18",
                 fontsize=15, color=TTL, y=0.99, fontweight="bold")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved plot: {out}")


# ── CLI ────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mlmoc",  required=True)
    p.add_argument("--sparc",  required=True)
    p.add_argument("--ref",    required=True)
    p.add_argument("--cluster", default="Cluster")
    p.add_argument("--output",  default="threeway")
    p.add_argument("--ref-ra",  default="RA_ICRS")
    p.add_argument("--ref-dec", default="DE_ICRS")
    p.add_argument("--ref-prob", default="Proba")
    p.add_argument("--ref-prob-threshold", type=float, default=0.5)
    p.add_argument("--tol-arcsec", type=float, default=1.0)
    args = p.parse_args()

    print(f"Loading ML-MOC : {args.mlmoc}")
    mlmoc = load_mlmoc(args.mlmoc)
    print(f"  Rows: {len(mlmoc)}")

    print(f"Loading SPARC  : {args.sparc}")
    sparc = load_sparc(args.sparc)
    print(f"  Rows: {len(sparc)}")

    print(f"Loading ref    : {args.ref}")
    ref = load_ref(args.ref, args.ref_ra, args.ref_dec,
                   args.ref_prob, args.ref_prob_threshold)
    print(f"  Members: {len(ref)}")

    m = compute_metrics(mlmoc, sparc, ref, args.tol_arcsec)
    report = format_report(m, args.cluster)
    print("\n" + report)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(f"{args.output}_metrics.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved metrics: {args.output}_metrics.txt")

    make_plots(mlmoc, sparc, ref, m, args.cluster,
               f"{args.output}_comparison_plots.png")
    print("Done.")


if __name__ == "__main__":
    main()