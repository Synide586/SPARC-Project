#!/usr/bin/env python3
"""
catalogue_comparison.py  (v2 — fixes VizieR CG18 format)
----------------------------------------------------------
Cross-match SPARC (MLMOC v2) results against a reference catalogue.

Handles three known issues with VizieR CG18 downloads:
  1. Source column stored in scientific notation (2e+18) losing precision.
     Fix: always use sky-coordinate matching (1 arcsec), never source_id.
  2. 'Plx' (parallax) column wrongly detected as a probability column.
     Fix: explicit probability column name via --ref-prob-col, default 'Proba'.
  3. Gaia DR2 source_ids (reference) differ from Gaia DR3 source_ids (SPARC).
     Fix: sky-coordinate matching is the correct approach regardless.

Usage
-----
    python catalogue_comparison.py `
        --sparc     results/ngc7789_members.csv `
        --reference comparison_catalogs/ngc7789_40.csv `
        --cluster   NGC_7789 `
        --output    comparison/ngc7789

    Optional flags:
        --sparc-all   results/ngc7789_all_sources.csv   (for background in plots)
        --ref-ra      RA_ICRS         (RA column name in reference,  default: RA_ICRS)
        --ref-dec     DE_ICRS         (Dec column name in reference, default: DE_ICRS)
        --ref-prob-col  Proba         (probability column name,      default: Proba)
        --ref-prob-threshold  0.5     (min probability to count as member, default: 0.5)
        --tol-arcsec  1.0             (sky match tolerance in arcsec, default: 1.0)

Outputs
-------
    <output>_metrics.txt
    <output>_crossmatch.csv
    <output>_missed.csv
    <output>_extra.csv
    <output>_comparison_plots.png

Dependencies
------------
    pip install numpy pandas scipy matplotlib
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# Sky cross-match (always used — avoids DR2/DR3 source_id issue)
# ─────────────────────────────────────────────────────────────

def sky_crossmatch(
    ra_sparc:  np.ndarray,
    dec_sparc: np.ndarray,
    ra_ref:    np.ndarray,
    dec_ref:   np.ndarray,
    tol_arcsec: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For each reference source find the nearest SPARC source within tol_arcsec.
    Returns:
        ref_mask       boolean array of length len(ref)  — which ref rows matched
        sparc_indices  integer array — which SPARC row each matched ref row maps to
        separations    float array   — match separation in arcsec
    """
    def to_xyz(ra_deg, dec_deg):
        ra  = np.deg2rad(np.asarray(ra_deg,  dtype=float))
        dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
        return np.column_stack([
            np.cos(dec) * np.cos(ra),
            np.cos(dec) * np.sin(ra),
            np.sin(dec),
        ])

    tol_chord = 2.0 * np.sin(np.deg2rad(tol_arcsec / 3600.0) / 2.0)
    tree = cKDTree(to_xyz(ra_sparc, dec_sparc))
    dists, idxs = tree.query(to_xyz(ra_ref, dec_ref), k=1,
                              distance_upper_bound=tol_chord)
    ref_mask      = dists < tol_chord
    sparc_indices = idxs[ref_mask]
    separations   = np.degrees(2.0 * np.arcsin(dists[ref_mask] / 2.0)) * 3600.0
    return ref_mask, sparc_indices, separations


# ─────────────────────────────────────────────────────────────
# Core comparison
# ─────────────────────────────────────────────────────────────

def compare(
    sparc:              pd.DataFrame,
    ref:                pd.DataFrame,
    ref_ra_col:         str   = "RA_ICRS",
    ref_dec_col:        str   = "DE_ICRS",
    ref_prob_col:       str   = "Proba",
    ref_prob_threshold: float = 0.5,
    tol_arcsec:         float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Cross-match and compute metrics.

    Returns (matched, missed, extra, metrics_dict).
    """

    # ── Filter reference to confirmed members ─────────────────
    if ref_prob_col in ref.columns:
        prob = pd.to_numeric(ref[ref_prob_col], errors="coerce")
        ref_members = ref[prob >= ref_prob_threshold].copy().reset_index(drop=True)
        print(f"Reference members ('{ref_prob_col}' >= {ref_prob_threshold}): "
              f"{len(ref_members)}  (total rows in file: {len(ref)})")
    else:
        ref_members = ref.copy().reset_index(drop=True)
        print(f"Column '{ref_prob_col}' not found — treating all {len(ref)} rows as members.")

    # ── Coordinate columns ────────────────────────────────────
    if ref_ra_col not in ref_members.columns or ref_dec_col not in ref_members.columns:
        raise ValueError(
            f"Reference file must have columns '{ref_ra_col}' and '{ref_dec_col}'. "
            f"Available: {ref_members.columns.tolist()}"
        )
    if "ra" not in sparc.columns or "dec" not in sparc.columns:
        raise ValueError(
            f"SPARC file must have columns 'ra' and 'dec'. "
            f"Available: {sparc.columns.tolist()}"
        )

    # ── Sky cross-match ───────────────────────────────────────
    ref_mask, sparc_idx, seps = sky_crossmatch(
        sparc["ra"].values,           sparc["dec"].values,
        ref_members[ref_ra_col].values, ref_members[ref_dec_col].values,
        tol_arcsec=tol_arcsec,
    )

    # Matched
    matched_ref   = ref_members[ref_mask].copy().reset_index(drop=True)
    matched_sparc = sparc.iloc[sparc_idx].copy().reset_index(drop=True)
    matched_sparc.columns = [c if c in ("ra","dec") else c for c in matched_sparc.columns]
    matched_ref.columns   = [f"{c}_ref" for c in matched_ref.columns]
    matched_ref["sep_arcsec"] = seps
    matched = pd.concat([matched_sparc, matched_ref], axis=1)

    # Missed: in reference, no SPARC match
    missed = ref_members[~ref_mask].copy().reset_index(drop=True)

    # Extra: in SPARC, not matched to any reference source
    matched_sparc_positions = set(sparc_idx)
    extra = sparc.iloc[
        [i for i in range(len(sparc)) if i not in matched_sparc_positions]
    ].copy().reset_index(drop=True)

    # ── Metrics ───────────────────────────────────────────────
    n_ref   = len(ref_members)
    n_sparc = len(sparc)
    tp      = len(matched)
    fn      = len(missed)
    fp      = len(extra)

    recall    = tp / n_ref   if n_ref   > 0 else 0.0
    precision = tp / n_sparc if n_sparc > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    tier_counts = {}
    if "membership_tier" in matched.columns:
        tier_counts = matched["membership_tier"].value_counts().to_dict()

    metrics = {
        "n_sparc_members"       : n_sparc,
        "n_reference_members"   : n_ref,
        "n_matched"             : tp,
        "n_missed"              : fn,
        "n_extra"               : fp,
        "recall"                : recall,
        "precision"             : precision,
        "f1_score"              : f1,
        "tier_breakdown_matched": tier_counts,
        "p_final_matched_mean"  : float(matched["P_final"].mean())   if "P_final" in matched.columns   else None,
        "p_final_matched_median": float(matched["P_final"].median()) if "P_final" in matched.columns   else None,
        "p_final_extra_mean"    : float(extra["P_final"].mean())     if "P_final" in extra.columns     else None,
        "sep_mean_arcsec"       : float(matched["sep_arcsec"].mean()) if "sep_arcsec" in matched.columns else None,
    }
    return matched, missed, extra, metrics


# ─────────────────────────────────────────────────────────────
# Metrics report
# ─────────────────────────────────────────────────────────────

def format_metrics(metrics: dict, cluster: str,
                   ref_prob_col: str, ref_prob_threshold: float) -> str:
    lines = [
        "=" * 60,
        f"  COMPARISON METRICS: {cluster}",
        "=" * 60,
        f"  SPARC members             : {metrics['n_sparc_members']}",
        f"  Reference members         : {metrics['n_reference_members']}"
        f"  ('{ref_prob_col}' >= {ref_prob_threshold})",
        f"  Matched in both           : {metrics['n_matched']}",
        f"  Missed  (ref not SPARC)   : {metrics['n_missed']}",
        f"  Extra   (SPARC not ref)   : {metrics['n_extra']}",
        "",
        f"  Recall                    : {metrics['recall']:.3f}"
        f"  ({metrics['recall']*100:.1f}%)",
        f"  Precision                 : {metrics['precision']:.3f}"
        f"  ({metrics['precision']*100:.1f}%)",
        f"  F1 Score                  : {metrics['f1_score']:.3f}",
        "",
    ]
    if metrics["tier_breakdown_matched"]:
        lines.append("  Tier breakdown (matched):")
        for tier, count in sorted(metrics["tier_breakdown_matched"].items()):
            lines.append(f"    {tier:<26}: {count}")
        lines.append("")
    if metrics["p_final_matched_mean"] is not None:
        lines.append(f"  P_final (matched) mean    : {metrics['p_final_matched_mean']:.3f}")
        lines.append(f"  P_final (matched) median  : {metrics['p_final_matched_median']:.3f}")
    if metrics["p_final_extra_mean"] is not None:
        lines.append(f"  P_final (extra)   mean    : {metrics['p_final_extra_mean']:.3f}")
    if metrics["sep_mean_arcsec"] is not None:
        lines.append(f"  Mean match separation     : {metrics['sep_mean_arcsec']:.3f} arcsec")
    lines.append("=" * 60)
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────

COLORS = {
    "matched" : "#2196F3",
    "missed"  : "#F44336",
    "extra"   : "#FF9800",
    "field"   : "#BDBDBD",
}


def _scatter(ax, df, xcol, ycol, color, label, s=6, alpha=0.6, zorder=2):
    if xcol in df.columns and ycol in df.columns:
        x = pd.to_numeric(df[xcol], errors="coerce")
        y = pd.to_numeric(df[ycol], errors="coerce")
        ok = x.notna() & y.notna()
        ax.scatter(x[ok], y[ok], s=s, color=color, alpha=alpha,
                   label=label, zorder=zorder, linewidths=0)


def make_plots(sparc_all, matched, missed, extra,
               cluster_name, output_path, ref_ra_col, ref_dec_col):

    fig = plt.figure(figsize=(18, 11))
    fig.patch.set_facecolor("#1a1a2e")
    gs   = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

    for ax in axes:
        ax.set_facecolor("#16213e")
        for sp in ax.spines.values():
            sp.set_edgecolor("#2a2a4a")
        ax.tick_params(colors="#aaaacc", labelsize=9)
        ax.xaxis.label.set_color("#ccccee")
        ax.yaxis.label.set_color("#ccccee")
        ax.title.set_color("#eeeeff")

    leg_kw = dict(fontsize=7, markerscale=1.5, framealpha=0.3,
                  labelcolor="#ccccee", facecolor="#1a1a2e")

    # Panel 1 — Proper motion VPD
    ax = axes[0]
    _scatter(ax, sparc_all, "pmra", "pmdec", COLORS["field"],   "All candidates", s=3, alpha=0.12)
    _scatter(ax, extra,     "pmra", "pmdec", COLORS["extra"],   "SPARC only",      s=7, alpha=0.65)
    _scatter(ax, missed,    "pmRA", "pmDE",  COLORS["missed"],  "Reference only",  s=7, alpha=0.65)
    _scatter(ax, matched,   "pmra", "pmdec", COLORS["matched"], "Matched",         s=5, alpha=0.8)
    ax.set_xlabel("pmRA (mas/yr)");  ax.set_ylabel("pmDEC (mas/yr)")
    ax.set_title("Proper Motion Diagram");  ax.legend(**leg_kw)

    # Panel 2 — CMD
    ax = axes[1]
    _scatter(ax, sparc_all, "bp_rp", "gmag", COLORS["field"],  "All candidates", s=3, alpha=0.12)
    _scatter(ax, extra,     "bp_rp", "gmag", COLORS["extra"],  "SPARC only",     s=7, alpha=0.65)

    # Reference CMD: use BP-RP and Gmag columns from reference
    ref_bprp = "BP-RP_ref" if "BP-RP_ref" in missed.columns else (
               "BP-RP"     if "BP-RP"     in missed.columns else None)
    ref_gmag = "Gmag_ref"  if "Gmag_ref"  in missed.columns else (
               "Gmag"      if "Gmag"      in missed.columns else None)
    if ref_bprp and ref_gmag:
        _scatter(ax, missed, ref_bprp, ref_gmag, COLORS["missed"], "Reference only", s=7, alpha=0.65)

    matched_bprp = "bp_rp"
    matched_gmag = "gmag"
    _scatter(ax, matched, matched_bprp, matched_gmag, COLORS["matched"], "Matched", s=5, alpha=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("BP - RP (mag)"); ax.set_ylabel("G (mag)")
    ax.set_title("Colour-Magnitude Diagram"); ax.legend(**leg_kw)

    # Panel 3 — Parallax histogram
    ax = axes[2]
    bins = np.linspace(-0.1, 1.2, 55)
    kw   = dict(bins=bins, histtype="stepfilled", alpha=0.55, density=True)
    colour_map = {
        "Matched"        : COLORS["matched"],
        "Reference only" : COLORS["missed"],
        "SPARC only"     : COLORS["extra"],
    }
    for df_, xcol_, lbl_ in [
        (matched, "plx",  "Matched"),
        (missed,  "Plx",  "Reference only"),
        (extra,   "plx",  "SPARC only"),
    ]:
        if xcol_ in df_.columns:
            vals = pd.to_numeric(df_[xcol_], errors="coerce").dropna()
            if len(vals) > 2:
                ax.hist(vals, **kw, color=colour_map[lbl_], label=lbl_)
    ax.set_xlabel("Parallax (mas)"); ax.set_ylabel("Density")
    ax.set_title("Parallax Distribution")
    ax.legend(**leg_kw)

    # Panel 4 — P_final distributions
    ax = axes[3]
    bins_p = np.linspace(0.5, 1.0, 30)
    kw_p   = dict(bins=bins_p, histtype="step", linewidth=1.8, density=True)
    if "P_final" in matched.columns and len(matched) > 2:
        ax.hist(matched["P_final"].dropna(), **kw_p,
                color=COLORS["matched"], label="Matched")
    if "P_final" in extra.columns and len(extra) > 2:
        ax.hist(extra["P_final"].dropna(), **kw_p,
                color=COLORS["extra"], label="SPARC only", linestyle="--")
    ax.set_xlabel("P_final (SPARC)"); ax.set_ylabel("Density")
    ax.set_title("P_final Distribution"); ax.legend(**leg_kw)

    # Panel 5 — Spatial distribution
    ax = axes[4]
    _scatter(ax, sparc_all, "ra", "dec", COLORS["field"],   "All candidates", s=2, alpha=0.08)
    _scatter(ax, extra,     "ra", "dec", COLORS["extra"],   "SPARC only",      s=7, alpha=0.65)

    ref_ra_matched  = f"{ref_ra_col}_ref"
    ref_dec_matched = f"{ref_dec_col}_ref"
    _scatter(ax, missed, ref_ra_col,        ref_dec_col,        COLORS["missed"],  "Reference only", s=7, alpha=0.65)
    _scatter(ax, matched, "ra",             "dec",              COLORS["matched"], "Matched",        s=4, alpha=0.7)
    ax.set_xlabel("RA (deg)"); ax.set_ylabel("Dec (deg)")
    ax.set_title("Spatial Distribution"); ax.legend(**leg_kw)

    # Panel 6 — SPARC P_final vs reference Proba
    ax = axes[5]
    ref_prob_col_matched = next(
        (c for c in matched.columns if c.endswith("_ref") and
         "proba" in c.lower()), None
    )
    if ref_prob_col_matched and "P_final" in matched.columns:
        xv = pd.to_numeric(matched[ref_prob_col_matched], errors="coerce")
        yv = pd.to_numeric(matched["P_final"],            errors="coerce")
        ok = xv.notna() & yv.notna()
        ax.scatter(xv[ok], yv[ok], s=4, color=COLORS["matched"], alpha=0.45)
        ax.plot([0, 1], [0, 1], "w--", lw=0.8, alpha=0.4, label="1:1 line")
        if ok.sum() > 5:
            corr = float(np.corrcoef(xv[ok], yv[ok])[0, 1])
            ax.text(0.05, 0.92, f"r = {corr:.3f}", transform=ax.transAxes,
                    color="#aaffaa", fontsize=10)
        ax.set_xlabel("Reference probability (Proba)")
        ax.set_ylabel("P_final (SPARC)")
        ax.set_title("SPARC vs Reference Probability")
        ax.legend(**leg_kw)
    else:
        if "membership_tier" in matched.columns:
            tc = matched["membership_tier"].value_counts()
            colors_bar = [COLORS["matched"]] * len(tc)
            ax.barh(tc.index, tc.values, color=colors_bar, alpha=0.7)
            ax.set_xlabel("Count"); ax.set_title("Tier Breakdown (Matched Stars)")
            ax.tick_params(axis='y', labelsize=8)

    fig.suptitle(f"{cluster_name}  —  SPARC vs CG18 Comparison",
                 fontsize=14, color="#eeeeff", y=0.98, fontweight="bold")
    plt.savefig(output_path, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved plot : {output_path}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Compare SPARC results against a reference catalogue (CG18 / VizieR)."
    )
    p.add_argument("--sparc",     required=True,
                   help="SPARC members CSV  (ngc7789_members.csv)")
    p.add_argument("--reference", required=True,
                   help="Reference catalogue CSV  (CG18 VizieR download)")
    p.add_argument("--sparc-all", default=None,
                   help="SPARC all_sources CSV for background in plots (optional)")
    p.add_argument("--cluster",   default="Cluster",
                   help="Cluster name for titles")
    p.add_argument("--output",    default="comparison",
                   help="Output file prefix")
    p.add_argument("--ref-ra",    default="RA_ICRS",
                   help="RA column name in reference file  (default: RA_ICRS)")
    p.add_argument("--ref-dec",   default="DE_ICRS",
                   help="Dec column name in reference file (default: DE_ICRS)")
    p.add_argument("--ref-prob-col", default="Proba",
                   help="Probability column name in reference (default: Proba)")
    p.add_argument("--ref-prob-threshold", type=float, default=0.5,
                   help="Min probability to count as confirmed member (default: 0.5)")
    p.add_argument("--tol-arcsec", type=float, default=1.0,
                   help="Sky match tolerance in arcsec (default: 1.0)")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"Loading SPARC file     : {args.sparc}")
    sparc = pd.read_csv(args.sparc)
    print(f"  Rows: {len(sparc)}")

    print(f"Loading reference file : {args.reference}")
    ref = pd.read_csv(args.reference)
    print(f"  Rows: {len(ref)}")
    print(f"  Columns: {ref.columns.tolist()}")

    sparc_all_path = (args.sparc_all or
                      args.sparc.replace("_members.csv", "_all_sources.csv"))
    if os.path.exists(sparc_all_path):
        print(f"Loading all_sources    : {sparc_all_path}")
        sparc_all = pd.read_csv(sparc_all_path)
    else:
        print("all_sources file not found; using members file for background plots.")
        sparc_all = sparc.copy()

    print()
    matched, missed, extra, metrics = compare(
        sparc, ref,
        ref_ra_col         = args.ref_ra,
        ref_dec_col        = args.ref_dec,
        ref_prob_col       = args.ref_prob_col,
        ref_prob_threshold = args.ref_prob_threshold,
        tol_arcsec         = args.tol_arcsec,
    )

    print(f"\nMatched : {len(matched)}")
    print(f"Missed  : {len(missed)}")
    print(f"Extra   : {len(extra)}")

    report = format_metrics(metrics, args.cluster,
                             args.ref_prob_col, args.ref_prob_threshold)
    print("\n" + report)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    with open(f"{args.output}_metrics.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved metrics  : {args.output}_metrics.txt")

    matched.to_csv(f"{args.output}_crossmatch.csv", index=False)
    print(f"Saved crossmatch : {args.output}_crossmatch.csv")

    missed.to_csv(f"{args.output}_missed.csv", index=False)
    print(f"Saved missed   : {args.output}_missed.csv  ({len(missed)} rows)")

    extra.to_csv(f"{args.output}_extra.csv", index=False)
    print(f"Saved extra    : {args.output}_extra.csv   ({len(extra)} rows)")

    make_plots(sparc_all, matched, missed, extra,
               args.cluster, f"{args.output}_comparison_plots.png",
               args.ref_ra, args.ref_dec)

    print("\nDone.")


if __name__ == "__main__":
    main()