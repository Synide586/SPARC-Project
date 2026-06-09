#!/usr/bin/env python3
"""
MLMOC v2: uncertainty-aware open-cluster membership pipeline.

Key changes over the previous implementation
-------------------------------------------
1. No hard sliding/shrinking sample-source window.
2. Broad candidate selection around a kNN-derived astrometric centroid.
3. Monte Carlo Gaussian Mixture Model using Gaia uncertainties.
4. Empirical CMD ridge-line probability.
5. Final Random Forest classifier using astrometry, photometry, spatial, and quality features.
6. Combined final probability with tiered membership output.

Usage examples
--------------
Query Gaia DR3 directly:
    python SPARC.py \
        --cluster NGC_188 \
        --center-ra 11.798 --center-dec 85.244 \
        --radius-arcmin 33 \
        --output-prefix ngc188

Load a previously saved Gaia CSV instead of querying:
    python SPARC.py \
        --input-csv gaia_ngc188.csv \
        --cluster NGC_188 \
        --center-ra 11.798 --center-dec 85.244 \
        --radius-arcmin 33 \
        --output-prefix ngc188

Notes
-----
- Requires: numpy, pandas, scipy, scikit-learn, astropy, astroquery, matplotlib.
- The script saves:
    <prefix>_members.csv        final catalog with probabilities and tiers
    <prefix>_all_sources.csv    processed candidate pool
    <prefix>_summary.txt        run summary
    <prefix>_diagnostics.png    optional diagnostic figure
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KDTree, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    from astroquery.gaia import Gaia
except Exception:
    Gaia = None

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# -----------------------------------------------------------------------------
# Cluster presets
# -----------------------------------------------------------------------------

CLUSTER_PRESETS: Dict[str, Dict[str, float]] = {
    "NGC_188": {"center_ra": 11.798, "center_dec": 85.244, "radius_arcmin": 33.0},
    "NGC_2682": {"center_ra": 132.84605, "center_dec": 11.814, "radius_arcmin": 40.0},
    "M67": {"center_ra": 132.84605, "center_dec": 11.814, "radius_arcmin": 40.0},
}


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


def ensure_columns(df: pd.DataFrame, required: Iterable[str], context: str = "") -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} {context}".strip())



def robust_mad(x: np.ndarray) -> float:
    x = np.asarray(x)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return float(1.4826 * mad)



def gaussian_prob_from_distance(z: np.ndarray, scale: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    scale = max(scale, 1e-6)
    return np.exp(-0.5 * (z / scale) ** 2)



def angle_separation_arcmin(ra_deg: np.ndarray, dec_deg: np.ndarray, center_ra: float, center_dec: float) -> np.ndarray:
    ra1 = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec1 = np.deg2rad(np.asarray(dec_deg, dtype=float))
    ra0 = math.radians(center_ra)
    dec0 = math.radians(center_dec)

    sin_ddec = np.sin((dec1 - dec0) / 2.0)
    sin_dra = np.sin((ra1 - ra0) / 2.0)
    a = sin_ddec**2 + np.cos(dec1) * math.cos(dec0) * sin_dra**2
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    return np.rad2deg(c) * 60.0



def local_sky_density(ra: np.ndarray, dec: np.ndarray, k: int = 20) -> np.ndarray:
    """Approximate local density using tangent-plane projection and kNN area."""
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    dec0 = np.deg2rad(np.nanmedian(dec))
    x = (ra - np.nanmedian(ra)) * np.cos(dec0)
    y = dec - np.nanmedian(dec)
    pts = np.column_stack([x, y])
    if len(pts) < max(k + 1, 5):
        return np.ones(len(pts), dtype=float)
    tree = KDTree(pts)
    dists, _ = tree.query(pts, k=min(k + 1, len(pts)))
    rk = dists[:, -1] + 1e-6
    return 1.0 / (math.pi * rk * rk)


# -----------------------------------------------------------------------------
# Data acquisition
# -----------------------------------------------------------------------------


def build_gaia_query(center_ra: float, center_dec: float, radius_arcmin: float) -> str:
    radius_deg = radius_arcmin / 60.0
    return f"""
    SELECT
        source_id,
        ra,
        dec,
        parallax,
        parallax_error,
        pmra,
        pmra_error,
        pmdec,
        pmdec_error,
        ra_error,
        dec_error,
        ruwe,
        astrometric_excess_noise,
        astrometric_excess_noise_sig,
        phot_g_mean_mag,
        phot_g_mean_flux,
        phot_g_mean_flux_error,
        phot_bp_mean_mag,
        phot_rp_mean_mag,
        phot_bp_rp_excess_factor,
        radial_velocity,
        radial_velocity_error,
        parallax_pmra_corr,
        parallax_pmdec_corr,
        pmra_pmdec_corr
    FROM gaiadr3.gaia_source
    WHERE CONTAINS(
        POINT('ICRS', gaiadr3.gaia_source.ra, gaiadr3.gaia_source.dec),
        CIRCLE('ICRS', {center_ra}, {center_dec}, {radius_deg})
    ) = 1
    AND phot_g_mean_mag IS NOT NULL
    AND phot_bp_mean_mag IS NOT NULL
    AND phot_rp_mean_mag IS NOT NULL
    AND parallax IS NOT NULL
    AND pmra IS NOT NULL
    AND pmdec IS NOT NULL
    """



def query_gaia(center_ra: float, center_dec: float, radius_arcmin: float) -> pd.DataFrame:
    if Gaia is None:
        raise RuntimeError("astroquery.gaia is not available. Install astroquery first.")
    query = build_gaia_query(center_ra, center_dec, radius_arcmin)
    job = Gaia.launch_job_async(query, dump_to_file=False)
    tbl = job.get_results()
    df = tbl.to_pandas()
    return df


# -----------------------------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------------------------


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "source_id": "source_id",
        "ra": "ra",
        "dec": "dec",
        "parallax": "plx",
        "parallax_error": "e_plx",
        "pmra": "pmra",
        "pmra_error": "e_pmra",
        "pmdec": "pmdec",
        "pmdec_error": "e_pmdec",
        "ra_error": "e_ra",
        "dec_error": "e_dec",
        "ruwe": "ruwe",
        "astrometric_excess_noise": "aen",
        "astrometric_excess_noise_sig": "aen_sig",
        "phot_g_mean_mag": "gmag",
        "phot_g_mean_flux": "gflux",
        "phot_g_mean_flux_error": "e_gflux",
        "phot_bp_mean_mag": "bpmag",
        "phot_rp_mean_mag": "rpmag",
        "phot_bp_rp_excess_factor": "bp_rp_excess",
        "radial_velocity": "rv",
        "radial_velocity_error": "e_rv",
        "parallax_pmra_corr": "corr_plx_pmra",
        "parallax_pmdec_corr": "corr_plx_pmdec",
        "pmra_pmdec_corr": "corr_pmra_pmdec",
    }
    out = df.rename(columns=rename_map).copy()
    ensure_columns(out, ["source_id", "ra", "dec", "plx", "pmra", "pmdec", "gmag", "bpmag", "rpmag"])

    if "gflux" in out.columns and "e_gflux" in out.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["e_gmag"] = np.sqrt(
                (-2.5 / np.log(10) * out["e_gflux"] / out["gflux"]) ** 2 + 0.0027553202**2
            )
    else:
        out["e_gmag"] = np.nan

    out["bp_rp"] = out["bpmag"] - out["rpmag"]
    out["bp_g"] = out["bpmag"] - out["gmag"]
    out["g_rp"] = out["gmag"] - out["rpmag"]

    numeric_cols = [
        "ra", "dec", "plx", "e_plx", "pmra", "e_pmra", "pmdec", "e_pmdec",
        "e_ra", "e_dec", "ruwe", "aen", "aen_sig", "gmag", "e_gmag", "bpmag",
        "rpmag", "bp_rp_excess", "rv", "e_rv", "corr_plx_pmra", "corr_plx_pmdec",
        "corr_pmra_pmdec", "bp_rp", "bp_g", "g_rp",
    ]
    for col in numeric_cols:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["source_id"] = out["source_id"].astype(str)
    return out



def preprocess_dataframe(
    df: pd.DataFrame,
    center_ra: float,
    center_dec: float,
    radius_arcmin: float,
    ruwe_max: float = 1.4,
    gmag_max: Optional[float] = None,
) -> pd.DataFrame:
    df = standardize_columns(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df["r_arcmin"] = angle_separation_arcmin(df["ra"].values, df["dec"].values, center_ra, center_dec)
    df = df[df["r_arcmin"] <= radius_arcmin].copy()

    # Broad quality cuts. Keep physically plausible negative parallaxes; do not force plx >= 0.
    mask = (
        df["pmra"].notna() & df["pmdec"].notna() & df["plx"].notna() &
        df["gmag"].notna() & df["bpmag"].notna() & df["rpmag"].notna()
    )
    if gmag_max is not None:
        mask &= df["gmag"] <= gmag_max
    if "e_gmag" in df.columns:
        mask &= df["e_gmag"].isna() | (df["e_gmag"] <= 0.02)
    if "ruwe" in df.columns:
        mask &= df["ruwe"].isna() | (df["ruwe"] <= ruwe_max)
    if "e_plx" in df.columns:
        mask &= df["e_plx"].isna() | (df["e_plx"] < 2.0)
    if "e_pmra" in df.columns:
        mask &= df["e_pmra"].isna() | (df["e_pmra"] < 3.0)
    if "e_pmdec" in df.columns:
        mask &= df["e_pmdec"].isna() | (df["e_pmdec"] < 3.0)

    df = df[mask].copy()
    if len(df) == 0:
        raise ValueError("No sources remain after preprocessing.")

    # Add convenience quality/SNR features.
    with np.errstate(divide="ignore", invalid="ignore"):
        df["snr_plx"] = np.abs(df["plx"] / df["e_plx"])
        df["snr_pmra"] = np.abs(df["pmra"] / df["e_pmra"])
        df["snr_pmdec"] = np.abs(df["pmdec"] / df["e_pmdec"])
    df["snr_plx"] = df["snr_plx"].replace([np.inf, -np.inf], np.nan)
    df["snr_pmra"] = df["snr_pmra"].replace([np.inf, -np.inf], np.nan)
    df["snr_pmdec"] = df["snr_pmdec"].replace([np.inf, -np.inf], np.nan)

    df["local_density"] = local_sky_density(df["ra"].values, df["dec"].values, k=20)
    df = df.sort_values("r_arcmin").reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Initial centroid, broad candidate pool, and original-MLMOC kNN sample sources
# -----------------------------------------------------------------------------


def initial_knn_centroid(df: pd.DataFrame, inner_radius_arcmin: float = 10.0, gmag_cut: float = 18.0) -> Dict[str, float]:
    base = df.copy()
    base = base[base["r_arcmin"] <= inner_radius_arcmin]
    base = base[base["gmag"] <= gmag_cut]
    if len(base) < 25:
        base = df.nsmallest(min(len(df), 500), "r_arcmin").copy()
    if len(base) < 10:
        raise ValueError("Too few sources to estimate initial centroid.")

    n_neighbors = min(25, max(5, len(base) // 20))
    nbrs_pm = NearestNeighbors(n_neighbors=n_neighbors).fit(base[["pmra", "pmdec"]])
    distances_pm, _ = nbrs_pm.kneighbors(base[["pmra", "pmdec"]])
    pm_peak_idx = int(np.argmin(distances_pm[:, -1]))

    nbrs_plx = NearestNeighbors(n_neighbors=n_neighbors).fit(base[["plx"]])
    distances_plx, _ = nbrs_plx.kneighbors(base[["plx"]])
    plx_peak_idx = int(np.argmin(distances_plx[:, -1]))

    centroid = {
        "pmra_peak": float(base.iloc[pm_peak_idx]["pmra"]),
        "pmdec_peak": float(base.iloc[pm_peak_idx]["pmdec"]),
        "plx_peak": float(base.iloc[plx_peak_idx]["plx"]),
    }
    return centroid



def build_candidate_pool(df: pd.DataFrame, centroid: Dict[str, float], radius_arcmin: float) -> pd.DataFrame:
    # Robust widths from the local central sample; fallback to global MADs.
    core = df[df["r_arcmin"] <= min(0.5 * radius_arcmin, 12.0)].copy()
    if len(core) < 30:
        core = df.copy()

    s_pmra = max(0.4, robust_mad(core["pmra"].values))
    s_pmdec = max(0.4, robust_mad(core["pmdec"].values))
    s_plx = max(0.08, robust_mad(core["plx"].values))

    pmra_win = max(2.5 * s_pmra, 1.5)
    pmdec_win = max(2.5 * s_pmdec, 1.5)
    plx_win = max(3.0 * s_plx, 0.35)

    cand = df[
        (np.abs(df["pmra"] - centroid["pmra_peak"]) <= pmra_win)
        & (np.abs(df["pmdec"] - centroid["pmdec_peak"]) <= pmdec_win)
        & (np.abs(df["plx"] - centroid["plx_peak"]) <= plx_win)
        & (df["r_arcmin"] <= radius_arcmin)
    ].copy()

    # Safety fallback if the broad pool becomes too small.
    if len(cand) < 50:
        cand = df.copy()
    cand = cand.reset_index(drop=True)
    cand["candidate_pool"] = 1
    return cand


def build_sample_sources_original_knn(
    df: pd.DataFrame,
    centroid: Dict[str, float],
    radius_arcmin: float,
    max_iter: int = 120,
    min_sources: int = 60,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Original-MLMOC-style kNN refinement before GMM.

    The kNN peak gives target mean pmRA, pmDEC, and parallax. Then a rectangular
    window is iteratively slid and gently shrunk until the enclosed sample mean is
    close to the kNN target. The enclosed stars are the Sample Sources used to fit
    the GMM, while probabilities are still predicted for the full candidate pool.
    """
    if len(df) == 0:
        raise ValueError("Empty dataframe passed to kNN sample-source stage.")

    work = df[df["r_arcmin"] <= radius_arcmin].copy()
    if len(work) < min_sources:
        mask = np.ones(len(df), dtype=bool)
        return mask, {
            "n_sample_sources": float(mask.sum()),
            "sample_pmra_mean": float(np.nanmean(df["pmra"])),
            "sample_pmdec_mean": float(np.nanmean(df["pmdec"])),
            "sample_plx_mean": float(np.nanmean(df["plx"])),
            "sample_pmra_halfwidth": float("nan"),
            "sample_pmdec_halfwidth": float("nan"),
            "sample_plx_halfwidth": float("nan"),
        }

    target_pmra = float(centroid["pmra_peak"])
    target_pmdec = float(centroid["pmdec_peak"])
    target_plx = float(centroid["plx_peak"])

    core = work[(work["r_arcmin"] <= min(0.5 * radius_arcmin, 10.0)) & (work["gmag"] <= np.nanpercentile(work["gmag"], 60))].copy()
    if len(core) < min_sources:
        core = work.copy()

    # Initial broad windows centered on the kNN peak.
    pmra_half = max(1.5, 2.5 * robust_mad(core["pmra"].values))
    pmdec_half = max(1.5, 2.5 * robust_mad(core["pmdec"].values))
    plx_half = max(0.35, 3.0 * robust_mad(core["plx"].values))

    min_pmra_half = max(0.35, 0.75 * robust_mad(core["pmra"].values))
    min_pmdec_half = max(0.35, 0.75 * robust_mad(core["pmdec"].values))
    min_plx_half = max(0.06, 0.75 * robust_mad(core["plx"].values))

    c_pmra, c_pmdec, c_plx = target_pmra, target_pmdec, target_plx
    sample_mask = np.ones(len(work), dtype=bool)

    for _ in range(max_iter):
        sample_mask = (
            (np.abs(work["pmra"].values - c_pmra) <= pmra_half)
            & (np.abs(work["pmdec"].values - c_pmdec) <= pmdec_half)
            & (np.abs(work["plx"].values - c_plx) <= plx_half)
        )

        n_sel = int(sample_mask.sum())
        if n_sel < min_sources:
            pmra_half *= 1.08
            pmdec_half *= 1.08
            plx_half *= 1.08
            continue

        sel = work.loc[sample_mask]
        mean_pmra = float(np.nanmean(sel["pmra"].values))
        mean_pmdec = float(np.nanmean(sel["pmdec"].values))
        mean_plx = float(np.nanmean(sel["plx"].values))

        d_pmra = mean_pmra - target_pmra
        d_pmdec = mean_pmdec - target_pmdec
        d_plx = mean_plx - target_plx

        tol_pmra = max(0.03, 0.05 * pmra_half)
        tol_pmdec = max(0.03, 0.05 * pmdec_half)
        tol_plx = max(0.008, 0.05 * plx_half)

        if abs(d_pmra) <= tol_pmra and abs(d_pmdec) <= tol_pmdec and abs(d_plx) <= tol_plx:
            break

        # Slide the window so the enclosed mean approaches the kNN mean.
        c_pmra -= 0.60 * d_pmra
        c_pmdec -= 0.60 * d_pmdec
        c_plx -= 0.60 * d_plx

        # Gentle shrinkage once the window has enough stars, as in the original idea.
        pmra_half = max(min_pmra_half, pmra_half * 0.992)
        pmdec_half = max(min_pmdec_half, pmdec_half * 0.992)
        plx_half = max(min_plx_half, plx_half * 0.992)

    full_mask = np.zeros(len(df), dtype=bool)
    full_mask[df.index.isin(work.index)] = sample_mask
    if full_mask.sum() < min_sources:
        # Fallback to the broad candidate pool rather than returning a broken subset.
        full_mask = np.ones(len(df), dtype=bool)

    sel_full = df.loc[full_mask]
    summary = {
        "n_sample_sources": float(full_mask.sum()),
        "sample_pmra_mean": float(np.nanmean(sel_full["pmra"])),
        "sample_pmdec_mean": float(np.nanmean(sel_full["pmdec"])),
        "sample_plx_mean": float(np.nanmean(sel_full["plx"])),
        "sample_pmra_halfwidth": float(pmra_half),
        "sample_pmdec_halfwidth": float(pmdec_half),
        "sample_plx_halfwidth": float(plx_half),
    }
    return full_mask, summary


# -----------------------------------------------------------------------------
# Monte Carlo astrometric GMM
# -----------------------------------------------------------------------------


def _sample_astrometry(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    pmra_sigma = np.where(df["e_pmra"].notna(), np.maximum(df["e_pmra"].values, 1e-4), np.nanmedian(df["e_pmra"].values))
    pmdec_sigma = np.where(df["e_pmdec"].notna(), np.maximum(df["e_pmdec"].values, 1e-4), np.nanmedian(df["e_pmdec"].values))
    plx_sigma = np.where(df["e_plx"].notna(), np.maximum(df["e_plx"].values, 1e-4), np.nanmedian(df["e_plx"].values))

    pmra_sigma = np.where(np.isfinite(pmra_sigma), pmra_sigma, max(0.05, robust_mad(df["pmra"].values) / 10))
    pmdec_sigma = np.where(np.isfinite(pmdec_sigma), pmdec_sigma, max(0.05, robust_mad(df["pmdec"].values) / 10))
    plx_sigma = np.where(np.isfinite(plx_sigma), plx_sigma, max(0.03, robust_mad(df["plx"].values) / 10))

    sampled = np.column_stack([
        df["pmra"].values + rng.normal(0.0, pmra_sigma),
        df["pmdec"].values + rng.normal(0.0, pmdec_sigma),
        df["plx"].values + rng.normal(0.0, plx_sigma),
    ])
    return sampled



def monte_carlo_gmm_probabilities(
    df: pd.DataFrame,
    centroid: Dict[str, float],
    n_runs: int = 30,
    random_state: int = 42,
    sample_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if len(df) < 20:
        raise ValueError("Too few sources for GMM stage.")

    scaler = StandardScaler()
    base = df[["pmra", "pmdec", "plx"]].values
    scaler.fit(base)

    rng = np.random.default_rng(random_state)
    membership_accum = np.zeros(len(df), dtype=float)
    cluster_component_hits = []
    valid_runs = 0

    target_scaled = scaler.transform([[centroid["pmra_peak"], centroid["pmdec_peak"], centroid["plx_peak"]]])[0]

    if sample_mask is not None:
        sample_mask = np.asarray(sample_mask, dtype=bool)
        if sample_mask.shape[0] != len(df):
            raise ValueError("sample_mask length does not match dataframe length")
        if sample_mask.sum() < 20:
            sample_mask = None

    for run in range(n_runs):
        sampled = _sample_astrometry(df, rng)
        sampled_scaled = scaler.transform(sampled)
        fit_scaled = sampled_scaled[sample_mask] if sample_mask is not None else sampled_scaled

        try:
            gmm = GaussianMixture(
                n_components=2,
                covariance_type="full",
                reg_covar=1e-6,
                n_init=5,
                random_state=random_state + run,
            )
            gmm.fit(fit_scaled)
        except Exception:
            continue

        means = gmm.means_
        covs = gmm.covariances_
        d_to_centroid = np.linalg.norm(means - target_scaled[None, :], axis=1)
        dispersions = np.array([np.sqrt(np.trace(cov)) for cov in covs])

        # Score components: prefer centroid closeness and compactness.
        comp_score = d_to_centroid + 0.35 * dispersions
        cluster_idx = int(np.argmin(comp_score))
        cluster_component_hits.append(cluster_idx)

        prob = gmm.predict_proba(sampled_scaled)[:, cluster_idx]
        membership_accum += prob
        valid_runs += 1

    if valid_runs == 0:
        raise RuntimeError("All Monte Carlo GMM runs failed.")

    p_astro = membership_accum / valid_runs
    summary = {
        "gmm_valid_runs": float(valid_runs),
        "gmm_cluster_component_mean": float(np.mean(cluster_component_hits)) if cluster_component_hits else float("nan"),
    }
    return p_astro, summary


# -----------------------------------------------------------------------------
# CMD ridge model
# -----------------------------------------------------------------------------


def build_cmd_ridge(df: pd.DataFrame, secure_mask: np.ndarray, min_bins: int = 8) -> Dict[str, object]:
    secure = df[secure_mask].copy()
    if len(secure) < 25:
        return {"usable": False}

    secure = secure[np.isfinite(secure["gmag"]) & np.isfinite(secure["bp_rp"])].copy()
    if len(secure) < 25:
        return {"usable": False}

    nbins = max(min_bins, min(20, len(secure) // 20))
    bins = np.linspace(secure["gmag"].min(), secure["gmag"].max(), nbins + 1)
    secure["g_bin"] = pd.cut(secure["gmag"], bins=bins, include_lowest=True)

    rows = []
    for _, grp in secure.groupby("g_bin", observed=False):
        if len(grp) < 5:
            continue
        g_center = float(np.nanmedian(grp["gmag"]))
        color_med = float(np.nanmedian(grp["bp_rp"]))
        color_sig = max(0.05, robust_mad(grp["bp_rp"].values))
        rows.append((g_center, color_med, color_sig))

    if len(rows) < 4:
        return {"usable": False}

    ridge = pd.DataFrame(rows, columns=["g_center", "color_med", "color_sig"]).sort_values("g_center")
    interp_color = interp1d(ridge["g_center"], ridge["color_med"], bounds_error=False, fill_value="extrapolate")
    interp_sig = interp1d(ridge["g_center"], ridge["color_sig"], bounds_error=False, fill_value=(ridge["color_sig"].iloc[0], ridge["color_sig"].iloc[-1]))
    return {"usable": True, "ridge": ridge, "interp_color": interp_color, "interp_sig": interp_sig}



def cmd_probabilities(df: pd.DataFrame, ridge_model: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray]:
    if not ridge_model.get("usable", False):
        return np.full(len(df), np.nan), np.full(len(df), 0.5)
    expected_color = ridge_model["interp_color"](df["gmag"].values)
    color_sig = np.maximum(ridge_model["interp_sig"](df["gmag"].values), 0.05)
    color_dist = (df["bp_rp"].values - expected_color) / color_sig
    p_cmd = gaussian_prob_from_distance(color_dist, scale=1.2)
    return color_dist, p_cmd


# -----------------------------------------------------------------------------
# Spatial model
# -----------------------------------------------------------------------------


def spatial_probabilities(df: pd.DataFrame, secure_mask: np.ndarray) -> np.ndarray:
    secure = df[secure_mask].copy()
    if len(secure) < 10:
        # Fallback broad prior using whole sample radius distribution.
        r_scale = np.nanpercentile(df["r_arcmin"].values, 40)
    else:
        r_scale = np.nanpercentile(secure["r_arcmin"].values, 75)
    r_scale = max(float(r_scale), 1.0)
    return np.exp(-0.5 * (df["r_arcmin"].values / r_scale) ** 2)


# -----------------------------------------------------------------------------
# Final classifier
# -----------------------------------------------------------------------------

# The function is not called in the code
def train_final_classifier(df: pd.DataFrame, labels: pd.Series, feature_cols: List[str], random_state: int = 42) -> np.ndarray:
    X = df[feature_cols].copy()
    y = labels.copy()

    clf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=None,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    clf.fit(X, y)
    p = clf.predict_proba(X)[:, 1]
    return p


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------


@dataclass
class MLMOCResult:
    df_all: pd.DataFrame
    df_members: pd.DataFrame
    centroid: Dict[str, float]
    summary: Dict[str, float]



def run_mlmoc_v2(
    df_raw: pd.DataFrame,
    cluster_name: str,
    center_ra: float,
    center_dec: float,
    radius_arcmin: float,
    gmag_max: Optional[float] = None,
    mc_runs: int = 30,
    random_state: int = 42,
) -> MLMOCResult:
    df = preprocess_dataframe(df_raw, center_ra=center_ra, center_dec=center_dec, radius_arcmin=radius_arcmin, gmag_max=gmag_max)
    centroid = initial_knn_centroid(df)
    cand = build_candidate_pool(df, centroid, radius_arcmin=radius_arcmin)
    sample_mask, knn_sample_summary = build_sample_sources_original_knn(cand, centroid, radius_arcmin=radius_arcmin)
    cand["sample_source"] = sample_mask.astype(int)

    p_astro, gmm_summary = monte_carlo_gmm_probabilities(
        cand,
        centroid,
        n_runs=mc_runs,
        random_state=random_state,
        sample_mask=sample_mask,
    )
    cand["P_astro"] = p_astro

    secure_pos = cand["P_astro"] >= 0.90
    secure_neg = cand["P_astro"] <= 0.10

    ridge_model = build_cmd_ridge(cand, secure_pos.values)
    cmd_dist, p_cmd = cmd_probabilities(cand, ridge_model)
    cand["cmd_color_dist"] = cmd_dist
    cand["P_cmd"] = p_cmd

    cand["P_spatial"] = spatial_probabilities(cand, secure_pos.values)

    # Features for final classifier.
    feature_cols = [
        "pmra", "pmdec", "plx",
        "e_pmra", "e_pmdec", "e_plx",
        "r_arcmin", "local_density",
        "gmag", "bp_rp", "bp_g", "g_rp",
        "cmd_color_dist",
        "ruwe", "aen", "aen_sig", "bp_rp_excess",
        "snr_plx", "snr_pmra", "snr_pmdec",
    ]
    for col in feature_cols:
        if col not in cand.columns:
            cand[col] = np.nan

    # Train only if both classes are represented; otherwise fall back to P_astro.
    if secure_pos.sum() >= 15 and secure_neg.sum() >= 15:
        train_idx = cand.index[secure_pos | secure_neg]
        train_labels = pd.Series(np.where(cand.loc[train_idx, "P_astro"] >= 0.90, 1, 0), index=train_idx)
        model = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=500,
                        max_depth=None,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        model.fit(cand.loc[train_idx, feature_cols], train_labels)
        p_clf = model.predict_proba(cand[feature_cols])[:, 1]
    else:
        p_clf = p_astro.copy()
    cand["P_clf"] = p_clf

    # Final combined probability.
    cand["P_final"] = (
        0.35 * cand["P_astro"].fillna(0.5)
        + 0.35 * cand["P_clf"].fillna(cand["P_astro"].fillna(0.5))
        + 0.20 * cand["P_cmd"].fillna(0.5)
        + 0.10 * cand["P_spatial"].fillna(0.5)
    )
    cand["P_final"] = cand["P_final"].clip(0.0, 1.0)

    tier = np.full(len(cand), "field/ambiguous", dtype=object)
    tier[cand["P_final"] >= 0.8] = "secure_member"
    tier[(cand["P_final"] >= 0.6) & (cand["P_final"] < 0.8)] = "probable_member"
    tier[(cand["P_final"] >= 0.4) & (cand["P_final"] < 0.6)] = "candidate_member"
    cand["membership_tier"] = tier
    cand["is_member"] = cand["P_final"] >= 0.6

    # Extra diagnostics for interpretability.
    cand["expected_color"] = np.nan
    if ridge_model.get("usable", False):
        cand["expected_color"] = ridge_model["interp_color"](cand["gmag"].values)

    summary = {
        "n_downloaded_or_loaded": float(len(df_raw)),
        "n_after_preprocess": float(len(df)),
        "n_candidate_pool": float(len(cand)),
        "n_sample_sources": float(cand["sample_source"].sum()),
        "n_secure_members": float((cand["membership_tier"] == "secure_member").sum()),
        "n_probable_members": float((cand["membership_tier"] == "probable_member").sum()),
        "n_candidate_members": float((cand["membership_tier"] == "candidate_member").sum()),
        "n_final_members_pge0.6": float(cand["is_member"].sum()),
        **knn_sample_summary,
        **gmm_summary,
        "cmd_model_usable": float(bool(ridge_model.get("usable", False))),
        "cluster_pmra_peak": centroid["pmra_peak"],
        "cluster_pmdec_peak": centroid["pmdec_peak"],
        "cluster_plx_peak": centroid["plx_peak"],
    }

    members = cand[cand["is_member"]].copy().sort_values(["P_final", "P_astro"], ascending=[False, False])
    return MLMOCResult(df_all=cand, df_members=members, centroid=centroid, summary=summary)


# -----------------------------------------------------------------------------
# Plotting and output
# -----------------------------------------------------------------------------


def save_diagnostics(result: MLMOCResult, output_prefix: str) -> None:
    if plt is None:
        return
    df = result.df_all
    members = result.df_members

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    ax = axes[0, 0]
    ax.scatter(df["pmra"], df["pmdec"], s=4, alpha=0.25, label="candidate pool")
    ax.scatter(members["pmra"], members["pmdec"], s=6, alpha=0.8, label="members")
    ax.set_xlabel("pmRA (mas/yr)")
    ax.set_ylabel("pmDEC (mas/yr)")
    ax.legend()

    ax = axes[0, 1]
    ax.scatter(df["bp_rp"], df["gmag"], s=4, alpha=0.25)
    ax.scatter(members["bp_rp"], members["gmag"], s=6, alpha=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("BP-RP")
    ax.set_ylabel("G")

    ax = axes[1, 0]
    ax.hist(df["plx"], bins=50, alpha=0.4, label="candidate pool")
    ax.hist(members["plx"], bins=50, alpha=0.7, label="members")
    ax.set_xlabel("Parallax (mas)")
    ax.set_ylabel("Count")
    ax.legend()

    ax = axes[1, 1]
    ax.hist(df["P_final"], bins=20, alpha=0.7)
    ax.set_xlabel("P_final")
    ax.set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(f"{output_prefix}_diagnostics.png", dpi=180)
    plt.close(fig)



def save_outputs(result: MLMOCResult, output_prefix: str) -> None:
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    result.df_members.to_csv(f"{output_prefix}_members_2.csv", index=False)
    result.df_all.to_csv(f"{output_prefix}_all_sources_2.csv", index=False)
    with open(f"{output_prefix}_summary_2.txt", "w", encoding="utf-8") as f:
        for k, v in result.summary.items():
            f.write(f"{k}: {v}\n")
    save_diagnostics(result, output_prefix)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLMOC v2 uncertainty-aware cluster membership pipeline")
    parser.add_argument("--cluster", type=str, default="NGC_188", help="Cluster name for labeling and optional preset lookup")
    parser.add_argument("--center-ra", type=float, default=None, help="Cluster center RA in degrees")
    parser.add_argument("--center-dec", type=float, default=None, help="Cluster center Dec in degrees")
    parser.add_argument("--radius-arcmin", type=float, default=None, help="Search radius in arcmin")
    parser.add_argument("--gmag-max", type=float, default=None, help="Optional upper limit on G magnitude")
    parser.add_argument("--input-csv", type=str, default=None, help="Load Gaia-like CSV instead of querying Gaia")
    parser.add_argument("--output-prefix", type=str, default="mlmoc_v2", help="Prefix for output files")
    parser.add_argument("--mc-runs", type=int, default=30, help="Number of Monte Carlo GMM realizations")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    return parser.parse_args()



def resolve_cluster_geometry(args: argparse.Namespace) -> Tuple[float, float, float]:
    preset = CLUSTER_PRESETS.get(args.cluster, {})
    center_ra = args.center_ra if args.center_ra is not None else preset.get("center_ra")
    center_dec = args.center_dec if args.center_dec is not None else preset.get("center_dec")
    radius_arcmin = args.radius_arcmin if args.radius_arcmin is not None else preset.get("radius_arcmin")
    if center_ra is None or center_dec is None or radius_arcmin is None:
        raise ValueError("Provide --center-ra, --center-dec, and --radius-arcmin, or use a known preset cluster.")
    return float(center_ra), float(center_dec), float(radius_arcmin)



def main() -> None:
    args = parse_args()
    center_ra, center_dec, radius_arcmin = resolve_cluster_geometry(args)

    if args.input_csv:
        df_raw = pd.read_csv(args.input_csv)
    else:
        df_raw = query_gaia(center_ra=center_ra, center_dec=center_dec, radius_arcmin=radius_arcmin)

    result = run_mlmoc_v2(
        df_raw=df_raw,
        cluster_name=args.cluster,
        center_ra=center_ra,
        center_dec=center_dec,
        radius_arcmin=radius_arcmin,
        gmag_max=args.gmag_max,
        mc_runs=args.mc_runs,
        random_state=args.random_state,
    )
    save_outputs(result, args.output_prefix)

    print("Run complete.")
    print(f"Saved members: {args.output_prefix}_members.csv")
    print(f"Saved all sources: {args.output_prefix}_all_sources.csv")
    print(f"Saved summary: {args.output_prefix}_summary.txt")
    if plt is not None:
        print(f"Saved diagnostics: {args.output_prefix}_diagnostics.png")
    print("Summary:")
    for k, v in result.summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
