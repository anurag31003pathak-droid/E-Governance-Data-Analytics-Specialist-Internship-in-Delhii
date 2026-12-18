"""Generate a realistic 800,000-record synthetic Delhi Municipal Corporation dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data.metadata import (
    LEGACY_OFFICE_CODE_MAP,
    SERVICES,
    build_office_registry,
)
from src.utils.config import get_logger, load_config, resolve_path

logger = get_logger(__name__)


def _seasonal_day_weights(dates: pd.DatetimeIndex, pattern: str) -> np.ndarray:
    """Compute relative daily arrival weights for a seasonality pattern."""
    months = dates.month.to_numpy()
    weights = np.ones(len(dates), dtype=np.float64)
    if pattern == "monsoon":
        # Jul-Sep spike
        weights = np.where(np.isin(months, [7, 8, 9]), 1.65, weights)
        weights = np.where(np.isin(months, [6, 10]), 1.25, weights)
    elif pattern == "q1_q4":
        # Jan-Mar and Oct-Dec fiscal/rebate cycles
        weights = np.where(np.isin(months, [1, 2, 3]), 1.50, weights)
        weights = np.where(np.isin(months, [10, 11, 12]), 1.25, weights)
    elif pattern == "summer":
        weights = np.where(np.isin(months, [4, 5, 6]), 1.45, weights)
    elif pattern == "winter_wedding":
        weights = np.where(np.isin(months, [11, 12, 1, 2]), 1.70, weights)
    return weights


def generate_synthetic_dataset(
    n_records: int = 800_000,
    seed: int = 42,
    raw_output_path: str | Path | None = None,
    sample_csv_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate 800,000 synthetic citizen service requests with realistic anomalies."""
    rng = np.random.default_rng(seed)
    logger.info("Generating synthetic dataset (%d records, seed=%d)...", n_records, seed)

    offices = build_office_registry()
    n_offices = len(offices)
    n_services = len(SERVICES)

    # Reserve ~1.5% for realistic duplicate records so final raw count == n_records
    n_dup = int(round(n_records * 0.015))
    n_base = n_records - n_dup

    # Build (office x service) weight matrix for base allocations
    pair_records: List[Dict[str, object]] = []
    for o_idx, off in enumerate(offices):
        for s_idx, srv in enumerate(SERVICES):
            # Subtle realistic specialization: Tier-01 handles slightly more digital services
            spec_mult = 1.0
            if off["office_tier"] == "01" and srv["service_code"] in {"SRV-CCW-01", "SRV-REV-01", "SRV-HLT-01"}:
                spec_mult = 1.25
            elif off["office_tier"] == "03" and srv["department"] == "Town Planning & Building":
                spec_mult = 1.15

            w = float(off["volume_mult"]) * float(srv["demand_weight"]) * spec_mult
            pair_records.append(
                {
                    "o_idx": o_idx,
                    "s_idx": s_idx,
                    "weight": w,
                    "office_code": off["office_code"],
                    "district": off["district"],
                    "office_tier": off["office_tier"],
                    "tat_mult": float(off["tat_mult"]),
                    "pending_mult": float(off["pending_mult"]),
                    "grievance_close_prob": float(off["grievance_close_prob"]),
                    "growth_2025": float(off["growth_2025"]),
                    "service_type": srv["service_type"],
                    "service_code": srv["service_code"],
                    "department": srv["department"],
                    "sla_days": int(srv["sla_days"]),
                    "base_tat": float(srv["base_tat"]),
                    "priority": srv["priority"],
                    "value_weight": float(srv["value_weight"]),
                    "grievance_prob": float(srv["grievance_prob"]),
                    "pending_prob": float(srv["pending_prob"]),
                    "seasonality": srv["seasonality"],
                }
            )

    pair_df = pd.DataFrame(pair_records)
    pair_probs = pair_df["weight"].to_numpy()
    pair_probs /= pair_probs.sum()

    # Sample (office, service) pairs for n_base rows
    pair_idx = rng.choice(len(pair_df), size=n_base, p=pair_probs)

    # Extract vectorized arrays for each row
    office_code_arr = pair_df["office_code"].to_numpy()[pair_idx]
    district_arr = pair_df["district"].to_numpy()[pair_idx]
    office_tier_arr = pair_df["office_tier"].to_numpy()[pair_idx]
    service_type_arr = pair_df["service_type"].to_numpy()[pair_idx]
    service_code_arr = pair_df["service_code"].to_numpy()[pair_idx]
    department_arr = pair_df["department"].to_numpy()[pair_idx]
    sla_days_arr = pair_df["sla_days"].to_numpy()[pair_idx]
    base_tat_arr = pair_df["base_tat"].to_numpy()[pair_idx]
    tat_mult_arr = pair_df["tat_mult"].to_numpy()[pair_idx]
    pending_mult_arr = pair_df["pending_mult"].to_numpy()[pair_idx]
    gclose_prob_arr = pair_df["grievance_close_prob"].to_numpy()[pair_idx]
    growth_2025_arr = pair_df["growth_2025"].to_numpy()[pair_idx]
    priority_arr = pair_df["priority"].to_numpy()[pair_idx]
    value_weight_arr = pair_df["value_weight"].to_numpy()[pair_idx]
    grievance_prob_arr = pair_df["grievance_prob"].to_numpy()[pair_idx]
    pending_prob_arr = pair_df["pending_prob"].to_numpy()[pair_idx]
    seasonality_arr = pair_df["seasonality"].to_numpy()[pair_idx]

    # Date generation (2024-01-01 to 2025-12-31 = 731 days)
    all_dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    n_days = len(all_dates)
    is_2025_day = np.asarray(all_dates.year == 2025)

    # Precompute seasonal CDF per seasonality type & year split
    season_patterns = ["flat", "monsoon", "q1_q4", "summer", "winter_wedding"]
    season_weights = {pat: _seasonal_day_weights(all_dates, pat) for pat in season_patterns}

    # Assign request dates respecting seasonality + 2025 growth per district/service
    day_indices = np.empty(n_base, dtype=np.int32)
    # Also introduce genuine 2025 operational transitions for realistic segment migration:
    # - Group A (Digitization Wave in 2025): Revenue & CCW in Tier-02 offices get 28% faster TAT in 2025 & +22% volume
    # - Group B (Capacity Strain in 2025): North East, Shahdara, South West Tier-02/03 offices get +25% TAT & +30% volume
    digitized_2025 = (office_tier_arr == "02") & np.isin(
        department_arr, ["Revenue & Property Tax", "Citizen Certificates & Welfare"]
    )
    strained_2025 = np.isin(
        district_arr, ["North East Delhi", "Shahdara", "South West Delhi"]
    ) & np.isin(office_tier_arr, ["02", "03"])

    for pat in season_patterns:
        mask_pat = seasonality_arr == pat
        if not np.any(mask_pat):
            continue
        base_w = season_weights[pat]
        # Draw year first using row-level growth_2025
        eff_growth = growth_2025_arr[mask_pat].copy()
        eff_growth = np.where(digitized_2025[mask_pat], eff_growth * 1.15, eff_growth)
        eff_growth = np.where(strained_2025[mask_pat], eff_growth * 1.18, eff_growth)
        p_2025 = eff_growth / (1.0 + eff_growth)
        choose_2025 = rng.random(mask_pat.sum()) < p_2025

        w_2024 = base_w[~is_2025_day]
        w_2024 = w_2024 / w_2024.sum()
        w_2025 = base_w[is_2025_day]
        w_2025 = w_2025 / w_2025.sum()

        idx_2024 = np.where(~is_2025_day)[0]
        idx_2025 = np.where(is_2025_day)[0]

        drawn = np.empty(mask_pat.sum(), dtype=np.int32)
        n25 = int(choose_2025.sum())
        n24 = int((~choose_2025).sum())
        if n24 > 0:
            drawn[~choose_2025] = rng.choice(idx_2024, size=n24, p=w_2024)
        if n25 > 0:
            drawn[choose_2025] = rng.choice(idx_2025, size=n25, p=w_2025)
        day_indices[mask_pat] = drawn

    req_dates = all_dates[day_indices]
    is_row_2025 = np.asarray(req_dates.year == 2025)

    # Adjust TAT multiplier & pending prob for 2025 shifts
    eff_tat_mult = tat_mult_arr.copy()
    eff_tat_mult = np.where(is_row_2025 & digitized_2025, eff_tat_mult * 0.72, eff_tat_mult)
    eff_tat_mult = np.where(is_row_2025 & strained_2025, eff_tat_mult * 1.28, eff_tat_mult)

    eff_pending_prob = pending_prob_arr * pending_mult_arr
    eff_pending_prob = np.where(is_row_2025 & digitized_2025, eff_pending_prob * 0.75, eff_pending_prob)
    eff_pending_prob = np.where(is_row_2025 & strained_2025, eff_pending_prob * 1.32, eff_pending_prob)
    # Requests near reference date (Dec 2025) have higher likelihood of still being Open/Pending
    days_to_ref = np.asarray((pd.Timestamp("2025-12-31") - req_dates).days)
    near_end_boost = np.where(days_to_ref < sla_days_arr, 0.28, 0.0)
    eff_pending_prob = np.clip(eff_pending_prob + near_end_boost, 0.01, 0.65)

    # Determine canonical status
    # Split non-pending into Closed (~87% of remaining), Rejected (~8%), Cancelled (~5%)
    u_status = rng.random(n_base)
    p_pend = eff_pending_prob * 0.65
    p_open = eff_pending_prob * 0.35
    p_rej = (1.0 - eff_pending_prob) * 0.075
    p_canc = (1.0 - eff_pending_prob) * 0.045

    canonical_status = np.full(n_base, "Closed", dtype=object)
    canonical_status = np.where(u_status < p_pend, "Pending", canonical_status)
    canonical_status = np.where((u_status >= p_pend) & (u_status < p_pend + p_open), "Open", canonical_status)
    canonical_status = np.where(
        (u_status >= p_pend + p_open) & (u_status < p_pend + p_open + p_rej),
        "Rejected",
        canonical_status,
    )
    canonical_status = np.where(
        (u_status >= p_pend + p_open + p_rej) & (u_status < p_pend + p_open + p_rej + p_canc),
        "Cancelled",
        canonical_status,
    )

    # Right-skewed Lognormal Turnaround Time for resolved requests (Closed/Rejected/Cancelled)
    mean_tat = base_tat_arr * eff_tat_mult
    # Cancelled requests close quicker; Rejected take ~0.85x base
    mean_tat = np.where(canonical_status == "Cancelled", np.maximum(1.0, mean_tat * 0.45), mean_tat)
    mean_tat = np.where(canonical_status == "Rejected", np.maximum(1.0, mean_tat * 0.85), mean_tat)

    sigma = 0.65
    mu = np.log(np.maximum(mean_tat, 0.5)) - 0.5 * sigma ** 2
    tat_raw = np.round(rng.lognormal(mean=mu, sigma=sigma), 1)
    tat_raw = np.clip(tat_raw, 0.5, 240.0)

    # Add ~0.6% extreme backlog outliers (180 - 410 days) on Closed records
    has_closure = np.isin(canonical_status, ["Closed", "Rejected", "Cancelled"])
    outlier_mask = has_closure & (rng.random(n_base) < 0.006)
    tat_raw = np.where(outlier_mask, np.round(rng.uniform(180, 410, size=n_base), 1), tat_raw)

    # Closure dates: only for resolved requests; cap clean closure at 2025-12-31 or mark as still pending if exceeds
    tat_days_int = np.ceil(tat_raw).astype(np.int32)
    closure_dates = req_dates + pd.to_timedelta(np.where(has_closure, tat_days_int, 0), unit="D")
    closure_series = pd.Series(closure_dates)
    closure_series[~has_closure] = pd.NaT

    # If a closure_date overshoots 2025-12-31 naturally, keep realistic open/pending
    overshoot = has_closure & (closure_series > pd.Timestamp("2025-12-31"))
    canonical_status = np.where(overshoot, "Pending", canonical_status)
    closure_series[overshoot] = pd.NaT
    has_closure = np.isin(canonical_status, ["Closed", "Rejected", "Cancelled"])

    tat_clean = np.where(has_closure, tat_raw, np.nan)

    # SLA breached: for closed/rejected/cancelled -> tat > sla_days; for open/pending -> age > sla_days
    age_days = np.asarray((pd.Timestamp("2025-12-31") - req_dates).days, dtype=float)
    sla_breached = np.where(
        has_closure,
        (tat_clean > sla_days_arr).astype(float),
        (age_days > sla_days_arr).astype(float),
    )

    # Grievances: higher if SLA breached or service naturally contentious
    eff_griev_prob = grievance_prob_arr * np.where(sla_breached == 1.0, 2.35, 0.55)
    eff_griev_prob = np.clip(eff_griev_prob, 0.01, 0.72)
    grievance_flag = (rng.random(n_base) < eff_griev_prob).astype(np.int8)

    grievance_closed = np.full(n_base, np.nan)
    g_mask = grievance_flag == 1
    eff_gclose_prob = np.where(is_row_2025 & strained_2025, gclose_prob_arr * 0.85, gclose_prob_arr)
    eff_gclose_prob = np.where(is_row_2025 & digitized_2025, np.minimum(0.96, gclose_prob_arr * 1.08), eff_gclose_prob)
    grievance_closed[g_mask] = (rng.random(g_mask.sum()) < eff_gclose_prob[g_mask]).astype(float)

    # Application channels (varies by office tier and year)
    # Channels: Web Portal, Mobile App, CSC / Facilitation Center, Zonal Counter
    u_chan = rng.random(n_base)
    p_web = np.where(office_tier_arr == "01", 0.44, np.where(office_tier_arr == "02", 0.34, 0.24))
    p_web = np.where(is_row_2025 & digitized_2025, p_web + 0.12, p_web)
    p_app = np.where(office_tier_arr == "01", 0.26, np.where(office_tier_arr == "02", 0.22, 0.16))
    p_csc = 0.20
    # remainder is Zonal Counter
    channel_arr = np.where(
        u_chan < p_web,
        "Web Portal",
        np.where(
            u_chan < p_web + p_app,
            "Mobile App",
            np.where(u_chan < p_web + p_app + p_csc, "CSC / Facilitation Center", "Zonal Counter"),
        ),
    )

    # Anonymized citizen IDs (~260,000 distinct citizens returning across requests)
    citizen_nums = rng.integers(100_000, 360_000, size=n_base)
    citizen_ids = np.array([f"CIT-{c:06d}" for c in citizen_nums], dtype=object)

    # Request IDs
    req_ids = np.array([f"DMC-{2024 + int(d.year == 2025)}-{i:07d}" for i, d in enumerate(req_dates, start=1)], dtype=object)

    df = pd.DataFrame(
        {
            "request_id": req_ids,
            "citizen_id": citizen_ids,
            "service_type": service_type_arr,
            "department": department_arr,
            "office_code": office_code_arr,
            "district": district_arr,
            "request_date": req_dates.strftime("%Y-%m-%d"),
            "closure_date": closure_series.dt.strftime("%Y-%m-%d"),
            "turnaround_time": tat_clean,
            "service_status": canonical_status,
            "application_channel": channel_arr,
            "grievance_flag": grievance_flag,
            "grievance_closed": grievance_closed,
            "sla_days": sla_days_arr,
            "sla_breached": sla_breached,
            "service_priority": priority_arr,
            "service_value_weight": value_weight_arr,
        }
    )

    # ------------------------------------------------------------------
    # Inject realistic raw data quality issues (documented for Phase 1/2)
    # ------------------------------------------------------------------
    # 1. Legacy office codes in H1 2024 (before 2024-07-01)
    rev_legacy_map = {v: k for k, v in LEGACY_OFFICE_CODE_MAP.items()}
    is_h1_2024 = req_dates < pd.Timestamp("2024-07-01")
    for new_code, old_code in rev_legacy_map.items():
        mask_leg = is_h1_2024 & (df["office_code"].to_numpy() == new_code)
        df.loc[mask_leg, "office_code"] = old_code

    # 2. Inconsistent free-text status values
    status_noise_map = {
        "Closed": ["Closed", "closed", "COMPLETED", "Done", "Closed "],
        "Pending": ["Pending", "pendng", "In Progress", "Under Review", "PENDING"],
        "Open": ["Open", "OPEN ", "open", "Submitted"],
        "Rejected": ["Rejected", "REJECT", "rejected"],
        "Cancelled": ["Cancelled", "Canceled", "cancelled"],
    }
    noisy_status = df["service_status"].to_numpy().copy()
    for canon, variants in status_noise_map.items():
        m = noisy_status == canon
        if np.any(m):
            # 82% canonical, 18% noisy variants
            idx_m = np.where(m)[0]
            corrupt = rng.random(len(idx_m)) < 0.18
            if np.any(corrupt):
                chosen = rng.choice(variants[1:], size=int(corrupt.sum()))
                noisy_status[idx_m[corrupt]] = chosen
    # ~0.3% N/A or null status
    na_status_mask = rng.random(n_base) < 0.003
    noisy_status[na_status_mask] = rng.choice(["N/A", None], size=int(na_status_mask.sum()))
    df["service_status"] = noisy_status

    # 3. Corrupted "Closed" records with missing closure_date (~0.7% of Closed)
    closed_like = np.isin(df["service_status"].astype(str), ["Closed", "closed", "COMPLETED", "Done", "Closed "])
    corrupt_missing_close = closed_like & (rng.random(n_base) < 0.007)
    df.loc[corrupt_missing_close, "closure_date"] = None
    df.loc[corrupt_missing_close, "turnaround_time"] = np.nan

    # 4. Negative turnaround times / swapped date entry errors (~0.4% of resolved)
    valid_tat_idx = np.where(df["turnaround_time"].notna())[0]
    neg_idx = rng.choice(valid_tat_idx, size=int(len(valid_tat_idx) * 0.004), replace=False)
    neg_days = rng.integers(1, 15, size=len(neg_idx))
    df.loc[neg_idx, "turnaround_time"] = -neg_days.astype(float)
    neg_req = pd.to_datetime(df.loc[neg_idx, "request_date"])
    df.loc[neg_idx, "closure_date"] = (neg_req - pd.to_timedelta(neg_days, unit="D")).dt.strftime("%Y-%m-%d")

    # 5. Inconsistent district & channel casing/whitespace (~4%)
    dist_corrupt_idx = rng.choice(n_base, size=int(n_base * 0.04), replace=False)
    for idx_chunk, fn in zip(
        np.array_split(dist_corrupt_idx, 3),
        [str.lower, str.upper, lambda s: f" {s} "],
    ):
        df.loc[idx_chunk, "district"] = df.loc[idx_chunk, "district"].map(fn)

    chan_variants = {
        "Web Portal": ["web portal", "WEB", "Online Portal"],
        "Mobile App": ["mobile app", "App", "MOBILE"],
        "CSC / Facilitation Center": ["CSC", "csc", "Facilitation Center"],
        "Zonal Counter": ["Counter", "Walk-in", "zonal counter"],
    }
    chan_vals = df["application_channel"].to_numpy().copy()
    for canon, vars_list in chan_variants.items():
        m = chan_vals == canon
        idx_m = np.where(m)[0]
        corrupt = rng.random(len(idx_m)) < 0.06
        if np.any(corrupt):
            chan_vals[idx_m[corrupt]] = rng.choice(vars_list, size=int(corrupt.sum()))
    df["application_channel"] = chan_vals

    # 6. Mixed date formats in request_date (~1.2% DD/MM/YYYY) + ~0.15% invalid/missing/future dates
    fmt_idx = rng.choice(n_base, size=int(n_base * 0.012), replace=False)
    parsed_fmt = pd.to_datetime(df.loc[fmt_idx, "request_date"])
    df.loc[fmt_idx, "request_date"] = parsed_fmt.dt.strftime("%d/%m/%Y")

    inv_date_idx = rng.choice(n_base, size=int(n_base * 0.0015), replace=False)
    inv_split = np.array_split(inv_date_idx, 3)
    df.loc[inv_split[0], "request_date"] = None
    df.loc[inv_split[1], "request_date"] = "2026-06-15"  # future date outside study window
    df.loc[inv_split[2], "request_date"] = "invalid-date"

    # 7. Missing district / service_type in ~0.1% records
    miss_meta_idx = rng.choice(n_base, size=int(n_base * 0.001), replace=False)
    miss_half = len(miss_meta_idx) // 2
    df.loc[miss_meta_idx[:miss_half], "service_type"] = None
    df.loc[miss_meta_idx[miss_half:], "district"] = None

    # 8. Add ~1.5% duplicate records (n_dup) and shuffle deterministically
    dup_idx = rng.choice(n_base, size=n_dup, replace=False)
    df_dup = df.iloc[dup_idx].copy()
    df_full = pd.concat([df, df_dup], ignore_index=True)
    perm = rng.permutation(len(df_full))
    df_full = df_full.iloc[perm].reset_index(drop=True)

    # Save outputs if paths provided
    if raw_output_path:
        out_p = resolve_path(raw_output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df_full.to_parquet(out_p, index=False, compression="snappy")
        logger.info("Saved raw dataset (%d rows) to %s", len(df_full), out_p)

    if sample_csv_path:
        samp_p = resolve_path(sample_csv_path)
        samp_p.parent.mkdir(parents=True, exist_ok=True)
        df_full.head(5000).to_csv(samp_p, index=False)
        logger.info("Saved 5,000-row sample CSV to %s", samp_p)

    return df_full


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic citizen service requests dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    generate_synthetic_dataset(
        n_records=int(cfg["data"]["n_records"]),
        seed=int(cfg["project"]["random_seed"]),
        raw_output_path=cfg["data"]["raw_path"],
        sample_csv_path=cfg["data"]["raw_sample_csv_path"],
    )


if __name__ == "__main__":
    main()
