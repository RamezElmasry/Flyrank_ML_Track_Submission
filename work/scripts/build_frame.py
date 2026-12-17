"""
Shared frame builder for the FlyRank ML track — w03 contract, corrected and cached.

Three corrections over the inline versions used in w04 and w05, each traceable to a rule in
skills/flyrank/flyrank-data/SKILL.md:

  A. avg_position uses only days whose recorded position is a reachable rank (>= 1).
     The skill states that a position of 0 means "no data", not rank zero. Measured on the
     March 2026 partition, 3,611,061 day-rows carry impressions and of those 163,189 (4.5%)
     record a position of exactly 0 while a further 101,548 (2.8%) record a value strictly
     between 0 and 1, down to 0.000311. A real Search Console daily average position cannot
     be below 1.0, so the sub-1 values are not jittered top rankings - the deflation already
     happened inside the daily column, where a day with only partial position coverage
     divides a partial gsc_sum_position by a complete gsc_impressions.

     Filtering only the exact zeros is therefore not enough: it moved the page-level count
     of sub-1 averages from 482 to 454. Both groups are excluded here, 7.3% of day-rows in
     all. A page with no usable position day gets NaN and lands in the 'no_data' tier
     rather than being swept into top_3 by a deflated mean.

  B. Clients whose history does not cover the feature window are dropped.
     "History depth differs wildly per client - check dim_clients.gsc_data_start before
     defining any time window; prefer per-client windows over one global calendar window."
     Clients with an unknown start date are KEPT and flagged, never silently dropped.

  C. The result is cached to work/outputs/ and the warehouse is scanned once.
     "Run the full scan ONCE when the query is final and cache the result... Repeated full
     scans hit HTTP 429 rate limits."

Usage, from a notebook:

    from build_frame import build_frame
    df = build_frame()                       # cached after the first call
    df = build_frame(force_refresh=True)     # re-scan the warehouse

Every column is measured on or before the last day of the feature window, except
`impressions_<outcome>` and `declined`, which are the outcome and must never be features.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

REL = "hf://datasets/FlyRank/internship-warehouse"


# --------------------------------------------------------------------------- helpers
def position_tier(p) -> str:
    """Tier from an impression-weighted mean position. NaN means no position data at all."""
    if pd.isna(p) or p <= 0:
        return "no_data"
    if p <= 3:
        return "top_3"
    if p <= 10:
        return "page_1"
    if p <= 20:
        return "striking"
    if p <= 50:
        return "page_3_5"
    return "deep"


def default_cache_dir() -> Path:
    here = Path.cwd()
    return (here.parent / "outputs") if here.name == "notebooks" else (here / "work" / "outputs")


def cache_name(feature_month, outcome_month, min_impressions,
               require_full_client_history, min_days_visible) -> str:
    """Parameters go in the filename, so changing one cannot silently reuse a stale frame."""
    parts = [f"frame_{feature_month}_{outcome_month}", f"imp{min_impressions}"]
    parts.append("clientfull" if require_full_client_history else "clientall")
    if min_days_visible:
        parts.append(f"days{min_days_visible}")
    return "_".join(parts) + ".parquet"


def _hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        from google.colab import userdata
        for key in ("HF_TOKEN", "HF_Token", "hf_token"):
            try:
                token = userdata.get(key)
            except Exception:
                token = None
            if token:
                break
    if not token:
        raise RuntimeError(
            "No Hugging Face token. Add a Colab secret named HF_TOKEN (plain Read type) "
            "and enable notebook access, or set the HF_TOKEN environment variable. "
            "Never paste a token into a cell - the repo is public."
        )
    return token


# ----------------------------------------------------------------------------- build
def build_frame(feature_month: str = "2026-03",
                outcome_month: str = "2026-04",
                min_impressions: int = 500,
                require_full_client_history: bool = True,
                min_days_visible: int | None = None,
                cache_dir: Path | None = None,
                force_refresh: bool = False,
                verbose: bool = True) -> pd.DataFrame:
    """
    One row per content item per client, features from `feature_month`, outcome from
    `outcome_month`. See the module docstring for the three corrections applied.

    min_days_visible: optional page-level floor on days with impressions in the feature
        window. Left at None by default so nothing is dropped without being asked for.
        Set it when the label is a ratio against the feature window: a page visible for
        only part of that window has an understated baseline and so can almost never be
        marked as declining. Measured on the March 2026 frame, decline rate ran 0.043 for
        pages visible 1-7 days against 0.530 for those visible 29-31 - a 12x range driven
        by window completeness rather than by anything about the page.
    """
    import duckdb

    cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / cache_name(feature_month, outcome_month, min_impressions,
                                        require_full_client_history, min_days_visible)

    if cache_path.exists() and not force_refresh:
        df = pd.read_parquet(cache_path)
        if verbose:
            print(f"loaded cached frame: {cache_path}")
            print(f"  {len(df):,} pages   {df['client_hash_id'].nunique()} clients   "
                  f"base rate {df['declined'].mean():.3f}")
            print("  (pass force_refresh=True to re-scan the warehouse)")
        return df

    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{_hf_token()}')")

    FEAT = f"read_parquet('{REL}/fact_content_daily_performance/month={feature_month}/*.parquet')"
    OUT = f"read_parquet('{REL}/fact_content_daily_performance/month={outcome_month}/*.parquet')"
    CLIENTS = f"read_parquet('{REL}/dim_clients.parquet')"
    CONTENT = f"read_parquet('{REL}/dim_content.parquet')"
    window_start = f"{feature_month}-01"

    # --- verification the skill asks for at the start of any session ------------------
    probe = con.sql(f"""
        SELECT COUNT(*) AS rows, MIN(report_date) AS first_date, MAX(report_date) AS last_date,
               COUNT(DISTINCT report_date) AS days, COUNT(DISTINCT client_hash_id) AS clients
        FROM {FEAT}
    """).df()
    dupes = con.sql(f"""
        SELECT 1 FROM {FEAT} GROUP BY report_date, client_hash_id, content_hash_id
        HAVING COUNT(*) > 1 LIMIT 1
    """).df()
    identity = con.sql(f"""
        SELECT COUNT(*) AS day_rows,
               COUNT(*) FILTER (
                   WHERE ABS(gsc_sum_position - gsc_avg_position * gsc_impressions)
                         <= 0.01 * GREATEST(gsc_sum_position, 1)) AS sum_equals_avg_times_impr
        FROM {FEAT}
        WHERE gsc_impressions > 0 AND gsc_avg_position >= 1
    """).df()

    if verbose:
        print(f"feature partition month={feature_month}")
        print(probe.to_string(index=False))
        print(f"grain probe (expect 0 duplicate groups): {len(dupes)}")
        held = int(identity["sum_equals_avg_times_impr"][0])
        total = int(identity["day_rows"][0])
        print(f"identity gsc_sum_position == gsc_avg_position * gsc_impressions: "
              f"{held:,} of {total:,} day-rows ({held / max(total, 1):.1%})")
        if held < total:
            print("  -> the two columns are not the same quantity, which is why "
                  "avg_position_feat is built by weighting gsc_avg_position.")
    assert len(dupes) == 0, "grain is not one row per date x client x content"

    # --- B: which clients may enter the window ---------------------------------------
    client_rules = con.sql(f"""
        SELECT client_hash_id,
               gsc_data_start,
               gsc_data_start IS NULL                          AS history_unknown,
               gsc_data_start <= DATE '{window_start}'         AS covers_window
        FROM {CLIENTS}
    """).df()
    usable = client_rules[client_rules["covers_window"].fillna(False)
                          | client_rules["history_unknown"]]
    if verbose:
        n_drop = len(client_rules) - len(usable)
        print(f"\nclient history filter (require_full_client_history={require_full_client_history})")
        print(f"  clients in dim_clients: {len(client_rules)}")
        print(f"  start on/before {window_start}: {int(client_rules['covers_window'].fillna(False).sum())}")
        print(f"  start after {window_start} (dropped if filtering): "
              f"{int((client_rules['covers_window'] == False).sum())}")
        print(f"  unknown start date (kept, flagged): {int(client_rules['history_unknown'].sum())}")

    keep_ids = set(usable["client_hash_id"])
    unknown_ids = set(client_rules.loc[client_rules["history_unknown"], "client_hash_id"])

    # --- A: features, with the position fix -------------------------------------------
    features = con.sql(f"""
        SELECT client_hash_id,
               content_hash_id,
               SUM(gsc_impressions)                                       AS impressions_feat,
               SUM(gsc_clicks)                                            AS clicks_feat,
               100.0 * SUM(gsc_clicks) / NULLIF(SUM(gsc_impressions), 0)  AS ctr_feat,
               -- CORRECTION A: only days whose recorded position is a reachable rank.
               -- 0 means "no data"; 0 < p < 1 means the daily value is already deflated.
               -- The weighted mean is built from gsc_avg_position, NOT from
               -- gsc_sum_position / gsc_impressions. Those two do not satisfy the identity
               -- sum = avg * impressions in this release, so dividing the summed column by
               -- impressions can land below 1 even after every kept day is >= 1. Weighting
               -- the daily averages makes the page average a true mean of values >= 1, so
               -- it cannot come out below 1. The identity is measured below.
               SUM(gsc_avg_position * gsc_impressions) FILTER (WHERE gsc_avg_position >= 1)
                 / NULLIF(SUM(gsc_impressions) FILTER (WHERE gsc_avg_position >= 1), 0)
                                                                          AS avg_position_feat,
               COUNT(*) FILTER (WHERE gsc_impressions > 0)                AS days_with_impressions_feat,
               COUNT(*) FILTER (WHERE gsc_impressions > 0
                                  AND gsc_avg_position >= 1)              AS days_with_position_feat
        FROM {FEAT}
        GROUP BY 1, 2
        HAVING SUM(gsc_impressions) >= {min_impressions}
    """).df()

    outcome = con.sql(f"""
        SELECT client_hash_id, content_hash_id, SUM(gsc_impressions) AS impressions_out
        FROM {OUT}
        GROUP BY 1, 2
    """).df()

    content = con.sql(f"""
        SELECT content_hash_id, content_type, content_created_date
        FROM {CONTENT}
    """).df()

    df = (features
          .merge(outcome, on=["client_hash_id", "content_hash_id"], how="inner")
          .merge(content, on="content_hash_id", how="left"))

    n_before = len(df)
    if require_full_client_history:
        df = df[df["client_hash_id"].isin(keep_ids)].copy()
    df["client_history_unknown"] = df["client_hash_id"].isin(unknown_ids).astype(int)

    # --- outcome and derived columns ---------------------------------------------------
    df["declined"] = (df["impressions_out"] < 0.8 * df["impressions_feat"]).astype(int)
    df["position_tier"] = df["avg_position_feat"].apply(position_tier)
    df["position_coverage"] = (df["days_with_position_feat"]
                               / df["days_with_impressions_feat"].replace(0, np.nan))

    n_days_dropped = 0
    if min_days_visible:
        n_days_dropped = int((df["days_with_impressions_feat"] < min_days_visible).sum())
        df = df[df["days_with_impressions_feat"] >= min_days_visible].copy()

    df = df.reset_index(drop=True)

    # --- the frozen w04 baseline, so the comparison still reproduces --------------------
    df["tier_median_ctr_full"] = df.groupby("position_tier")["ctr_feat"].transform("median")
    df["low_ctr"] = (df["ctr_feat"] < df["tier_median_ctr_full"]).astype(int)
    df["striking"] = ((df["avg_position_feat"] > 10) & (df["avg_position_feat"] <= 20)).astype(int)
    df["baseline_score"] = (2 * df["low_ctr"] + 1 * df["striking"]) * np.log1p(df["impressions_feat"])

    df.to_parquet(cache_path, index=False)

    if verbose:
        print(f"\nframe built: {len(df):,} pages, {df['client_hash_id'].nunique()} clients, "
              f"base rate {df['declined'].mean():.3f}")
        if require_full_client_history:
            print(f"  dropped by the client history filter: {n_before - len(df) - n_days_dropped:,} pages")
        if min_days_visible:
            print(f"  dropped by min_days_visible={min_days_visible}: {n_days_dropped:,} pages")
        unusable = int(df["avg_position_feat"].isna().sum())
        print(f"  pages with no usable position data (tier 'no_data'): {unusable:,}")
        print(f"  pages with avg_position < 1 (must be 0 by construction): "
              f"{int((df['avg_position_feat'] < 1).sum()):,}")
        print(f"\ncached to {cache_path}")

    # An invariant, not a hope: the page average is a mean of daily values that are all
    # >= 1, so it cannot be smaller than 1. If this fires, the aggregation is wrong.
    assert int((df["avg_position_feat"] < 1).sum()) == 0, (
        "avg_position_feat below 1 after correction A - a weighted mean cannot fall below "
        "the smallest value that went into it. Check the aggregation.")

    return df


if __name__ == "__main__":
    build_frame()
