"""3.1 Coverage: which source has data on which day / hour.

Uses the Step-2 hourly counts (reports/audit/hourly_counts_<source>.csv), so it is instant.

Outputs
  reports/audit/coverage_day_source.csv   day x source event counts (0 = missing)
  reports/audit/coverage_gaps.csv         zero-event hours inside days a source covers
  reports/audit/coverage.json             summary (missing days, all-4 days, gap counts)
  reports/figures/audit/coverage_heatmap.png, coverage_hourly.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.audit_utils import (ALL_SOURCES, AUDIT_DIR, EVENT_SOURCES, N_DAYS, hourly_counts,  # noqa: E402
                                  plt_setup, save_csv, save_json, savefig, should_skip)

OUT_MATRIX = AUDIT_DIR / "coverage_day_source.csv"
OUT_GAPS = AUDIT_DIR / "coverage_gaps.csv"
OUT_JSON = AUDIT_DIR / "coverage.json"


def hourly_full(source: str) -> np.ndarray:
    """Events per hour as a dense array of length N_DAYS*24."""
    h = hourly_counts(source)
    arr = np.zeros(N_DAYS * 24, dtype=np.int64)
    hrs = h["hour"].to_numpy()
    keep = hrs < arr.size
    arr[hrs[keep]] = h["events"].to_numpy()[keep]
    return arr


def main(force: bool = False) -> None:
    if should_skip([OUT_MATRIX, OUT_GAPS, OUT_JSON], force, "coverage"):
        return
    hourly = {s: hourly_full(s) for s in ALL_SOURCES}
    daily = {s: hourly[s].reshape(N_DAYS, 24).sum(axis=1) for s in ALL_SOURCES}

    matrix = pl.DataFrame({"day": np.arange(N_DAYS), **{s: daily[s] for s in ALL_SOURCES}})
    save_csv(matrix, OUT_MATRIX)

    all4 = [int(d) for d in range(N_DAYS) if all(daily[s][d] > 0 for s in EVENT_SOURCES)]
    missing = {s: [int(d) for d in range(N_DAYS) if daily[s][d] == 0] for s in EVENT_SOURCES}

    # zero-event hours inside days the source covers
    gap_rows = []
    for s in EVENT_SOURCES:
        for d in range(N_DAYS):
            if daily[s][d] == 0:
                continue
            for hh in range(24):
                h = d * 24 + hh
                if hourly[s][h] == 0:
                    gap_rows.append((s, d, hh, h))
    gaps = pl.DataFrame(gap_rows, schema={"source": pl.String, "day": pl.Int64, "hour_of_day": pl.Int64, "hour": pl.Int64}, orient="row")
    save_csv(gaps, OUT_GAPS)

    rt_hours = np.nonzero(hourly["redteam"])[0]
    summary = {
        "n_days": N_DAYS,
        "days_with_data": {s: int((daily[s] > 0).sum()) for s in ALL_SOURCES},
        "missing_days": missing,
        "first_day": {s: int(np.nonzero(daily[s])[0].min()) for s in ALL_SOURCES},
        "last_day": {s: int(np.nonzero(daily[s])[0].max()) for s in ALL_SOURCES},
        "days_all4_sources": all4,
        "n_days_all4_sources": len(all4),
        "zero_hours_inside_covered_days": {s: int((gaps["source"] == s).sum()) for s in EVENT_SOURCES},
        "events_total": {s: int(hourly[s].sum()) for s in ALL_SOURCES},
        "events_per_day_median": {s: float(np.median(daily[s][daily[s] > 0])) for s in EVENT_SOURCES},
        "events_per_hour_median_nonzero": {s: float(np.median(hourly[s][hourly[s] > 0])) for s in EVENT_SOURCES},
        "redteam_hours": [int(h) for h in rt_hours],
        "redteam_first_hour": int(rt_hours.min()),
        "redteam_last_hour": int(rt_hours.max()),
    }
    # weekly pattern: mean auth events by day-of-week index (day % 7) and hour-of-day
    for s in EVENT_SOURCES:
        hod = hourly[s].reshape(N_DAYS, 24)
        cov = daily[s] > 0
        summary.setdefault("hour_of_day_profile", {})[s] = hod[cov].mean(axis=0).round(1).tolist()
        summary.setdefault("day_mod7_profile", {})[s] = [
            float(daily[s][[d for d in range(N_DAYS) if d % 7 == k and cov[d]]].mean()) for k in range(7)]
    save_json(summary, OUT_JSON)

    # ------------------------------------------------------------------ figures
    plt = plt_setup()
    from matplotlib.colors import LogNorm
    mat = np.stack([daily[s] for s in ALL_SOURCES], axis=1).astype(float)
    fig, ax = plt.subplots(figsize=(7, 10))
    masked = np.ma.masked_where(mat == 0, mat)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#d62728")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, norm=LogNorm(vmin=1, vmax=mat.max()))
    ax.set_xticks(range(len(ALL_SOURCES)), ALL_SOURCES)
    ax.set_yticks(range(0, N_DAYS, 2))
    ax.set_ylabel("day (time // 86400)")
    ax.set_title("Events per day and source (red = no data)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="events per day (log scale)")
    savefig(fig, "coverage_heatmap.png")

    fig, axes = plt.subplots(len(EVENT_SOURCES), 1, figsize=(14, 10), sharex=True)
    x = np.arange(N_DAYS * 24) / 24.0
    for ax, s in zip(axes, EVENT_SOURCES):
        ax.plot(x, np.where(hourly[s] > 0, hourly[s], np.nan), lw=0.6)
        for h in rt_hours:
            ax.axvline(h / 24.0, color="red", alpha=0.35, lw=0.6)
        ax.set_yscale("log")
        ax.set_ylabel(f"{s}\nevents / hour")
    axes[0].set_title("Events per hour per source (log scale); red lines = hours with red-team events")
    axes[-1].set_xlabel("time (days)")
    axes[-1].set_xlim(0, N_DAYS)
    savefig(fig, "coverage_hourly.png")
    print(f"[coverage] all-4 days: {len(all4)}; missing: {missing}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
