"""Aggregate metrics across multiple sampling-rate experiment runs."""

from pathlib import Path
from typing import Dict, List

import pandas as pd


def save_cross_sampling_rate_summary(
    base_output_dir: Path,
    rate_results: Dict[int, List[dict]],
) -> Path:
    """
    Combine per-rate model summaries into one CSV.

    rate_results: {hz: [summary_row, ...]} from model comparison runs.
    """
    rows = []
    for hz in sorted(rate_results.keys()):
        for row in rate_results[hz]:
            rows.append({"sampling_rate_hz": hz, **row})

    base_output_dir = Path(base_output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    out_path = base_output_dir / "all_sampling_rates_metrics.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path
