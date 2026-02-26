#!/usr/bin/env python3
"""
Compare evaluation results across all over-sampling GRPO experiments.

Reads eval_summary.tsv files produced by eval_checkpoints.sh and generates:
  1) Per-step comparison table (all strategies at each training step)
  2) Per-time comparison table (all strategies at each timed checkpoint)
  3) Best-performance summary

Usage:
    python3 compare_results.py [--base-dir /var/tmp/verl_checkpoints] [--output-dir ./comparison_output]
"""

import argparse
import os
import re
import csv
import json
from collections import defaultdict
from pathlib import Path


EXPERIMENTS = [
    "baseline",
    "max_reward",
    "min_reward",
    "random",
    "diverse_reward",
    "low_ppl",
    "high_ppl",
]

EXPERIMENT_LABELS = {
    "baseline": "Standard GRPO (no over-sampling)",
    "max_reward": "Over-sample ×2 → max_reward",
    "min_reward": "Over-sample ×2 → min_reward",
    "random": "Over-sample ×2 → random",
    "diverse_reward": "Over-sample ×2 → diverse_reward",
    "low_ppl": "Over-sample ×2 → low_ppl",
    "high_ppl": "Over-sample ×2 → high_ppl",
}


def parse_metrics_str(metrics_str: str) -> dict:
    """Parse a metrics string like 'val-core/acc 0.56; val-core/reward 1.2;' into dict."""
    result = {}
    if not metrics_str or metrics_str.strip() == "N/A":
        return result
    # Try key-value pairs separated by semicolons or spaces
    parts = re.findall(r'([\w\-/]+)\s+([\d.eE+\-]+)', metrics_str)
    for key, val in parts:
        try:
            result[key] = float(val)
        except ValueError:
            result[key] = val
    return result


def read_eval_summary(tsv_path: str) -> list:
    """Read an eval_summary.tsv and return list of dicts."""
    rows = []
    if not os.path.isfile(tsv_path):
        return rows
    with open(tsv_path, "r") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            step = int(row.get("step", 0)) if row.get("step", "").isdigit() else 0
            timestamp = row.get("timestamp", "N/A")
            metrics = parse_metrics_str(row.get("metrics_json", ""))
            rows.append({
                "checkpoint": row.get("checkpoint", ""),
                "step": step,
                "timestamp": timestamp,
                "metrics": metrics,
            })
    return rows


def format_table(headers: list, rows: list, col_widths: list = None) -> str:
    """Format a pretty ASCII table."""
    if not col_widths:
        col_widths = []
        for i, h in enumerate(headers):
            max_w = len(str(h))
            for row in rows:
                val = row[i] if i < len(row) else ""
                max_w = max(max_w, len(str(val)))
            col_widths.append(min(max_w + 2, 30))

    lines = []
    sep = "+" + "+".join("-" * w for w in col_widths) + "+"
    lines.append(sep)

    # Header
    header_line = "|"
    for i, h in enumerate(headers):
        header_line += str(h).center(col_widths[i]) + "|"
    lines.append(header_line)
    lines.append(sep)

    # Rows
    for row in rows:
        row_line = "|"
        for i in range(len(headers)):
            val = row[i] if i < len(row) else ""
            row_line += str(val).center(col_widths[i]) + "|"
        lines.append(row_line)
    lines.append(sep)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare over-sampling GRPO experiments")
    parser.add_argument("--base-dir", default="/var/tmp/verl_checkpoints",
                        help="Base directory containing experiment subdirs")
    parser.add_argument("--output-dir", default="/var/tmp/verl_checkpoints/comparison",
                        help="Where to write comparison results")
    parser.add_argument("--metric", default=None,
                        help="Primary metric key to compare (auto-detected if not set)")
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Collect step-based results ----------------------------------------
    step_data = {}   # exp_name -> list of {step, metrics}
    timed_data = {}  # exp_name -> list of {step, timestamp, metrics}

    for exp in EXPERIMENTS:
        step_tsv = base_dir / exp / "eval_step" / "eval_summary.tsv"
        timed_tsv = base_dir / exp / "eval_timed" / "eval_summary.tsv"

        step_rows = read_eval_summary(str(step_tsv))
        timed_rows = read_eval_summary(str(timed_tsv))

        if step_rows:
            step_data[exp] = step_rows
        if timed_rows:
            timed_data[exp] = timed_rows

    if not step_data and not timed_data:
        print("No evaluation results found. Run eval_all_experiments.sh first.")
        return

    # ---- Auto-detect primary metric ----------------------------------------
    primary_metric = args.metric
    if not primary_metric:
        # Collect all metric keys
        all_keys = set()
        for rows in list(step_data.values()) + list(timed_data.values()):
            for r in rows:
                all_keys.update(r["metrics"].keys())
        # Prefer accuracy-like keys
        for candidate in ["val/acc", "val-core/acc", "val/accuracy", "val-core/reward_mean",
                          "val/reward", "val-core/score"]:
            if candidate in all_keys:
                primary_metric = candidate
                break
        if not primary_metric and all_keys:
            primary_metric = sorted(all_keys)[0]

    print(f"\n{'='*70}")
    print(f" Over-sampling GRPO Experiment Comparison")
    print(f" Primary metric: {primary_metric or 'N/A'}")
    print(f"{'='*70}\n")

    # ==== STEP-BASED COMPARISON =============================================
    if step_data:
        print("=" * 70)
        print(" STEP-BASED COMPARISON")
        print("=" * 70)

        # Gather all unique steps
        all_steps = sorted(set(
            r["step"] for rows in step_data.values() for r in rows
        ))

        # Build comparison table: step × experiment
        available_exps = [e for e in EXPERIMENTS if e in step_data]
        headers = ["Step"] + available_exps
        table_rows = []

        for step in all_steps:
            row = [str(step)]
            for exp in available_exps:
                val = "—"
                for r in step_data[exp]:
                    if r["step"] == step and primary_metric and primary_metric in r["metrics"]:
                        val = f"{r['metrics'][primary_metric]:.4f}"
                        break
                row.append(val)
            table_rows.append(row)

        print(f"\nMetric: {primary_metric}\n")
        print(format_table(headers, table_rows))

        # Best step for each experiment
        print(f"\nBest {primary_metric} per experiment (step-based):")
        best_overall = ("", 0, -float("inf"))
        for exp in available_exps:
            best_val = -float("inf")
            best_step = 0
            for r in step_data[exp]:
                if primary_metric and primary_metric in r["metrics"]:
                    v = r["metrics"][primary_metric]
                    if v > best_val:
                        best_val = v
                        best_step = r["step"]
            label = EXPERIMENT_LABELS.get(exp, exp)
            if best_val > -float("inf"):
                print(f"  {label:45s}  →  {best_val:.4f}  (step {best_step})")
                if best_val > best_overall[2]:
                    best_overall = (exp, best_step, best_val)
            else:
                print(f"  {label:45s}  →  N/A")

        if best_overall[2] > -float("inf"):
            label = EXPERIMENT_LABELS.get(best_overall[0], best_overall[0])
            print(f"\n  ★ Overall best: {label} = {best_overall[2]:.4f} at step {best_overall[1]}")

        # Save to CSV
        csv_path = output_dir / "step_comparison.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(table_rows)
        print(f"\n  Saved: {csv_path}")

    # ==== TIMED COMPARISON ==================================================
    if timed_data:
        print(f"\n{'='*70}")
        print(" TIME-BASED COMPARISON")
        print("=" * 70)

        available_exps = [e for e in EXPERIMENTS if e in timed_data]

        # For time-based, we align by sequence index (1st timed ckpt, 2nd, etc.)
        max_count = max(len(timed_data[e]) for e in available_exps)

        headers = ["Index", "Timestamp"] + available_exps
        table_rows = []

        for idx in range(max_count):
            row_data = [str(idx + 1)]
            # Use timestamp from first available experiment
            ts = "—"
            for exp in available_exps:
                if idx < len(timed_data[exp]):
                    ts = timed_data[exp][idx].get("timestamp", "—")
                    break
            row_data.append(ts)

            for exp in available_exps:
                val = "—"
                if idx < len(timed_data[exp]):
                    r = timed_data[exp][idx]
                    if primary_metric and primary_metric in r["metrics"]:
                        val = f"{r['metrics'][primary_metric]:.4f}"
                row_data.append(val)
            table_rows.append(row_data)

        print(f"\nMetric: {primary_metric}\n")
        print(format_table(headers, table_rows))

        # Best timed checkpoint per experiment
        print(f"\nBest {primary_metric} per experiment (time-based):")
        for exp in available_exps:
            best_val = -float("inf")
            best_ts = "—"
            for r in timed_data[exp]:
                if primary_metric and primary_metric in r["metrics"]:
                    v = r["metrics"][primary_metric]
                    if v > best_val:
                        best_val = v
                        best_ts = r.get("timestamp", "—")
            label = EXPERIMENT_LABELS.get(exp, exp)
            if best_val > -float("inf"):
                print(f"  {label:45s}  →  {best_val:.4f}  (time {best_ts})")
            else:
                print(f"  {label:45s}  →  N/A")

        csv_path = output_dir / "timed_comparison.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(table_rows)
        print(f"\n  Saved: {csv_path}")

    # ==== FULL METRICS DUMP (JSON) ==========================================
    full_report = {
        "primary_metric": primary_metric,
        "step_based": {
            exp: [{"step": r["step"], "metrics": r["metrics"]} for r in rows]
            for exp, rows in step_data.items()
        },
        "timed": {
            exp: [{"step": r["step"], "timestamp": r["timestamp"], "metrics": r["metrics"]}
                  for r in rows]
            for exp, rows in timed_data.items()
        },
    }
    json_path = output_dir / "full_report.json"
    with open(json_path, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"\n  Full report saved: {json_path}")

    print(f"\n{'='*70}")
    print(" Comparison complete!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
