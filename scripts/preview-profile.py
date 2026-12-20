"""Summarize anonymous Preview timing records without displaying the rest of the log."""

import argparse
import json
import math
from collections import deque
from pathlib import Path
from statistics import median

COLUMNS = {
    "total_ms": "Total", "speech_to_route_ms": "Speech to route", "first_tool_ms": "First tool",
    "first_input_ms": "First screen input", "classify_ms": "Classifier", "launch_ms": "App or URL launch",
    "ready_ms": "Window ready", "observe_ms": "Observation", "scan_ms": "Background scans",
    "decide_ms": "Local decisions", "predict_ms": "Prediction", "verify_ms": "Target checks",
    "input_ms": "Input handlers", "tool_ms": "All tools", "model_ms": "Planner model",
}


def profiles(lines, source):
    for line in lines:
        _, sep, payload = line.partition("[preview-profile] ")
        if not sep:
            continue
        try:
            row = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get("source") not in ("typed", "voice"):
            continue
        if source and row["source"] != source:
            continue
        safe = {k: v for k, v in row.items() if type(v) in (float, int) and 0 <= v <= 1e9}
        if "total_ms" in safe:
            yield safe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--last", type=int, default=20)
    p.add_argument("--source", choices=("typed", "voice"))
    p.add_argument("--log", type=Path, default=Path.home() / ".neo/logs/core.log")
    opts = p.parse_args()
    if not 1 <= opts.last <= 10000:
        p.error("--last must be between 1 and 10000")
    try:
        with opts.log.open(errors="replace") as lines:
            rows = deque(profiles(lines, opts.source), maxlen=opts.last)
    except OSError as e:
        p.error(f"Cannot read the local log ({e.strerror})")
    if not rows:
        print("No matching profiles in this log.")
        return
    print(f"Last {len(rows)} requests. Times in ms. Phases overlap.")
    print(f"{'Measurement':22} {'count':>6} {'median':>9} {'p95':>9} {'last':>9}")
    for key, name in COLUMNS.items():
        vals = sorted(row[key] for row in rows if key in row)
        if vals:
            last = f"{rows[-1][key]:.1f}" if key in rows[-1] else "—"
            p95 = vals[math.ceil(.95 * len(vals)) - 1]
            print(f"{name:22} {len(vals):6} {median(vals):9.1f} {p95:9.1f} {last:>9}")

    def count(key):
        return sum(r.get(key, 0) for r in rows)

    print(f"{count('model_n')} model attempts, {count('local_steps')} local steps, "
          f"{count('hits')} predictions used, {count('misses')} discarded, "
          f"{count('recovered')} rejected targets recovered.")


if __name__ == "__main__":
    main()
