"""Rebuild the locomotion eval summaries from the committed per-episode CSVs.

Earlier versions of eval_locomotion.py / sim2sim.py wrote an error of 0.0 for
episodes that fell before the 1 s settle window ended (no error samples), and
those zeros were averaged into the mean errors. This script marks such
episodes (fall_step <= settle steps) as NaN in the CSVs and recomputes the
JSON summaries with the current summarize(), without re-running any policy.

  python -m scripts.resummarize_eval
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.eval_locomotion import summarize

DT = 0.02
STEPS = 500
SETTLE = int(1.0 / DT)


def load(path: Path):
    rows = []
    for r in csv.DictReader(path.open()):
        fell = r["fell"] == "True"
        fs = int(r["fall_step"])
        measured = not (fell and fs <= SETTLE)
        rows.append({"episode": int(r["episode"]), "cmd_vx": float(r["cmd_vx"]), "cmd_vy": float(r["cmd_vy"]),
                     "cmd_yaw": float(r["cmd_yaw"]), "fell": fell, "fall_step": fs,
                     "lin_vel_err_mps": float(r["lin_vel_err_mps"]) if measured else float("nan"),
                     "yaw_rate_err_radps": float(r["yaw_rate_err_radps"]) if measured else float("nan")})
    return rows


def write(path: Path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    loc = Path("results/locomotion")
    for js in sorted(loc.glob("eval_*.json")):
        pol = js.stem.replace("eval_", "")
        old = json.loads(js.read_text())
        new = {}
        for cond in ("nominal", "perturbed"):
            p = loc / f"eval_{pol}_{cond}.csv"
            rows = load(p)
            write(p, rows)
            new[cond] = summarize(rows, STEPS, DT)
        new["policy"] = old["policy"]
        new["seed"] = old["seed"]
        js.write_text(json.dumps(new, indent=2))
        print(pol, json.dumps(new))


if __name__ == "__main__":
    main()
