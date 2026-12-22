"""Reproducible offline CLI entrypoint for THE FIRELINE: BLACKOUT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fireline_blackout.core.config import load_config
from fireline_blackout.evaluation.benchmark import run_full_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="THE FIRELINE: BLACKOUT — Offline Pipeline CLI")
    parser.add_argument("--config", default="configs/blackout_config.yaml", help="Path to YAML config")
    parser.add_argument("--root", default=".", help="Workspace root directory")
    parser.add_argument("command", choices=["run-all", "build-pdfs"], nargs="?", default="run-all")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, root_dir=Path(args.root))
    if args.command == "run-all":
        res = run_full_pipeline(cfg)
        print(json.dumps({
            "status": "OK",
            "runtime_s": res["runtime_s"],
            "top_method": res["leaderboard"][0],
            "wind_ablation": res["wind_ablation"],
            "daid_loco": res["loco_report"],
            "blind_checkpoints": len(res["blind_summaries"]),
            "containment_summary": res["containment_summary"],
        }, indent=2))
        return 0

    if args.command == "build-pdfs":
        from fireline_blackout.reports.pdf_builder import build_all_pdfs
        paths = build_all_pdfs(cfg)
        print(json.dumps({"status": "OK", "pdfs": [str(p) for p in paths]}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
