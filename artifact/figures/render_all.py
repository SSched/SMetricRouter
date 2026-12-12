#!/usr/bin/env python3
"""Render the paper's 25 data figures from CSV/NPZ inputs.

By default reads the bundled paper data in ``artifact/figures/data/`` and writes
PDF and PNG files into ``artifact/figures/out/``. Pass ``--data-dir`` to render
from freshly exported run data (see ``export_runs.py``).

Examples:
    python3 artifact/figures/render_all.py --list
    python3 artifact/figures/render_all.py
    python3 artifact/figures/render_all.py fig14 fig15 fig25
    python3 artifact/figures/render_all.py --group eval --formats pdf
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
DEFAULT_DATA = ROOT / "data"
DEFAULT_OUT = ROOT / "out"

# (figure_id, group, script_filename, paper_description)
FIGURES: list[tuple[str, str, str, str]] = [
    ("fig05", "workload", "kvcache-reuse-breakdown.py",
     "Sec. 3.1: KV$ reuse ratio and source breakdown (Traces 1 & 2)"),
    ("fig06", "workload", "kvcache-reuse-time-cdf-two-traces.py",
     "Sec. 3.1: KV$ reuse-time CDF (Traces 1 & 2)"),
    ("fig07", "workload", "workload-req-trigger-breakdown-side-by-side.py",
     "Sec. 3.1: Request trigger breakdown (Traces 1 & 2)"),
    ("fig08", "workload", "workload-session-skewness-two-traces.py",
     "Sec. 3.2: Session token-usage skewness (Traces 1 & 2)"),
    ("fig09", "workload", "workload-token-imbalance-cdf-two-traces.py",
     "Sec. 3.2: Per-window token load imbalance under LB dispatch"),
    ("fig11", "motivation", "motivation-existing-schedulers.py",
     "Sec. 4.1: Existing schedulers across global-tier capacities"),
    ("fig12", "motivation", "qwen30b-32inst-affinity-imbalance-own-peak.py",
     "Sec. 4.2: Basic session-centric vs SLO-aware migration"),
    ("fig14", "eval-30b-pd", "qwen30b-32inst-tps-and-imbalance-cdf.py",
     "Sec. 5.2: 30B PD-colocated TPS ladder and load imbalance CDF"),
    ("fig15", "eval-30b-pd", "qwen30b-32inst-reuse-by-cpu-cache-allpoints.py",
     "Sec. 5.2: 30B PD-colocated global-tier capacity sweep"),
    ("fig16", "eval-30b-pd", "qwen30b-32inst-latency-cdf-v1.py",
     "Sec. 5.2: 30B PD-colocated TTFT & TPOT CDFs"),
    ("fig17", "eval-30b-pd", "qwen30b-32inst-slo-sensitivity.py",
     "Sec. 5.2: 30B PD-colocated SLO sensitivity"),
    ("fig18", "eval-235b-pd", "qwen235b-8inst-kvs32-tps-and-imbalance-cdf.py",
     "Sec. 5.2: 235B PD-colocated TPS ladder and load imbalance CDF"),
    ("fig19", "eval-235b-pd", "qwen235b-8inst-reuse-by-cpu-cache-allpoints.py",
     "Sec. 5.2: 235B PD-colocated global-tier capacity sweep"),
    ("fig20", "eval-235b-pd", "qwen235b-8inst-kvs32-latency-cdf-v1.py",
     "Sec. 5.2: 235B PD-colocated TTFT & TPOT CDFs"),
    ("fig21", "eval-30b-po", "qwen30b-32inst-prefill-tps-and-imbalance-cdf.py",
     "Sec. 5.3: 30B PD-disaggregated TPS ladder and load imbalance CDF"),
    ("fig22", "eval-30b-po", "qwen30b-32inst-prefill-reuse-by-cpu-cache-allpoints.py",
     "Sec. 5.3: 30B PD-disaggregated global-tier capacity sweep"),
    ("fig23", "eval-30b-po", "qwen30b-32inst-prefill-ttft-cdf-v1.py",
     "Sec. 5.3: 30B PD-disaggregated TTFT CDF"),
    ("fig24", "eval-30b-po", "qwen30b-32inst-prefill-slo-sensitivity.py",
     "Sec. 5.3: 30B PD-disaggregated SLO sensitivity"),
    ("fig25", "ablation", "ablation-qwen30b-32inst-mechanisms.py",
     "Sec. 5.4: Mechanism ablation (PD colocation & disaggregation)"),
    ("fig26", "ablation", "ablation-qwen30b-32inst-params.py",
     "Sec. 5.5: SLACK and HIT_RATIO hyperparameter sensitivity"),
    ("fig28", "eval-235b-pd", "qwen235b-8inst-kvs32-slo-sensitivity.py",
     "App. C: 235B PD-colocated SLO sensitivity"),
    ("fig29", "codex", "qwen30b-32inst-prefill-codex-tps-and-imbalance-cdf.py",
     "App. D: Codex SWE-Bench-Pro TPS ladder and load imbalance CDF"),
    ("fig30", "codex", "qwen30b-32inst-prefill-codex-reuse-by-cpu-cache-allpoints.py",
     "App. D: Codex SWE-Bench-Pro global-tier capacity sweep"),
    ("fig31", "codex", "qwen30b-32inst-prefill-codex-ttft-cdf-v1.py",
     "App. D: Codex SWE-Bench-Pro TTFT CDF"),
    ("fig32", "codex", "qwen30b-32inst-prefill-codex-slo-sensitivity.py",
     "App. D: Codex SWE-Bench-Pro SLO sensitivity"),
]


def _check_plotting_deps() -> None:
    missing = []
    for pkg in ("matplotlib", "pandas", "numpy"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise SystemExit(
            f"missing plotting package(s): {', '.join(missing)}. "
            "Run with: uv run --frozen --group figures python artifact/figures/render_all.py "
            "(or install artifact/figures/requirements.txt in your Python environment)"
        )


def _select(targets: list[str], group: str | None) -> list[tuple[str, str, str, str]]:
    if group and targets:
        raise SystemExit("pass either figure IDs or --group, not both")
    if group:
        if group == "eval":
            chosen = [f for f in FIGURES if f[1] != "workload"]
        else:
            chosen = [f for f in FIGURES if f[1] == group]
        if not chosen:
            groups = sorted({f[1] for f in FIGURES} | {"eval"})
            raise SystemExit(f"unknown group {group!r}; available: {', '.join(groups)}")
        return chosen
    if not targets or targets == ["all"]:
        return list(FIGURES)
    by_id = {f[0]: f for f in FIGURES}
    by_stem = {Path(f[2]).stem: f for f in FIGURES}
    chosen = []
    for target in targets:
        entry = by_id.get(target) or by_stem.get(target)
        if entry is None:
            raise SystemExit(f"unknown figure {target!r}; run with --list")
        chosen.append(entry)
    return chosen


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("figures", nargs="*",
                    help="figure IDs (e.g. fig14 fig25) or 'all' (default)")
    ap.add_argument("--group", default=None,
                    help="figure group: workload, motivation, eval-30b-pd, "
                         "eval-235b-pd, eval-30b-po, ablation, codex, or eval")
    ap.add_argument("--list", action="store_true",
                    help="list all supported paper figures and exit")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                    help="directory containing CSV/NPZ figure inputs")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                    help="directory receiving rendered PDF/PNG outputs")
    ap.add_argument("--formats", default="pdf,png",
                    help="comma-separated output formats (default: pdf,png)")
    args = ap.parse_args(argv)

    if args.list:
        for fid, grp, script, desc in FIGURES:
            print(f"{fid:6}  [{grp:12}]  {script:58}  {desc}")
        return

    mpl_dir = os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "ssched-matplotlib"),
    )
    _check_plotting_deps()
    selected = _select(args.figures, args.group)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["MPLCONFIGDIR"] = mpl_dir
    env["SSCHED_FIG_DATA_DIR"] = str(args.data_dir.resolve())
    env["SSCHED_FIG_OUT_DIR"] = str(args.out_dir.resolve())
    env["SSCHED_FIG_FORMATS"] = args.formats

    for fid, _grp, script, _desc in selected:
        path = SCRIPTS / script
        print(f"[{fid}] {script} ...", flush=True)
        subprocess.run([sys.executable, str(path)], env=env, check=True)
    print(f"Rendered {len(selected)} figure(s) into {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
