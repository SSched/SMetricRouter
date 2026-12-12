"""Run a paper comparison with one fresh engine fleet per arm."""
import argparse
import csv
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import yaml

from ssched.instances import patcher
from ssched.manifest import RunManifest, sha256_of
from ssched.run import RunSpec, execute
from ssched.scoring.ladder import score

ROOT = Path(__file__).resolve().parent
TRACES = ROOT / "traces"
CHECKSUMS = {name: digest for digest, name in
             (line.split() for line in (TRACES / "SHA256SUMS").read_text().splitlines())}
RECIPES = yaml.safe_load((ROOT / "configs/policies.yaml").read_text())
with (ROOT / "configs/experiments.csv").open() as f:
    MATRIX = list(csv.DictReader(f))


def trace_name(label):
    if label.startswith("n"):
        return f"codex_sharegpt_trace_1800s_{label}.jsonl"
    return f"agent_traceA_1800s_{label}.jsonl"


def ensure_traces(traces):
    """Materialize any missing bundled rungs on demand and verify all digests."""
    unique = list(dict.fromkeys(traces))
    missing = [t for t in unique if not t.is_file()]
    if missing:
        by_dir: dict[Path, list[str]] = {}
        for t in missing:
            if t.name not in CHECKSUMS:
                raise ValueError(f"missing trace {t}")
            by_dir.setdefault(t.parent, []).append(t.name)
        for out_dir, names in by_dir.items():
            subprocess.run(
                [sys.executable, str(TRACES / "prepare_traces.py"),
                 "--output-dir", str(out_dir), *names],
                check=True,
            )
    for trace in unique:
        if sha256_of(trace) != CHECKSUMS[trace.name]:
            raise ValueError(f"trace digest mismatch: {trace}")


def engine_env(row, path):
    # Read literal assignments once. Workers receive the resolved values.
    env = {}
    for line in path.read_text().splitlines():
        parts = shlex.split(line, comments=True)
        if parts:
            assignment, = parts
            key, value = assignment.split("=", 1)
            if not key.isidentifier():
                raise ValueError(f"invalid environment key: {key}")
            env[key] = value
    large = row["setup"] == "235B-PD"
    size = "235B" if large else "30B"
    model = env[f"MODEL_{size}"]
    store = row["store_gib_per_rank"]
    env.update(
        MODEL=model, MODEL_NAME=Path(model).name,
        MODE="store" if int(store) else "colo", STORE_GB=store,
        TP_SIZE="4" if large else "1", ENGINES_PER_HOST="2" if large else "8",
        GPU_MEM_UTIL="0.85" if large else "0.9",
        MAX_MODEL_LEN="131072" if large else "200000",
        MAX_BATCHED_TOKENS="8192" if large else "16384",
        KV_BLOCKS_OVERRIDE=env[f"BLOCKS_{size}"],
        HF_OVERRIDES=json.dumps({"rope_parameters": {
            "rope_type": "yarn", "factor": 4.0,
            "original_max_position_embeddings": 32768}}) if large else "",
    )
    hosts = env["HOSTS"].split()
    ips = {env[f"HOST_IP_{host}"] for host in hosts}
    if len(hosts) != 4 or len(ips) != 4 or env["SCHEDULER_HOST"] not in hosts:
        raise ValueError("expected four distinct hosts including the scheduler")
    for key in ("MODEL", "OUTPUT_ROOT", "ENGINE_VENV", "REDIS_SERVER"):
        if not Path(env[key]).is_absolute():
            raise ValueError(f"{key} must be absolute")
    return env


def spec_for(row, env, trace_dir):
    recipe = RECIPES[row["recipe"]]
    instances = [
        {"engine_id": f"{host}_{i}",
         "url": f"http://{env['HOST_IP_' + host]}:{int(env['BASE_PORT']) + i}"}
        for host in env["HOSTS"].split() for i in range(int(env["ENGINES_PER_HOST"]))
    ]
    replay = dict(dispatch_mode="thinktime", keepalive_expiry_s=2,
                  max_duration_s=int(row["max_duration_s"]), request_timeout_s=600)
    codex = row["trace"].startswith("n")
    if row["setup"] == "30B-PO":
        replay["prefill_only"] = True
    if codex or row["setup"] == "235B-PD":
        replay["max_model_len_filter"] = int(env["MAX_MODEL_LEN"])
    ip = env["HOST_IP_" + env["SCHEDULER_HOST"]]
    return RunSpec(
        name=row["cell"] + "-" + row["arm"],
        policy=recipe["policy"], policy_params=recipe.get("params", {}),
        trace=trace_dir / trace_name(row["trace"]), prime_shared_prefix=codex,
        model=env["MODEL_NAME"], seed=42, replay=replay,
        redis_url=f"redis://{ip}:{env['REDIS_PORT']}/0",
        backends={"type": "external", "instances": instances},
        scheduler={"require_engine_state": True},
        engine_venv=Path(env["ENGINE_VENV"]),
    )


def run_arm(env, spec, root):
    runtime = root / (spec.name + ".runtime")
    runtime.mkdir()
    shutil.copy(ROOT / "cluster/host.sh", runtime)
    (runtime / "cluster.env").write_text("".join(
        f"{k}={shlex.quote(v)}\n" for k, v in env.items()))
    local = env["SCHEDULER_HOST"]
    hosts = env["HOSTS"].split()

    def action(host, operation, check=True):
        cmd = ["bash", str(runtime / "host.sh"), str(runtime), host, operation]
        if host != local:
            user = env.get("SSH_USER")
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                   f"{user}@{host}" if user else host, shlex.join(cmd)]
        return subprocess.run(cmd, check=check).returncode

    patcher.require_state(patcher.check(spec.engine_venv), "applied")
    for host in hosts:
        action(host, "check")
    try:
        action(local, "services")
        for host in hosts:
            action(host, "engines")
        for host in hosts:
            action(host, "ready")
        execute(spec, output_root=root)
    finally:
        failed = [host for host in hosts if action(host, "stop", check=False)]
        if failed:
            raise RuntimeError(f"cleanup failed on {failed}, inspect {runtime}")


def comparison(rows, root):
    results = []
    for row in rows:
        name = row["cell"] + "-" + row["arm"]
        matches = list(root.glob(name + "_*/manifest.json"))
        if len(matches) != 1:
            raise ValueError(f"expected one run for {name} under {root}, found {len(matches)}")
        run = matches[0].parent
        manifest = RunManifest.load(matches[0])
        recipe = RECIPES[row["recipe"]]
        if (not manifest.finished_at_unix or manifest.policy != recipe["policy"]
                or manifest.trace_sha256 != CHECKSUMS[trace_name(row["trace"])]
                or manifest.scheduler_args["policy_params"] != recipe.get("params", {})):
            raise ValueError(f"incomplete or mismatched run: {run}")
        options = (dict(window=(1200, 1800), horizon_s=2100)
                   if row["trace"].startswith("n") else {})
        metrics = score(run, row["setup"], **options)
        if not metrics["window_req"]:
            raise ValueError(f"no scored requests in {run}")
        ref = float(row["goodtps"])
        delta = metrics["goodtps"] - ref
        print(f"{row['arm']:18} {metrics['goodtps']:10.1f} tok/s   "
              f"reference {ref:10.1f}   difference {delta:+10.1f}")
        results.append(dict(cell=row["cell"], arm=row["arm"],
                            reference_goodtps=ref, delta_tps=delta, **metrics))
    with (root / "comparison.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["list", "plan", "run", "score"])
    ap.add_argument("cell", nargs="?")
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--env", type=Path, default=ROOT / "cluster/cluster.env")
    ap.add_argument("--trace-dir", type=Path, default=TRACES)
    ap.add_argument("--results", type=Path)
    args = ap.parse_args()
    if args.action == "list":
        for cell in dict.fromkeys(r["cell"] for r in MATRIX):
            print(cell, *(r["arm"] for r in MATRIX if r["cell"] == cell))
        return
    available = {r["arm"]: r for r in MATRIX if r["cell"] == args.cell}
    if not available or set(args.arms) - available.keys() or len(set(args.arms)) != len(args.arms):
        ap.error("unknown cell or invalid arm list, see 'list'")
    rows = [available[a] for a in (args.arms or available)]
    if args.action == "score":
        if not args.results:
            ap.error("score requires --results")
        comparison(rows, args.results)
        return
    env = engine_env(rows[0], args.env)
    specs = [spec_for(r, env, args.trace_dir.resolve()) for r in rows]
    if args.action == "plan":
        print(json.dumps({"environment": env, "runs": [vars(s) for s in specs]},
                         indent=2, default=str))
        return
    if args.results:
        ap.error("run creates a fresh directory under OUTPUT_ROOT")
    try:
        ensure_traces(s.trace for s in specs)
    except ValueError as exc:
        ap.error(str(exc))
    output = Path(env["OUTPUT_ROOT"])
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=args.cell + "_", dir=output))
    print(f"Results in {root}", flush=True)
    for spec in specs:
        print(f"Running {spec.name}", flush=True)
        run_arm(env, spec, root)
    comparison(rows, root)


if __name__ == "__main__":
    main()
