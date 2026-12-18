#!/usr/bin/env python3
"""Per-group effect of the systematics on the blinded expected limit.

Run on an output of build_model_shapes.py (which writes the nuisance groups). For each
selected signal point, AsymptoticLimits (--run blind) is run
  * with every nuisance floating            -> "all"
  * with one group frozen at a time         -> "freeze:<group>"   (combine --freezeNuisanceGroups)
  * with all constrained nuisances frozen   -> "stat_only"        (--freezeParameters allConstrainedNuisances)
The rateParams (z_norm, w_norm, top_norm) are unconstrained and float in every fit.
Effect of a group: 1 - L(group frozen) / L(all), the relative improvement of the median
expected limit if that group were known exactly.

Output: <output>/group_breakdown/{breakdown.json, breakdown.csv}, combine files in raw/, logs in logs/.
Needs combine (lxplus, CMSSW + Combine v10.6.0, see README); untested on the Mac (no combine there).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from common import DEFAULT_OUTPUT, combine_environment, ensure_directories, run_command, write_json
from run_limits import accuracy_args, read_limit_file

DEFAULT_SIGNALS = ["mphi1000_mchi150"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT.parent / (DEFAULT_OUTPUT.name + "_shapes"))
    parser.add_argument(
        "--combine-prefix",
        type=Path,
        default=Path(os.environ["COMBINE_PREFIX"]) if "COMBINE_PREFIX" in os.environ else None,
        help="Standalone Combine install prefix; omit when Combine is already on PATH",
    )
    parser.add_argument(
        "--signal",
        action="append",
        help=f"mphi*_mchi* label or source name; repeatable (default: {DEFAULT_SIGNALS[0]}); 'all' for every point",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        help="Groups to freeze one at a time (default: every group in the datacard)",
    )
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true", help="Rebuild the workspaces")
    parser.add_argument(
        "--r-abs-acc",
        type=float,
        help="Combine --rAbsAcc (default: Combine's 0.0005, coarse for limits below ~0.1)",
    )
    parser.add_argument("--r-rel-acc", type=float, help="Combine --rRelAcc (default: Combine's 0.005)")
    return parser.parse_args()


def datacard_groups(datacard: Path) -> list[str]:
    groups = []
    for line in datacard.read_text().splitlines():
        match = re.match(r"^(\S+)\s+group\s*=", line)
        if match:
            groups.append(match.group(1))
    return groups


def build_workspace(signal: dict[str, Any], output: Path, env: dict[str, str], force: bool) -> Path:
    label = str(signal["label"])
    datacard = output / str(signal["datacard"])
    workspace = output / "workspaces" / f"workspace_{label}.root"
    if force or not workspace.exists():
        run_command(
            ["text2workspace.py", datacard.name, "-m", "125", "-o", str(workspace)],
            cwd=datacard.parent,
            log_path=output / "group_breakdown" / "logs" / f"text2workspace_{label}.log",
            env=env,
        )
        if not workspace.exists():
            raise RuntimeError(f"text2workspace did not create {workspace}")
    return workspace


def run_fit(label: str, variant: str, extra: list[str], workspace: Path, rmax: float,
            output: Path, env: dict[str, str]) -> dict[str, Any]:
    raw_dir = output / "group_breakdown" / "raw"
    tag = f".{label}.{variant.replace(':', '_')}"
    root_path = raw_dir / f"higgsCombine{tag}.AsymptoticLimits.mH125.root"
    if root_path.exists():
        root_path.unlink()
    command = [
        "combine", "-M", "AsymptoticLimits", str(workspace), "-m", "125", "-n", tag,
        "--rMin", "0", "--rMax", f"{rmax:.10g}", "--run", "blind",
        "--cminDefaultMinimizerStrategy", "0",
        "--X-rtd", "MINIMIZER_analytic", "--X-rtd", "FAST_VERTICAL_MORPH",
        *extra,
    ]
    run_command(command, cwd=raw_dir, log_path=output / "group_breakdown" / "logs" / f"limit{tag}.log", env=env)
    if not root_path.exists():
        raise RuntimeError(f"Combine did not create {root_path}")
    return {"label": label, "variant": variant, **read_limit_file(root_path)}


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    import json

    manifest = json.loads((output / "manifest.json").read_text())
    signals = list(manifest["signals"])
    wanted = args.signal or DEFAULT_SIGNALS
    if "all" not in wanted:
        signals = [s for s in signals if s["label"] in wanted or s["source_name"] in wanted]
        if not signals:
            raise SystemExit(f"No signal matches {wanted}")

    ensure_directories([output / "workspaces", output / "group_breakdown" / "raw", output / "group_breakdown" / "logs"])
    env = combine_environment(args.combine_prefix)

    jobs = []
    for signal in signals:
        groups = args.groups or datacard_groups(output / str(signal["datacard"]))
        workspace = build_workspace(signal, output, env, args.force)
        rmax = float(signal.get("recommended_rmax", 10.0))
        rmax = min(max(rmax if rmax > 0 else 10.0, 10.0), 1.0e7)
        acc = accuracy_args(args)
        variants = [("all", acc)]
        variants += [(f"freeze:{g}", ["--freezeNuisanceGroups", g, *acc]) for g in groups]
        variants += [("stat_only", ["--freezeParameters", "allConstrainedNuisances", *acc])]
        jobs += [(str(signal["label"]), v, extra, workspace, rmax) for v, extra in variants]

    rows: list[dict[str, Any]] = []
    failures = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(run_fit, *job, output, env): job for job in jobs}
        for future in as_completed(futures):
            label, variant = futures[future][:2]
            try:
                rows.append(future.result())
                print(f"{label} {variant}: expected={rows[-1]['expected']:.5g}", flush=True)
            except Exception as error:
                failures.append({"label": label, "variant": variant, "error": str(error)})
                print(f"FAILED {label} {variant}: {error}", flush=True)

    reference = {r["label"]: r["expected"] for r in rows if r["variant"] == "all"}
    for r in rows:
        ref = reference.get(r["label"])
        r["rel_improvement"] = (1.0 - r["expected"] / ref) if ref else float("nan")
    rows.sort(key=lambda r: (r["label"], r["variant"] != "all", r["variant"] == "stat_only", r["variant"]))

    out_dir = output / "group_breakdown"
    write_json(out_dir / "breakdown.json", rows)
    fields = ["label", "variant", "expected", "rel_improvement",
              "expected_minus2", "expected_minus1", "expected_plus1", "expected_plus2"]
    with (out_dir / "breakdown.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if failures:
        write_json(out_dir / "failures.json", failures)
        raise SystemExit(f"{len(failures)} of {len(jobs)} fits failed")
    print(f"Wrote {len(rows)} rows to {out_dir / 'breakdown.csv'}")


if __name__ == "__main__":
    main()
