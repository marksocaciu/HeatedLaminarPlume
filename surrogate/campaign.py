"""Generate and run the direct-solve domain ladder for plume surrogate data."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
BOXES_CM = ((10, 10), (10, 20), (20, 20), (20, 40), (40, 40))
# Existing physical setups. The domain variants of these setups share one family.
SEEDS = {
    "deschamps": ("PlumeCase_DeschampsDesrayaud_Air_Cylinder_Ra1e6", 9),
    "brodowicz": ("PlumeCase_Brodowicz_Air_reduced_2", 3),
    "fujii_air": ("PlumeCase_Fuji_Air_reduced", 4),
    "forstrom_sparrow": ("PlumeCase_ForstromSparrow_Air_reduced", 5),
    "fujii_water": ("PlumeCase_Fuji_Water", 4),
    "fujii_oil": ("PlumeCase_Fuji_Oil", 4),
    "schorr_gebhart": ("PlumeCase_SchorrGebhart_Silicone", 6),
}


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(root):
    source = json.loads((PROJECT / "experiments.json").read_text())
    seeds = {row["name"]: row for row in source["experiments"]}
    config = {**source, "experiments": []}
    cases = []
    for width, height in BOXES_CM:
        for ordinal, (family, (seed_name, paper_number)) in enumerate(SEEDS.items()):
            case_id = f"{family}_{width}x{height}cm"
            experiment = deepcopy(seeds[seed_name])
            experiment["name"] = case_id
            experiment["dimensions"]["domain"]["coordinates"].update(
                x_max=width / 200, y_max=height / 100
            )
            cases.append({
                "case_id": case_id,
                "family": family,
                "priority": "initial" if ordinal < 3 else "extension",
                "full_width_cm": width,
                "height_cm": height,
                "paper_number": paper_number,
                "seed_experiment": seed_name,
                "experiment_index": len(config["experiments"]),
                "checkpoint_dir": f"runs/{case_id}/base/steady_from_transient_checkpoint",
            })
            config["experiments"].append(experiment)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("experiments.json", "plan.json"):
        if (root / name).exists():
            raise FileExistsError(root / name)
    write_json(root / "experiments.json", config)
    write_json(root / "plan.json", cases)


def cases_at(root):
    return json.loads((root / "plan.json").read_text())


def steady_ready(root, case):
    checkpoint = root / case["checkpoint_dir"]
    log = checkpoint.parents[1] / "solve.log"
    if not log.is_file() or not all(
        (checkpoint / name).is_file() for name in ("state.h5", "state.json")
    ):
        return False
    with log.open(errors="replace") as stream:
        return any("Direct steady Newton converged=True," in line for line in stream)


def run_case(root, case, steps, resume, formulation, mpi_ranks):
    run_root = root / "runs" / case["case_id"]
    run_root.mkdir(parents=True, exist_ok=resume)
    settings_path = run_root / "solver-settings.json"
    if settings_path.is_file():
        previous_formulation = json.loads(settings_path.read_text())["formulation"]
    else:
        # Older campaign runs used the base formulation.
        previous_formulation = "base" if (run_root / "solve.log").exists() else formulation
    if previous_formulation != formulation:
        raise RuntimeError(f"{run_root} used {previous_formulation}. Choose a fresh campaign for {formulation}.")
    write_json(settings_path, {"formulation": formulation, "mpi_ranks": mpi_ranks})

    launcher = ["mpirun", "--use-hwthread-cpus", "-np", str(mpi_ranks)] if mpi_ranks > 1 else []
    command = launcher + [
        sys.executable, "-u", str(PROJECT / "main.py"), "--formulation", formulation,
        "--experiments-json", str(root / "experiments.json"),
        "--experiment-index", str(case["experiment_index"]),
        "--existing-run-root", str(run_root),
    ]
    transient = run_root / "base" / "restart_checkpoint"
    if (root / case["checkpoint_dir"] / "state.json").exists():
        if resume and steady_ready(root, case):
            return
        raise FileExistsError("Steady checkpoint exists. Use a fresh campaign for a new solve.")
    with (run_root / "solve.log").open("a") as log:
        restart = transient / "state.json"
        if not restart.is_file() or json.loads(restart.read_text())["step"] < steps:
            options = ["--restart-from-last-transient"] if restart.is_file() else []
            subprocess.run(
                command + options + ["--stop-at-step", str(steps)],
                cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        if not (transient / "state.h5").is_file() or not restart.is_file():
            raise RuntimeError(f"No transient checkpoint. See {log.name}")
        if json.loads(restart.read_text())["step"] < steps:
            raise RuntimeError(f"Transient stopped before step {steps}. See {log.name}")
        subprocess.run(
            command + ["--steady-from-last-transient"], cwd=PROJECT,
            stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    if not steady_ready(root, case):
        raise RuntimeError(f"No converged steady checkpoint. See {log.name}")


def registry(root):
    ready = [case for case in cases_at(root) if steady_ready(root, case)]
    for case in ready:
        settings = (root / case["checkpoint_dir"]).parents[1] / "solver-settings.json"
        case["formulation"] = json.loads(settings.read_text())["formulation"] if settings.is_file() else "base"
    write_json(root / "converged.json", {
        "experiments_json": "experiments.json",
        "schema_json": os.path.relpath(PROJECT / "experiments.schema.json", root),
        "cases": ready,
    })
    print(f"{len(ready)} steady checkpoints available for dataset sampling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    subcommands = parser.add_subparsers(dest="action", required=True)
    subcommands.add_parser("prepare")
    run = subcommands.add_parser("run")
    run.add_argument("case_id", nargs="+")
    run.add_argument("--steps", type=int, required=True, help="Absolute accepted transient step for the steady handoff")
    run.add_argument("--formulation", choices=("base", "abe"), default="base")
    run.add_argument("--mpi-ranks", type=int, default=1, help="MPI process count for both solver stages")
    run.add_argument("--resume", action="store_true")
    subcommands.add_parser("registry")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root)
    elif args.action == "run":
        cases = {row["case_id"]: row for row in cases_at(root)}
        if any(case_id not in cases for case_id in args.case_id) or args.steps <= 0:
            parser.error("Provide a case ID from plan.json and a positive step count.")
        if args.mpi_ranks <= 0:
            parser.error("--mpi-ranks must be positive.")
        failed = []
        for case_id in args.case_id:
            print(f"Solving {case_id}", flush=True)
            try:
                run_case(root, cases[case_id], args.steps, args.resume, args.formulation, args.mpi_ranks)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                print(f"{case_id}: {error}", file=sys.stderr)
                failed.append(case_id)
        registry(root)
        if failed:
            raise SystemExit(1)
    else:
        registry(root)


if __name__ == "__main__":
    main()
