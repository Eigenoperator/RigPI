"""Repeat the authors' synthetic examples from random priors inside their own bounds."""

import argparse
import json
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def random_prior(source, seed):
    prior = json.loads(source.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    bounds = prior["bounds"]
    low = np.diag(bounds["inertia_lower"])
    high = np.diag(bounds["inertia_upper"])
    while True:
        inertia = rng.uniform(low, high)
        if 2 * inertia.max() < 0.98 * inertia.sum():
            break
    prior["initial"] = {
        "mass": float(rng.uniform(*bounds["mass"])),
        "com": rng.uniform(bounds["com_lower"], bounds["com_upper"]).tolist(),
        "principal_inertia": inertia.tolist(),
        "friction": float(rng.uniform(*bounds["friction"])),
    }
    prior["source"] = f"uniform random inside the authors' bounds, seed {seed}"
    return prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box-seeds", type=int, default=20)
    parser.add_argument("--free-seeds", type=int, default=10)
    parser.add_argument("--revolute-seeds", type=int, default=10)
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="rigpi_priors_"))
    configs = ROOT / "configs"
    jobs = (
        ("validate_revolute_box", "vlm_prior_demo", args.box_seeds, ["--check"]),
        ("identify_free_body", "vlm_prior_free_body_demo", args.free_seeds, []),
        ("identify_revolute", "vlm_prior_demo", args.revolute_seeds, []),
    )
    for script, prior_name, seeds, extra in jobs:
        passed = 0
        for seed in range(seeds):
            prior = random_prior(configs / f"{prior_name}.json", seed)
            prior_path = work / f"{script}_{seed}_prior.json"
            prior_path.write_text(json.dumps(prior), encoding="utf-8")
            output = work / f"{script}_{seed}.json"
            command = [sys.executable, f"examples/{script}.py", "--prior", str(prior_path)]
            done = subprocess.run(  # nosec B603
                [*command, "--output", str(output), *extra],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            if not output.exists():
                print(f"[priors] {script} seed {seed}: NO OUTPUT {done.stderr[-300:]}", flush=True)
                continue
            report = json.loads(output.read_text(encoding="utf-8"))
            if script == "validate_revolute_box":
                ok = done.returncode == 0
                text = (
                    f"mass {100 * report['mass_relative_error']:.3f} % friction "
                    f"{100 * report['friction_relative_error']:.3f} % "
                    f"held-out {report['heldout_pose_loss']:.2e}"
                )
            else:
                errors = report["synthetic_errors"]
                inertia = float(np.mean(errors["inertia_diagonal_relative"]))
                ok = done.returncode == 0 and errors["mass_relative"] < 0.1 and inertia < 0.3
                text = (
                    f"loss {report['initial_loss']:.2e} -> {report['final_loss']:.2e} "
                    f"it {report['iterations']} mass {100 * errors['mass_relative']:.2f} % "
                    f"com {1000 * errors['com_absolute_m']:.1f} mm inertia {100 * inertia:.1f} % "
                    f"friction {100 * errors['friction_relative']:.1f} %"
                )
            passed += ok
            print(f"[priors] {script} seed {seed}: {'ok ' if ok else 'BAD'} {text}", flush=True)
        print(f"[priors] {script}: {passed}/{seeds} within limits", flush=True)


if __name__ == "__main__":
    main()
