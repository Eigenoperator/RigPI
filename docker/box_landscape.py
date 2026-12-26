"""Why does the known-box fit depend on its start? Vary the friction smoothing and the time step.

Same scenario, bounds, loss, L-BFGS settings and limits as examples/validate_revolute_box.py.
By default the target trajectory uses the same smoothing and time step as the fit.
--target-scale and --target-substeps simulate the target with another friction model, so that
the fit cannot profit from having the same smoothing in both.
"""

import argparse
import json
import runpy
from pathlib import Path

import torch
from random_priors import random_prior

from rigpi.backends import NewtonFeatherstoneBackend
from rigpi.losses import pose_loss
from rigpi.parameters import PhysicalParameters

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = runpy.run_path(str(ROOT / "examples" / "validate_revolute_box.py"))
CONFIG = json.loads((ROOT / "configs/revolute_box_validation.json").read_text(encoding="utf-8"))
URDF = ROOT / "assets/simple_revolute.urdf"
CENTER, UNIT_INERTIA = EXAMPLE["box_geometry"](URDF, "moving_link")


def parameters(mass, friction):
    return PhysicalParameters(mass.reshape(1), CENTER, mass * UNIT_INERTIA, friction.reshape(1))


def make_rollout(scale, substeps=1, scenario="simulation"):
    """Rollout of the training or held-out scenario, sampled at the original time step."""
    sim = dict(CONFIG["simulation"])
    data = CONFIG[scenario]
    sim["dt"] /= substeps
    sim["steps"] = (sim["steps"] - 1) * substeps + 1
    segments = [
        {"until_step": segment["until_step"] * substeps, "value": segment["value"]}
        for segment in data["torque_y_segments"]
    ]
    backend = NewtonFeatherstoneBackend.from_urdf(
        URDF,
        EXAMPLE["torque_trajectory"](sim, segments),
        body_index=1,
        joint_dof_index=0,
        initial_joint_q=torch.tensor(data["initial_joint_q"]),
        initial_joint_qd=torch.tensor(data["initial_joint_qd"]),
        joint_type=sim["joint_type"],
        friction_normal_force=sim["friction_normal_force"],
        friction_effective_radius=sim["friction_effective_radius"],
        friction_velocity_scale=scale,
        device="cpu",
    )
    return lambda values: [value[::substeps] for value in backend(values)]


def fit(rollout, target, prior):
    limits = [prior["bounds"]["mass"], prior["bounds"]["friction"]]
    starts = [prior["initial"]["mass"], prior["initial"]["friction"]]
    raw = [
        EXAMPLE["bounded_initial"](start, *limit)
        for start, limit in zip(starts, limits, strict=True)
    ]

    def decoded():
        return [
            low + (high - low) * torch.sigmoid(value)
            for value, (low, high) in zip(raw, limits, strict=True)
        ]

    optimizer = torch.optim.LBFGS(
        raw,
        lr=1.0,
        max_iter=int(CONFIG["optimizer"]["max_iter"]),
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-12,
    )

    def closure():
        optimizer.zero_grad()
        loss = pose_loss(*rollout(parameters(*decoded())), *target)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        mass, friction = decoded()
    return mass, friction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", type=float, nargs="+", default=[1e-3, 1e-2, 5e-2])
    parser.add_argument("--substeps", type=int, default=1, help="divide the time step of the fit")
    parser.add_argument("--target-scale", type=float, help="default: same as the fit")
    parser.add_argument("--target-substeps", type=int, help="default: same as the fit")
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    truth = CONFIG["ground_truth"]
    true_parameters = parameters(torch.tensor(truth["mass"]), torch.tensor(truth["friction"]))
    for scale in args.scales:
        target_model = (args.target_scale or scale, args.target_substeps or args.substeps)
        name = f"[box] fit {scale}/{args.substeps} target {target_model[0]}/{target_model[1]}"
        rollout = make_rollout(scale, args.substeps)
        heldout = make_rollout(scale, args.substeps, "heldout")
        with torch.no_grad():
            target = make_rollout(*target_model)(true_parameters)
            heldout_target = make_rollout(*target_model, "heldout")(true_parameters)
        passed = 0
        for seed in range(args.seeds):
            prior = random_prior(ROOT / "configs/vlm_prior_demo.json", seed)
            mass, friction = fit(rollout, target, prior)
            with torch.no_grad():
                fitted = parameters(mass, friction)
                loss = float(pose_loss(*rollout(fitted), *target))
                heldout_loss = float(pose_loss(*heldout(fitted), *heldout_target))
            errors = (
                abs(float(mass) / truth["mass"] - 1),
                abs(float(friction) / truth["friction"] - 1),
            )
            passed += max(errors) < 0.02 and heldout_loss < 1e-6
            print(
                f"{name} seed {seed}: mass {100 * errors[0]:.3f} % "
                f"friction {100 * errors[1]:.3f} % training {loss:.2e} held-out {heldout_loss:.2e}",
                flush=True,
            )
        print(f"{name}: {passed}/{args.seeds} within the limits of --check", flush=True)


if __name__ == "__main__":
    main()
