---
venue: IROS
year: 2026
repo: Eigenoperator__RigPI
url: https://github.com/Eigenoperator/RigPI
commit: 19b0c79
paper: "RigPI: Dynamic Parameter Identification of Rigid Body via VLM-Seeded Differentiable Simulation"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo.py, docker/random_priors.py, docker/box_landscape.py, docker/suggested_fix.patch
base_image: python:3.11-slim-bookworm
gpu_required: optional
data: synthetic (the authors' own simulated examples, plus trajectories simulated by us); the robot data of the paper are not released
demo: authors' tests, known-box validation with --check, revolute and free-body identification examples
run_command: docker build -t rigpi:demo . && docker run --rm --cpus=2 --memory=24g rigpi:demo
result: partial
result_detail: "Authors' checks pass (20 tests, box --check, both examples), but no paper table can be reproduced: all are robot data, not released. From random priors inside the authors' bounds the box check passes 1/20 (20/20 with friction smoothing 0.05 instead of 1e-3, see also the section on the tests of this branch) and the free-body example 6/10. Our simulated stand-in for Table II passes 1/12 cells"
fixes: CPU Dockerfile written; no change to upstream code
image_size: 1.62 GB
build_minutes: 2-7 (download speed)
work_minutes: 125
date: "2026-12-26"
---

## Summary

RigPI fits mass, centre of mass (COM), inertia and Coulomb friction by gradient descent through a Newton
simulation, starting from a prior that a VLM would give. The released code installs and runs unchanged on CPU, and
all the authors' own checks pass. Every table of the paper (II-V) is measured on a real robot, and neither those
data, nor the VLM step, nor the baselines are released, so **no number of the paper was reproduced**. This is
`partial`.

Two further findings, both on simulated data:

1. The authors' known-box check (`validate_revolute_box.py --check`) depends on its start. It passes from the
   shipped prior, but from only 1 of 20 random priors inside the same bounds. The cause is the friction smoothing
   (`friction_velocity_scale` 1e-3 rad/s) at a time step of 10 ms: with 0.05 rad/s, 20 of 20 converge.
2. In our stand-in for Table II (paper's masses, inertias and VLM initial guesses; our motions), 1 of 12 cells met
   the criterion. This says nothing direct about the paper's table, because motion, bounds, COM and contact are ours.

## Repository

- `src/rigpi`: parameters, bounds, losses (Eqs. 4-6), optimizer, two Newton backends (semi-implicit for a free body,
  Featherstone for one articulated link) and a PyTorch free-body backend.
- `examples/`, `configs/`: simulated scenarios with illustrative priors ("not an actual model prediction").
- One branch (`main`), one commit, no issues, no pull requests, no releases (checked 2026-12-26).
- README: "It does not run a VLM or include the robot data from the paper"; "robot measurements, baseline code, and
  individual trials are not distributed here". The project page (linked from the Google Sites page) says the same.

## Steps

1. Read the paper (arXiv 2606.25212v2, text and page images). There is no simulation table. Tables II-V are robot
   measurements (xArm6, ATI Axia80-M20).
2. Wrote the criterion before the first scoring run and did not change it:
   - A1 tests and ruff clean; A2 `--check` exits 0; A3 both examples end below 1 % of the initial loss.
     The demo's PASS is A1-A3.
   - A2b `--check` from 20 random priors inside the authors' bounds: at least 19 pass.
   - A3b free-body example from 10 random priors: at least 9 with mass error < 10 % and mean inertia error < 30 %.
   - B stand-in for Table II: all 12 cells (6 objects x 2 priors, mean of 5 noise seeds) with mass error <= 10 %
     and mean inertia error <= 30 % (the paper's worst RigPI errors, 7.21 % and 27.19 %, rounded up).
3. Built a CPU image. Nothing upstream had to be changed.
4. Ran A1-A3: pass, three times with the same numbers.
5. Ran A2b and A3b: both fail. Then looked for the cause of A2b (`docker/box_landscape.py`).
6. Wrote the stand-in. Two pilot versions of **our trajectory generator** were wrong and were replaced before the
   scoring run: explicit friction chattered on 20 g bodies, a constant load below the COM acted as an inverted
   pendulum, and the oven door was unstable in open loop. A few unscored fits ran on these pilots. The script was
   then frozen (hash recorded); later only its import order changed (lint).
7. Ran 114 stand-in fits, and 6 more afterwards, not scored, with friction smoothing 0.05 for the articulated objects.

Containers ran with `--cpus=2 --memory=24g` (two build jobs at most), CPU only.

## Result

```
20 passed
[demo] box_check: exit 0
[demo] revolute: loss ratio 1.519e-07, errors mass 12.8 %, COM 16.7 mm, inertia 4.2/4.0/32.1 %, friction 41.7 %
[demo] free_body: loss ratio 7.155e-05, errors mass 0.5 %, COM 9.3 mm, inertia 2.9/12.8/1.1 %, friction 0.6 %
[demo] RESULT: PASS
```
(error lines shortened)

### Robustness to the prior (authors' scenarios, random priors inside the authors' bounds)

| Example | Shipped prior | Random priors | Criterion |
| --- | --- | --- | --- |
| Known box, `--check` | pass (errors below 0.01 %) | **1/20** (errors up to 50 % mass, 121 % friction) | FAIL (19 needed) |
| Free body | mass 0.5 %, mean inertia 5.6 % | **6/10** | FAIL (9 needed) |
| Revolute, all parameters | mass 12.8 %, friction 41.7 % | 0/10 inside 10 % / 30 % | none set; expected |

The revolute row is not a fault: the README says that one single-axis trajectory cannot determine all parameters.

**Cause of the known-box result.** Same scenario, bounds, loss and L-BFGS settings; only the smoothing changes:

| `friction_velocity_scale` (rad/s) | mu N r dt / (J v_s) | Starts with both errors < 2 % |
| --- | --- | --- |
| 0.001 (default, used by the example) | 21 | 1/20 |
| 0.01 | 2.1 | 1/20 |
| 0.05 | 0.42 | 20/20 |

Friction is integrated explicitly, so above a factor of about 2 the velocity can overshoot and change sign at each
step near rest. We conclude that this makes the loss hard to minimise; a smaller time step was not tried. The
example does not expose the smoothing on the command line, but the backend accepts it. Whether the same change helps
the free-body example (factor about 34) was not tested.

### Stand-in for Table II

We also simulated six objects with the masses, inertias and initial guesses of Table II, but with motions, bounds, COM and contact that we
invented. This is our own test, its result (1 of 12 cells within our limits) says nothing about the table of the paper, and its script is not
part of this branch. The steps that mention the stand-in (B) are kept for completeness; script and table are in the `osrr-replication`
branch of our fork.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Eigenoperator__RigPI.git
cd Eigenoperator__RigPI
docker build -t osrr/eigenoperator__rigpi:demo .
RUN="docker run --rm --cpus=2 --memory=24g -e NVIDIA_VISIBLE_DEVICES=void"
$RUN osrr/eigenoperator__rigpi:demo                                      # about 1-2 min
$RUN osrr/eigenoperator__rigpi:demo python docker/random_priors.py       # about 12 min
$RUN osrr/eigenoperator__rigpi:demo python docker/box_landscape.py       # about 5 min
```

Times are from a shared host.

## Limitations / notes

- Not run: the VLM step (no paid service was called), the robot experiments, the GradSim baseline (code not released),
  the learning-rate ablation (Fig. 5), and the GPU path.
- **Drawer inertia (question).** In a pure prismatic joint the pose does not depend on inertia or COM: in our
  simulation +10 % in either changes the loss by exactly 0, and the fit leaves the inertia at the initial guess. The
  paper reports the drawer's Ixx going from 1.20e-2 or 3.56e-2 to 1.39e-3 (true 1.25e-3). Which motion or bound gave
  that information? The paper only says that limited joint motion makes some moments less accurate.
- **Priors rejected by the release.** `RawPhysicalParameters.from_physical` needs strict triangle inequalities.
  Two printed initial guesses do not meet them: Intern-S1 oven door (3.50e-4 + 4.50e-4 < 1.03e-3) and Gemini-3 Pro
  cabinet door (7.0e-3 + 7.0e-3 = 1.4e-2). We lowered Izz to 0.999 of the sum in those two cells. The paper's own
  code may have handled this differently.
- **Sensor resolution (question).** Turning the 5.33e-6 kg m^2 cube at 32 rad/s^2 (0.5 rad amplitude at 8 rad/s)
  takes about 1.7e-4 N m, below the stated 5e-4 N m resolution. How was the cube's inertia excited?
- **Likely misprints in Table II**, judged from the printed percentages: oven door RigPI mass 6.67e-1 (should be
  e-2) and GradSim 7.21e-1 (e-2); apple least-squares inertia e-2 (e-5); drawer Intern-S1 Iyy 2121.05 % (212 %).
- The paper's bounds, COM values, motions and iteration counts are not printed, so the stand-in cannot be made faithful.
- Nothing was posted upstream.

## Reviewer note (2026-12-26)

- The authors' unmodified `validate_revolute_box.py --check` was run from seven starts of my own on a regular grid inside the bounds: only the shipped
  prior (0.8 kg, 0.15) passes. Three starts end at the mass bound (50 % error) and three with 5 to 21 % error. The finding is confirmed.
- A smaller time step, not tried above, does not help at a tenth of the original (1 ms, same torques and duration): five starts all fail
  (mass errors 4.1 to 50 %), and here the shipped prior fails too. The factor mu N r dt / (J v_s) is then about 2, as with a smoothing of
  0.01 rad/s, which also fails. So the wider smoothing is the change that was shown to work. That overshooting friction is the cause remains an explanation, not a proof.
- The cells of our stand-in for Table II were recomputed from the 114 raw fits: same values, 1 of 12 passes. The stand-in is ours, and its failure
  must not be read as a failure of the paper.
- The result stays **partial**.

## Test of this branch

Differences from the replication: the script of our stand-in is not included; `docker/box_landscape.py` has new options for the time step and for
the target; `docker/suggested_fix.patch` is new and is not applied in the image. The default demo is the same.

### Does another friction smoothing solve the known-box check?

Limits of `--check` (mass and friction error < 2 %, held-out loss < 1e-6), 20 random priors as above. We wanted 19 of 20, also when the target
trajectory is simulated with another friction model than the fit (written down before these runs; the row with 1 ms was added after seeing the first results with 10 ms). "Fine" is the original smoothing of 1e-3 rad/s
with a time step of 0.2 ms, our stand-in for real friction. The errors are medians over the 20 starts.

| Fit: time step, smoothing | Target: same as the fit | Target: 10 ms, 1e-3 (as released) | Target: fine |
| --- | --- | --- | --- |
| 10 ms, 0.001 (released) | 1/20 | 1/20 (the same case) | 0/20; mass 28.8 %, friction 17.7 % |
| 10 ms, 0.01 | 1/20 | - | - |
| 10 ms, 0.02 | 10/20 | 0/20; 4.6 %, 4.9 % | 0/20; 11.5 %, 2.4 % |
| 10 ms, 0.03 | 14/20 | - | - |
| 10 ms, 0.05 | 20/20 | 0/20; 7.9 %, 4.6 % | 0/20; 17.6 %, 1.7 % |
| 10 ms, 0.1 | 20/20 | 0/20; 13.7 %, 0.6 % | 0/20; 24.4 %, 7.3 % |
| 1 ms, 0.001 | 1/20; mass 35.3 %, friction 27.5 % | - | - |
| **1 ms, 0.005** | **20/20** | - | **20/20; 1.3 %, 0.14 %** |

- **Only widening the smoothing is not enough.** With 0.05 at 10 ms all starts reach the same answer, but this answer is wrong when the target
  has the narrow smoothing. The 20/20 needs the same smoothing in target and fit.
- **A smaller time step together with a smoothing of 0.005 rad/s works in both cases.** Also with a target of 1 ms and 1e-3 rad/s: 20/20
  (mass 0.29 %, friction 0.12 %). A smaller time step alone does not help (1/20).
- The factor mu N r dt / (J v_s) is 0.42 for 10 ms with 0.05 and for 1 ms with 0.005, and about 2 for the two cases that fail (10 ms with 0.01,
  1 ms with 0.001). This agrees with the explanation by overshooting friction, but is not a proof.
- A fit with 0.05 followed by a second one with 1e-3 (10 ms) does not help: 0/20 (mass 5.4 % off, released target; 9.7 %, fine target).
- Starts close to the truth do not solve it either: with the released settings 6/20 pass from priors within 5 % of the true
  values, and 3/20 from priors within 20 %.
- `docker/suggested_fix.patch` applied to a copy: the authors' script with `--check` passes from the shipped prior and from 20 of 20 random priors.

### Does it help the free-body example?

Same limits as above (mass < 10 %, mean inertia < 30 %), 10 random priors, only the smoothing (m/s) changes, 10 ms:

| Smoothing of the fit | Target: same | Target: 1e-3, 10 ms | Target: 1e-3, 0.2 ms |
| --- | --- | --- | --- |
| 0.001 (released) | 6/10 | 6/10 (the same case) | 5/10 |
| 0.05 | 6/10 | - | - |
| 0.1 | 7/10 | 6/10 | 5/10 |
| 0.2 | 8/10 | - | - |

No setting reaches the 9 of 10 that we wanted, and with 10 starts these differences can be chance. The smoothing is not the main reason here.
With 1000 instead
of 200 iterations and the released smoothing we got 8/10: the fits that had reached the limit of 200 improve, but three starts stop after 9, 106
and 197 iterations, because the line search finds no lower loss, with friction errors of 49 to 111 % (the third one is still within the limits for
mass and inertia). A smaller time step was not tested for this example. The shipped prior is within the limits in all cases.

### Final test

Image built from a fresh clone of this branch, CPU only, 2 cores: the default demo ends with `PASS` and the same numbers as above (75 s).
`docker/box_landscape.py` repeats the main rows of the first table: 1/20 (10 ms, 0.001), 20/20 (10 ms, 0.05), 0/20 (10 ms, 0.05, target as
released), 1/20 (1 ms, 0.001) and 20/20 (1 ms, 0.005, fine target). The free-body and two-stage tests were run with scripts that are not
in the branch.

```bash
docker build -t rigpi:demo .
docker run --rm rigpi:demo python docker/box_landscape.py --scales 5e-2 --target-scale 1e-3                  # 10 ms, target as released
docker run --rm rigpi:demo python docker/box_landscape.py --scales 5e-3 --substeps 10 --target-scale 1e-3 --target-substeps 50
```
