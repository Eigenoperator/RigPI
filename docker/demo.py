"""Headless RigPI demo: authors' tests, examples and known-box check, then a verdict."""

import json
import os
import subprocess  # nosec B404
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK_LOSS_RATIO = 0.01


def run(name, arguments):
    start = time.time()
    done = subprocess.run([sys.executable, *arguments], cwd=ROOT, check=False)  # nosec B603
    print(f"[demo] {name}: exit {done.returncode}, {time.time() - start:.1f} s", flush=True)
    return done.returncode == 0


def main():
    out = Path(os.environ.get("RIGPI_OUT") or tempfile.mkdtemp(prefix="rigpi_"))
    out.mkdir(parents=True, exist_ok=True)
    checks = {
        "pytest": run("pytest", ["-m", "pytest", "-q", "-p", "no:cacheprovider"]),
        "featherstone_smoke": run("featherstone_smoke", ["examples/featherstone_smoke.py"]),
        "box_check": run(
            "box_check",
            ["examples/validate_revolute_box.py", "--check", "--output", str(out / "box.json")],
        ),
    }
    for name in ("revolute", "free_body"):
        report_path = out / f"{name}.json"
        ok = run(
            name,
            [
                f"examples/identify_{name}.py",
                "--output",
                str(report_path),
                "--trajectory-output",
                str(out / f"{name}.npz"),
            ],
        )
        if ok:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            ratio = report["final_loss"] / report["initial_loss"]
            print(f"[demo] {name}: loss ratio {ratio:.3e}, errors {report['synthetic_errors']}")
            ok = ratio < CHECK_LOSS_RATIO
        checks[name] = ok
    print(f"[demo] checks: {checks}")
    print(f"[demo] RESULT: {'PASS' if all(checks.values()) else 'FAIL'}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
