"""Run every phase-1 check, then confirm the results reproduce the committed ones.

Each script runs in a fresh process (no shared state between checks). Afterwards the
regenerated results/*.json are compared with the versions committed in git HEAD: any
difference means a result depends on run order, leftover state or an unseeded source
of randomness. Wall-clock timing fields (wall_*) are ignored. Figures (PNG) are not
compared, since their bytes can change with the matplotlib build even when the data is
identical.

Usage: .venv/bin/python bendersetal/phase1/run_all.py [--no-reproducibility]
Takes about 30 minutes.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TESTS = HERE.parent / "tests"

CHECKS = [
    ("check_sim.py", "results/check_sim.json"),
    ("p2_roll_loop.py", "results/p2.json"),
    ("p3_course_loop.py", "results/p3.json"),
    ("p4_altitude_loop.py", "results/p4.json"),
    ("p5_crosswind.py", "results/p5.json"),
    ("verify_integration.py", "results/verify_integration.json"),
    ("p6_p7_fig7.py", "results/p6_p7.json"),
]


def status_of(json_path):
    data = json.loads(json_path.read_text())
    if isinstance(data, dict) and "status" in data:
        return data["status"]
    if isinstance(data, dict) and all(isinstance(v, dict) and "pass" in v for v in data.values()):
        return "PASS" if all(v["pass"] for v in data.values()) else "FAIL"  # check_sim: {name: {pass, metrics}}
    return "UNKNOWN"


def strip_timing(obj):
    """Drop wall-clock fields (they vary with machine load, not with the simulation)."""
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items() if not k.startswith("wall_")}
    if isinstance(obj, list):
        return [strip_timing(v) for v in obj]
    return obj


def committed_json(rel):
    path = (HERE / rel).relative_to(REPO).as_posix()
    out = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=REPO, capture_output=True, text=True)
    return json.loads(out.stdout) if out.returncode == 0 else None


def main():
    check_repro = "--no-reproducibility" not in sys.argv
    rows, ok = [], True

    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(TESTS)], cwd=REPO, capture_output=True, text=True)
    summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-200:]
    rows.append(("unit tests", "PASS" if r.returncode == 0 else "FAIL", summary, time.perf_counter() - t0))
    ok &= r.returncode == 0

    for script, rel in CHECKS:
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, str(HERE / script)], cwd=REPO, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            rows.append((script, "ERROR", r.stderr.strip().splitlines()[-1] if r.stderr else "", wall))
            ok = False
            continue
        status = status_of(HERE / rel)
        note = ""
        if check_repro:
            old = committed_json(rel)
            new = json.loads((HERE / rel).read_text())
            if old is None:
                note = "not committed yet: no reproducibility baseline"
            elif strip_timing(old) == strip_timing(new):
                note = "reproduces committed result exactly"
            else:
                note = "DIFFERS from committed result"
                ok = False
        rows.append((script, status, note, wall))
        ok &= status == "PASS"

    print(f"{'check':24s} {'status':7s} {'time':>6s}  note")
    for name, status, note, wall in rows:
        print(f"{name:24s} {status:7s} {wall:5.0f}s  {note}")
    print("ALL PASS" if ok else "FAILURES (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
