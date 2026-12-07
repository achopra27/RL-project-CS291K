"""Run every phase-0 test (T1-T7 in bendersetal/PLAN.md) and write results/phase0_report.md.

Usage (from the repo root or anywhere):
    .venv/bin/python bendersetal/phase0/run_all.py            # all tests, ~5 min
    .venv/bin/python bendersetal/phase0/run_all.py T1 T6      # a subset

Each test is also runnable on its own (python t1_wind_kinematics.py, ...). Per-test
metrics are saved as results/t<N>.json and figures as results/t<N>_*.png.
"""
import importlib
import json
import sys
import time
from datetime import datetime

from .common import RESULTS_DIR, print_result

TESTS = {
    "T1": "t1_wind_kinematics",
    "T2": "t2_trim_envelope",
    "T3": "t3_coordinated_turn",
    "T4": "t4_inner_loop_steps",
    "T5": "t5_signals",
    "T6": "t6_turbulence",
    "T7": "t7_determinism_speed",
}


def go_no_go(results):
    """Decision rule from PLAN.md: keep PyFly as the plant if T1-T3 pass;
    large sideslip in T3 is a caveat to record, not a reason to drop PyFly."""
    st = {r["id"]: r["status"] for r in results}
    if "T1" not in st or "T2" not in st or "T3" not in st:
        return "INCOMPLETE", "T1-T3 must all run to make the go/no-go decision."
    if st["T1"] == "FAIL" or st["T2"] == "FAIL":
        return "NO-GO", "Wind kinematics or airframe/trim do not match the paper; PyFly is not a valid plant."
    if st["T3"] == "FAIL":
        return ("GO (with caveat)",
                "PyFly is a valid plant for the paper's X8 and steady wind, but turns are not coordinated "
                "(steady sideslip, turn rate below g tan(phi)/Va). Eq. 16-17 carry a model error, so expect "
                "the crab-angle comparison (Fig. 5-6) to differ from the paper; record it.")
    return "GO", "PyFly is a valid plant for the paper's X8 and steady wind."


def write_report(results, elapsed):
    decision, reason = go_no_go(results)
    lines = [
        "# Phase 0 report: PyFly as-is",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by `run_all.py` in {elapsed / 60:.1f} min. "
        "Test definitions: `../PLAN.md` (Phase 0) and each `t*.py` docstring.",
        "",
        f"**Go/no-go: {decision}.** {reason}",
        "",
        "| Test | Name | Status | Summary |",
        "|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['id']} | {r['name']} | **{r['status']}** | {r['summary']} |")
    for r in results:
        lines += ["", f"## {r['id']} - {r['name']}: {r['status']}", "", r["summary"], ""]
        for n in r["notes"]:
            lines.append(f"- {n}")
        for f in r["figures"]:
            lines += ["", f"![{r['id']}]({f})"]
        lines += ["", f"Full metrics: [`{r['id'].lower()}.json`]({r['id'].lower()}.json)"]
    path = RESULTS_DIR / "phase0_report.md"
    path.write_text("\n".join(lines) + "\n")
    return path, decision


def main(selected):
    results = []
    t0 = time.perf_counter()
    for tid in selected:
        print(f"\n=== {tid} ({TESTS[tid]}) ===", flush=True)
        t = time.perf_counter()
        results.append(importlib.import_module(TESTS[tid]).main())
        print(f"    ({time.perf_counter() - t:.0f} s)", flush=True)
    elapsed = time.perf_counter() - t0

    if set(selected) != set(TESTS):  # partial run: merge with saved results of the other tests
        for tid in TESTS:
            p = RESULTS_DIR / f"{tid.lower()}.json"
            if tid not in selected and p.exists():
                results.append(json.loads(p.read_text()))
        results.sort(key=lambda r: list(TESTS).index(r["id"]))

    path, decision = write_report(results, elapsed)
    print("\n=== Summary ===")
    for r in results:
        print(f"  {r['id']}  {r['status']:<4}  {r['name']}")
    print(f"  Go/no-go: {decision}")
    print(f"  Report: {path}")


if __name__ == "__main__":
    args = [a.upper() for a in sys.argv[1:]]
    unknown = [a for a in args if a not in TESTS]
    if unknown:
        sys.exit(f"Unknown test id(s): {unknown}. Choose from {list(TESTS)}.")
    main(args or list(TESTS))
