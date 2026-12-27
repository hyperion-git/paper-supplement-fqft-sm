"""Run the ledger steps, each in its own process, and print a summary table.

Usage:  python run_all.py                 # every step, one process at a time
        python run_all.py -j 4            # four steps at a time (each step needs up to about 250 MB of memory)
        python run_all.py -j 4 s41 s6     # only the steps whose file name starts with one of the given prefixes

A step counts as OK only if it exits with 0, prints its summary line with at least one check, reports no failed check and
leaves no control undetected. The script exits with 0 if every step is OK, and with 1 otherwise. Files in steps/ that start with an
underscore are shared helpers, not steps.
"""
import argparse, glob, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))


def run(path):
    t0 = time.time()
    r = subprocess.run([sys.executable, path], capture_output=True, text=True)
    out = r.stdout + r.stderr
    m = None
    for m in re.finditer(r"^--- (\S+): (\d+) checks, (.*)$", out, re.M):
        pass                                                    # the last summary line is the one of the step itself
    bad = [line.strip() for line in out.splitlines()
           if "[FAIL]" in line or "[CTRL SURVIVED]" in line or "control SURVIVED" in line]
    if m is None:
        name, n, state = "?", 0, f"CRASH (exit {r.returncode})"
        bad += out.strip().splitlines()[-3:]
    else:
        name, n, state = m.group(1), int(m.group(2)), m.group(3)
        if r.returncode != 0 and state == "OK":
            state = f"exit {r.returncode}"
        if bad and state == "OK":
            state = f"{len(bad)} FAILED"
        if n == 0 and state == "OK":
            state = "NO CHECKS"
    return name, os.path.basename(path), n, time.time() - t0, state, bad


def main():
    ap = argparse.ArgumentParser(description="Run the ledger steps and print a summary table.")
    ap.add_argument("prefix", nargs="*", help="run only the steps whose file name starts with one of these prefixes")
    ap.add_argument("-j", "--jobs", type=int, default=1, help="number of steps to run at the same time (default 1)")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(HERE, "steps", "s*.py")))
    if args.prefix:
        unknown = [x for x in args.prefix if not any(os.path.basename(p).startswith(x) for p in paths)]
        if unknown:
            sys.exit(f"no step starts with: {', '.join(unknown)}")
        paths = [p for p in paths if os.path.basename(p).startswith(tuple(args.prefix))]
    if not paths:
        sys.exit("no step matches")

    rows = {}
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        jobs = {pool.submit(run, p): p for p in paths}
        for k, job in enumerate(as_completed(jobs), 1):
            rows[jobs[job]] = row = job.result()
            print(f"[{k}/{len(paths)}] {row[1]}: {row[2]} checks, {row[4]} ({row[3]:.0f} s)", file=sys.stderr, flush=True)

    print(f"{'step':6} {'script':42} {'checks':>6} {'sec':>5}  status")
    for p in paths:
        name, script, n, dt, state, bad = rows[p]
        print(f"{name:6} {script:42} {n:>6} {dt:>5.0f}  {state}")
        for line in bad:
            print("           " + line)
    not_ok = sum(r[4] != "OK" for r in rows.values())
    print(f"TOTAL  {len(rows)} steps, {sum(r[2] for r in rows.values())} checks, {not_ok} steps not OK")
    sys.exit(1 if not_ok else 0)


if __name__ == "__main__":
    main()
