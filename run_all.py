"""Run every ledger step and print a summary table.  Usage: python run_all.py

Exits 0 if every step passes, 1 if any step reports a failed check or crashes.
"""
import glob, os, re, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
rows = []
bad = False
for path in sorted(glob.glob(os.path.join(here, "steps", "s*.py"))):
    r = subprocess.run([sys.executable, path], capture_output=True, text=True)
    out = r.stdout + r.stderr
    m = re.search(r"^--- (\S+): (\d+) checks, (.*)$", out, re.M)
    step = os.path.basename(path)
    if m:
        rows.append((m.group(1), step, int(m.group(2)), m.group(3)))
        if m.group(3) != "OK" or r.returncode != 0:
            bad = True
    else:
        rows.append(("?", step, 0, "CRASH"))
        bad = True
    fails = [l.strip() for l in out.splitlines() if "[FAIL]" in l]
    if fails:
        bad = True
    for f in fails:
        rows.append(("", "    " + f, "", ""))
print(f"{'step':6} {'script':42} {'checks':>6}  status")
for a, b, n, st in rows:
    print(f"{a:6} {b:42} {str(n):>6}  {st}")
sys.exit(1 if bad else 0)
