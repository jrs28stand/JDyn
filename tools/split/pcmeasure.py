#!/usr/bin/env python3
"""pcmeasure.py LABEL PROJECT WORKLOAD [pkgs...] : run Pkg.precompile in PROJECT with JDYN_PRECOMPILE_WORKLOAD=WORKLOAD,
sampling /proc every 0.25 s. Reports wall time, per-julia-process peak RSS (VmHWM, from the last sample seen), the peak of the SUM of
resident sets of all julia processes, start/end times of each process (to see whether they overlap)."""
import sys, os, time, subprocess, re
label, proj, wl = sys.argv[1:4]
env = dict(os.environ, JDYN_PRECOMPILE_WORKLOAD=wl)
t0 = time.time()
p = subprocess.Popen(["nice", "julia", f"--project={proj}", "-e", "using Pkg; Pkg.precompile()"], env=env,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
procs = {}; peaksum = 0
def sample():
    global peaksum
    tot = 0; now = time.time() - t0
    for d in os.listdir("/proc"):
        if not d.isdigit(): continue
        try:
            cmd = open(f"/proc/{d}/cmdline").read()
            if "julia" not in cmd.split("\0")[0] and "bin/julia" not in cmd: continue
            st = open(f"/proc/{d}/status").read()
        except Exception: continue
        m = re.search(r"VmRSS:\s+(\d+)", st); h = re.search(r"VmHWM:\s+(\d+)", st)
        if not m: continue
        rss = int(m.group(1)) / 1024; hwm = int(h.group(1)) / 1024; tot += rss
        e = procs.setdefault(d, dict(start=now, cmd=cmd.replace("\0", " "), hwm=0))
        e["hwm"] = max(e["hwm"], hwm); e["end"] = now
    peaksum = max(peaksum, tot)
while p.poll() is None:
    sample(); time.sleep(0.25)
out = p.stdout.read(); wall = time.time() - t0
print(f"== {label}: rc={p.returncode} wall={wall:.1f}s peak_sum_rss={peaksum:.0f}MB")
others = [e for e in procs.values() if "compiled/v1.12/JDyn" not in e["cmd"]]
print(f"  ({len(others)} other julia/lld processes, max hwm {max([e['hwm'] for e in others] or [0]):.0f}MB)")
for d, e in procs.items():
    if "compiled/v1.12/JDyn" not in e["cmd"]: continue
    m = re.search(r"compiled/v1.12/(JDyn\w*)/", e["cmd"]); e["cmd"] = m.group(1) if m else e["cmd"]
    print(f"  pid {d} t={e['start']:.0f}-{e['end']:.0f}s hwm={e['hwm']:.0f}MB  {e['cmd'][:110]}")
print(re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", out)[-1500:])
