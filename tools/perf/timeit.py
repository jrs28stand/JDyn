#!/usr/bin/env python3
"""timeit.py LABEL cmd... : run cmd, print one line 'LABEL wall=.. cpu=.. maxrss_MB=..' (max RSS of any descendant) and append to $TIMEIT_LOG."""
import sys, os, time, resource, subprocess
label = sys.argv[1]; cmd = sys.argv[2:]
la = open("/proc/loadavg").read().split()[0]
other = subprocess.run("pgrep -fc julia", shell=True, capture_output=True, text=True).stdout.strip()
t = time.time()
r = subprocess.call(cmd)
wall = time.time() - t
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
line = f"{label} rc={r} wall={wall:.1f}s cpu={ru.ru_utime+ru.ru_stime:.1f}s maxrss={ru.ru_maxrss/1024:.0f}MB loadavg_at_start={la} julia_procs_at_start={other}"
print(line, flush=True)
open(os.environ.get("TIMEIT_LOG", "/tmp/timeit.log"), "a").write(line + "\n")
