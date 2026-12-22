"""Where a cold dynare() call's time goes: for each file one fresh process under --trace-compile-timing (tier-2 staging and environment).
    python3 bench/tier2/cold_probe.py OUTDIR [--engine jdyn|jdyn-octave] ID [ID ...]
Writes OUTDIR/<engine>/<id>.json and .trace; cold_report.py reads them."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tier2_jdyn as J
args = sys.argv[1:]
eng = "jdyn"
if "--engine" in args:
    i = args.index("--engine"); eng = args[i + 1]; del args[i:i + 2]
out = Path(args[0]).resolve() / eng
entries = J.T._entries()
for tid in args[1:]:
    if tid not in entries:
        print("unknown id", tid); continue
    entry, mod = entries[tid]
    dest = out / (tid + ".json")
    if dest.exists():
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="cold_", dir="/var/tmp"))
    try:
        J.T._prepare(entry, mod, scratch)
        path = (scratch / "tests" / mod).resolve()
        r = subprocess.run(["julia", f"--project={J.REPO}", f"--trace-compile={dest.with_suffix('.trace')}", "--trace-compile-timing",
                            str(J.HERE / "cold_probe.jl"), str(path), str(dest)], capture_output=True, text=True, env={**J._env(eng, entry), **({"PROBE_ONCE": "1"} if "PROBE_ONCE" in os.environ else {})}, timeout=900, cwd=path.parent)
    except subprocess.TimeoutExpired:
        print(tid, "timeout"); continue
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print(eng, tid, dest.read_text().strip() if dest.exists() else r.stderr[-1500:], flush=True)
