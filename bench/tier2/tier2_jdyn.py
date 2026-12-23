#!/usr/bin/env python3
"""Tier-2 timing of JDyn, following pydyn's protocol (pydyn checkout: bench/tier2.py; its helpers are imported, not copied).

    python3 bench/tier2/tier2_jdyn.py prepare                                   # load JDyn once, untimed (precompile); run before `run`
    python3 bench/tier2/tier2_jdyn.py run    [--engines jdyn jdyn-octave] [--only SUBSTR ...] [--ignore-load] [--max-files N]
                                           [--rng octave|julia]
    python3 bench/tier2/tier2_jdyn.py report

Engines
  jdyn         JDyn's default user path: default arithmetic, Dynare's bugs corrected.
  jdyn-octave  Octave mode (JDYN_OCTAVE_EXACT=1) with Dynare's bugs reproduced (replicate_dynare_bugs=true): the acceptance standard.

Both engines draw Octave's random numbers by default (random, particle_rng, mcmc_rng = :octave, as the acceptance worker), so
that a file whose own checks depend on the draws runs as it does under Dynare; `--rng julia` times with JDyn's own streams.

Per file and engine, one fresh `julia --project=<repo>` process (bench/tier2/t2_worker.jl): the process start -> `using JDyn` time
(`load_s`), the cold first `JDyn.dynare()` call, and warm repeats in the same process (5 if the cold call took at most 60 s, else 2;
the report gives the median), each call split into the preprocessor (`run_preprocessor`, a timing hook that is off by default) and
the rest.  JULIA_NUM_THREADS / OMP / OPENBLAS / MKL = 1.  The scratch folder is prepared by pydyn's `prepare_scratch` from Dynare
7.2's tests; predecessors' outputs come from the Octave reference store.  Results: <results>/<engine>/<test id>.json, resumable (a
file whose json exists is skipped; delete it to re-run).  The runner refuses to start while the 1-minute load average exceeds
--max-load (default 0.6, pydyn's value) unless --ignore-load is given.  Octave numbers are NOT re-timed: the report reads pydyn's
9 Dec Octave timings.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PYDYN_BENCH = Path(os.environ.get("PYDYN_BENCH", "/home/claude/work/pydyn-latest/bench"))
RESULTS_ROOT = PYDYN_BENCH / "results"
SELECTION_DIR = Path(os.environ.get("T2_SELECTION_DIR", RESULTS_ROOT / "tier2-2026-12-09"))      # selection.json + octave/
PYDYN_DIR = Path(os.environ.get("T2_PYDYN_DIR", RESULTS_ROOT / "tier2-2026-12-16b"))             # pydyn's latest results
DEFAULT_OUT = Path(os.environ.get("T2_OUT", "/home/claude/tier2-jdyn-2026-12-17"))

# environment of the helpers, before they are imported (they read it at import time)
os.environ.setdefault("DYNARE_SRC", "/root/ref/dynare-7.2")
os.environ.setdefault("PYDYN_ACCEPT_REF", "/home/claude/accept_ref/accept_ref")
sys.path.insert(0, str(PYDYN_BENCH))
import tier2 as T  # noqa: E402   (pydyn's harness: _entries, _prepare, THREADS, WARM_*, relid)

ENV = {
    "PATH": "/root/jl/env/bin:" + os.environ.get("PATH", ""),
    "JULIA_PKG_SERVER": "",
    "DYNARE_PREPROCESSOR": os.environ.get("DYNARE_PREPROCESSOR", "/root/ref/pp-standalone/src/dynare-preprocessor"),
    "JDYN_REF": os.environ.get("JDYN_REF", "/home/claude/work/pydyn-latest/reference"),
    "GKSwstype": "100",
}          # no JULIA_HEAP_SIZE_HINT (`_env` drops env.sh's): users have none, and with 1500M the garbage collector took up to 80% of a run
VARIANTS = {"jdyn": {"JDYN_OCTAVE_EXACT": "0", "T2_REPLICATE": "0"},
            "jdyn-octave": {"JDYN_OCTAVE_EXACT": "1", "T2_REPLICATE": "1"},
            # default path with every run building its model afresh, as after an edit of the model block. Not the comparison with
            # pydyn: pydyn keeps compiled models too (pydyn/model.py, a cache on disk), so its warm runs compare with `jdyn`
            "jdyn-nocache": {"JDYN_OCTAVE_EXACT": "0", "T2_REPLICATE": "0", "JDYN_MODEL_CACHE": "0"}}


def _env(variant, entry, rng="octave"):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("JDYN_", "PYDYN_", "T2_")) and k != "JULIA_HEAP_SIZE_HINT"}
    env.update(ENV)
    env.update(T.THREADS)
    env["JULIA_NUM_THREADS"] = "1"
    for k, v in VARIANTS[variant].items():
        if k.startswith("JDYN_"):
            env[k] = v
    env["T2_REPLICATE"] = VARIANTS[variant]["T2_REPLICATE"]
    env["JDYN_OCTAVE_EXACT"] = VARIANTS[variant]["JDYN_OCTAVE_EXACT"]
    env["T2_RNG"] = rng
    if entry.get("dynare_args"):
        env["T2_ARGS"] = json.dumps(list(entry["dynare_args"]))
    env.update(entry.get("env", {}))
    return env


def prepare(a):
    """Load JDyn once, untimed: the first `using JDyn` after a source change precompiles (minutes), which must not land in a timing."""
    env = _env("jdyn", {})
    t = time.time()
    r = subprocess.run(["julia", f"--project={REPO}", "-e", "using JDyn; println(\"JDyn loaded\")"], env=env, capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr[-1500:], f"({time.time() - t:.0f} s, rc {r.returncode})")
    raise SystemExit(r.returncode)


def _run_one(variant, entry, mod, scratch, timeout, rng):
    path = (scratch / "tests" / mod).resolve()
    outfile = scratch / "t2_jdyn.json"
    t = time.time()
    try:
        r = subprocess.run(["julia", f"--project={REPO}", str(HERE / "t2_worker.jl"), str(path), str(outfile), str(T.WARM_THRESHOLD),
                            str(T.WARM_SHORT), str(T.WARM_LONG)],
                           capture_output=True, text=True, timeout=timeout, env=_env(variant, entry, rng), cwd=str(path.parent),
                           start_new_session=True)
        status, log = ("ok" if r.returncode == 0 else "error"), r.stdout[-1500:] + r.stderr[-2500:]
    except subprocess.TimeoutExpired:
        status, log = "timeout", "timeout"
    wall = time.time() - t
    res = {"status": status, "process_wall_s": wall, "warm": []}
    if outfile.exists():
        d = json.loads(outfile.read_text())
        msg = d.pop("message", None)
        res.update(d)
        if "cold" in d:
            res["status"] = "ok"
            if status == "timeout":
                res["note"] = "process timed out after the cold call; warm repeats incomplete"
            if msg:
                res["warm_error"] = msg
        else:                                   # the cold call itself failed: the worker's status (error / refused) and message
            res["status"] = "timeout" if status == "timeout" else d.get("status", "error")
            res["log"] = msg or log
    else:
        res["status"] = status if status != "ok" else "error"
        res["log"] = log
    return res


def run(a):
    out = Path(a.out)
    sel = json.loads((SELECTION_DIR / "selection.json").read_text())["files"]
    if a.max_files:
        sel = sel[:a.max_files]
    entries = T._entries()
    load1 = os.getloadavg()[0]
    if load1 > a.max_load and not a.ignore_load:
        raise SystemExit(f"load average {load1:.2f} > {a.max_load}: the protocol needs an idle machine (--ignore-load to override)")
    if load1 > a.max_load:
        print(f"WARNING: load average {load1:.2f} > {a.max_load}, running anyway (--ignore-load); timings are not protocol-grade", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(SELECTION_DIR / "selection.json", out / "selection.json")
    for c in sel:
        tid = c["id"]
        if a.only and not any(o in tid for o in a.only):
            continue
        entry, mod = entries[tid]
        for eng in a.engines:
            dest = out / eng / (tid + ".json")
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            scratch = Path(tempfile.mkdtemp(prefix="t2j_", dir="/var/tmp"))
            try:
                T._prepare(entry, mod, scratch)
                res = _run_one(eng, entry, mod, scratch, a.timeout, a.rng)
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
            res.update(id=tid, engine=eng, loadavg_before=load1, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            tmp = dest.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(res, indent=1))
            os.replace(tmp, dest)
            cold = res.get("cold", {}).get("call_s")
            print(f"{time.strftime('%H:%M:%S')} {eng:11s} {res['status']:8s} {tid}  load {res.get('load_s', float('nan')):.1f}  "
                  f"cold call {cold if cold is None else round(cold, 2)}  warm n={len(res['warm'])}  wall {res['process_wall_s']:.1f}",
                  flush=True)
            load1 = os.getloadavg()[0]
    print("DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------------ report
def _med(xs):
    return statistics.median(xs) if xs else None


def _cell(res, kind):
    if not res or res.get("status") != "ok" or "cold" not in res:
        return None
    if kind == "cold":
        return res["cold"]["call_s"]
    if kind == "warm":
        return _med([w["call_s"] for w in res["warm"]])
    return _med([w["compute_s"] for w in res["warm"]])


def _load(p):
    return json.loads(p.read_text()) if p.exists() else None


def _f(x):
    return "" if x is None else (f"{x:.2f}" if x < 100 else f"{x:.0f}")


def _x(num, den):
    return num / den if num and den else None


def _fx(x):
    return "" if x is None else f"{x:.2f}"


def _gm(xs):
    xs = [x for x in xs if x]
    return statistics.geometric_mean(xs) if xs else None


def report(a):
    out, pyd = Path(a.out), Path(a.pydyn_dir)
    sel = json.loads((SELECTION_DIR / "selection.json").read_text())["files"]
    engines = [e for e in VARIANTS if (out / e).is_dir()]
    pyeng = {"jdyn": "pydyn", "jdyn-octave": "pydyn-octave", "jdyn-nocache": "pydyn"}
    rows = []
    for c in sel:
        r = {"octave": _load(SELECTION_DIR / "octave" / (c["id"] + ".json"))}
        for e in engines:
            r[e] = _load(out / e / (c["id"] + ".json"))
            r[pyeng[e]] = _load(pyd / pyeng[e] / (c["id"] + ".json"))
        rows.append((c, r))
    L = ["# Tier-2 timing: JDyn vs Dynare 7.2 / Octave 8.4, with pydyn's ratios alongside", "",
         f"Seconds, single-threaded BLAS/OpenMP/Julia. Octave: pydyn's 9 Dec timings (`{SELECTION_DIR.name}/octave`), not re-timed here. "
         f"pydyn: `{pyd.name}`. `cold` = the first `dynare` call of a fresh process (Julia: includes JIT compilation; the process start and "
         "`using JDyn` time is the separate `load` column); `warm` = median of the repeats in the same process (5 if cold <= 60 s, else 2); "
         "`x` = Octave / port (above 1: the port is faster). `pre` = the warm call's share in the preprocessor. "
         "`pydyn x` = pydyn's own warm ratio on the same path. A **flag** marks a file where JDyn's warm ratio is below half of "
         "pydyn's: such a file likely has an avoidable cost (cross-check rule).", ""]
    titles = {"jdyn": "JDyn's default path (default arithmetic, Dynare's bugs corrected): what users run",
              "jdyn-octave": "JDyn in Octave mode (JDYN_OCTAVE_EXACT=1), Dynare's bugs reproduced: the acceptance standard",
              "jdyn-nocache": "JDyn's default path without its model cache (JDYN_MODEL_CACHE=0): repeat runs after an edit of the model. pydyn's warm runs do use its own cache, so compare those with the first table"}
    for e in engines:
        pe = pyeng[e]
        L += [f"## {titles[e]}", "", f"| file | Octave cold | Octave warm | load | {e} cold | cold x | {e} warm | warm x | pre (warm) | pydyn cold x | pydyn warm x | JDyn/pydyn warm x | flag |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        cx, wx, pcx, pwx, wex, pwex = [], [], [], [], [], []
        both = []
        flagged, problems = [], []
        for c, r in rows:
            oc, ow = _cell(r["octave"], "cold"), _cell(r["octave"], "warm")
            jc, jw = _cell(r[e], "cold"), _cell(r[e], "warm")
            pc, pw = _cell(r[pe], "cold"), _cell(r[pe], "warm")
            jpre = _med([w["pre_s"] for w in r[e]["warm"]]) if r[e] and r[e].get("warm") else None
            x_c, x_w = _x(oc, jc), _x(ow, jw)
            px_c, px_w = _x(oc, pc), _x(ow, pw)
            rel = _x(x_w, px_w)
            flag = ""
            if rel is not None and rel < 0.5:
                flag = "FLAG"
                flagged.append((c["id"], x_w, px_w))
            if r[e] and r[e].get("status") != "ok":
                flag = r[e].get("status", "")
                problems.append((c["id"], r[e]))
            elif r[e] is None:
                flag = "not run"
            if x_c: cx.append(x_c)
            if x_w: wx.append(x_w)
            if px_c: pcx.append(px_c)
            if px_w: pwx.append(px_w)
            if x_w and px_w: both.append((x_w, px_w))
            ld = (r[e] or {}).get("load_s")
            L.append(f"| `{c['id']}` | {_f(oc)} | {_f(ow)} | {'' if ld is None else f'{ld:.1f}'} | {_f(jc)} | {_fx(x_c)} | {_f(jw)} | {_fx(x_w)} | {_f(jpre)} | {_fx(px_c)} | {_fx(px_w)} | {_fx(rel)} | {flag} |")
        L += ["", "Geometric means of x over the files with both numbers:", ""]
        for name, xs, pxs in (("cold", cx, pcx), ("warm", wx, pwx)):
            if xs:
                L.append(f"- {name}: **{_gm(xs):.1f}x** over {len(xs)} files (JDyn faster on {sum(x > 1 for x in xs)}; range {min(xs):.2f}x to {max(xs):.0f}x)"
                         f"; pydyn on the same path: **{_gm(pxs):.1f}x** over {len(pxs)} files")
        if both:
            L.append(f"- warm, files where both JDyn and pydyn have a number ({len(both)}): JDyn **{_gm([b[0] for b in both]):.1f}x**, pydyn **{_gm([b[1] for b in both]):.1f}x**")
        L += [""]
        if flagged:
            L += ["Flagged (JDyn warm ratio < half of pydyn's):", ""] + [f"- `{i}`: JDyn {x:.2f}x vs pydyn {p:.2f}x" for i, x, p in flagged] + [""]
        if problems:
            L += ["Runs with a problem (status; message):", ""]
            L += [f"- `{i}`: {r.get('status')}; {(r.get('warm_error') or r.get('message') or r.get('log') or '')[:200]!r}" for i, r in problems] + [""]
    for e in engines:                      # warm-repeat failures on files that are otherwise ok
        for c, r in rows:
            if r[e] and r[e].get("status") == "ok" and r[e].get("warm_error"):
                L.append(f"- `{c['id']}` ({e}): warm repeat failed, cold time stands: {r[e]['warm_error'][:200]!r}")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.set_defaults(func=prepare)
    r = sub.add_parser("run")
    r.add_argument("--out", default=str(DEFAULT_OUT))
    r.add_argument("--engines", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    r.add_argument("--only", nargs="*")
    r.add_argument("--rng", default="octave", choices=["octave", "julia"], help="random numbers of both engines (default: Octave's)")
    r.add_argument("--max-files", type=int, default=0)
    r.add_argument("--timeout", type=int, default=3600)
    r.add_argument("--max-load", type=float, default=0.6)
    r.add_argument("--ignore-load", action="store_true", help="run although the load average is above --max-load (timings then not protocol-grade)")
    r.set_defaults(func=run)
    p = sub.add_parser("report")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--pydyn-dir", default=str(PYDYN_DIR))
    p.set_defaults(func=report)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
