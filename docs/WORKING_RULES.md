# Working rules for agents and developers

**Goal.** The same `.mod` files as Dynare 7.2 under MATLAB/Octave, with `M_`, `oo_`, `options_` as Dynare leaves them. pydyn (the Python port, checkout
`/home/claude/work/pydyn-latest`) is developed alongside; its version of a function is often the quickest guide. Dynare's source: `/root/ref/dynare-7.2`.

## Results
- **Testing standard:** Octave mode (`JDYN_OCTAVE_EXACT=1`), Dynare's bugs reproduced (`replicate_dynare_bugs`), Octave's random numbers replayed. Users get the default mode: ordinary arithmetic, Dynare's bugs corrected.
- **No difference is "noise" on assertion.** Find the first divergence by comparing call by call from identical inputs, then fix it, or show by replay which operation differs. Never relax a tolerance.
- Exactness is a testing tool, not the goal: don't port a large method only for the last bit if an equivalent one is numerically the same. Prefer an existing Julia package.
- **Methods:** where Dynare picks a numerical method, JDyn runs it exactly, or an approved equivalent (documented; warned once per run where agreed), or refuses. Never a silent substitute. `docs/METHODS_AUDIT.md`.
- **Options:** honoured or refused, never ignored. MATLAB statements that JDyn cannot run follow pydyn's rule: skipped with a warning only if they provably don't write to `M_` or the parameters.
- **Believed Dynare bugs:** corrected by default, reproduced under `replicate_dynare_bugs`, with `dynare_bug(id, replicate)`, an entry in `JDynCore/src/dynare_bugs.jl` and the README section regenerated (`JDyn.dynare_bugs_markdown()`); pydyn's id if it has one. A new one is Jacob's decision: report it with Dynare's file and line.
- Every fix gets a test, against Octave's values where possible.

## Running things (2 cores, 8 GB; `source /root/jl/env.sh` first)
- `tools/dev/jr start`, then `tools/dev/jr 'code'` or `-f file.jl`: one Julia session that picks up edits. At most ONE Julia process per agent besides that; stop it when done.
- A few test files: `nice julia --project=. test/runtests.jl test_x.jl`, then `git checkout -- test/ref_parity`. Agents don't run the full suite or acceptance check: the main session does, one at a time.
- Single acceptance ids: `tools/setup/sweep.sh OUTDIR --ids ID ...`; name the earlier files of the same entry too if the file needs their results (`test/acceptance/manifest.tsv` has the entries).
- Octave: `GLIBC_TUNABLES=glibc.rtld.execstack=2 octave --no-gui --quiet file.m`, with `addpath /root/ref/dynare-7.2/matlab`. Work in a temporary folder, never in the reference store `/home/claude/accept_ref`.
- Don't reuse in a nested function a variable name of the enclosing function: Julia closures share it (this once made `oo_` contain itself).

## Git
- Work on your branch in your own clone; small commits with clear messages, pushed to `origin <branch>`. Never push `main`, never force-push, never delete branches.
- Finish with a short report: what was done and how it was checked, what is open and why, decisions needed. Don't claim a match you didn't see in the comparator's report.
