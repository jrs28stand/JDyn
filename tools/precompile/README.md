# Install-time compilation

A cold `dynare()` call is 60-99% compilation, and nearly all of that is JDyn's own code and its libraries, not the user's model
(`docs/BUILD_PERF.md`, section 11). JDyn therefore compiles, when it is installed, the methods that a corpus of Dynare's test files needs.
They are listed in `JDynWarm/src/precompile_statements.txt` (first half) and `src/precompile_statements.txt` (second half), one
`precompile(Tuple{...})` per line; the part after the line `#full` is compiled only with `JDYN_PRECOMPILE_WORKLOAD=full`.

A stale line costs nothing but the first call that needed it: results never depend on these lists. Names that Julia numbers are
stored by stem and rank or by source line (`JDynStart/src/statements.jl`), so the lists survive ordinary source changes;
`test/test_precompile_list.jl` fails when more than 3% have gone stale.

## Bringing the lists up to date (about an hour and a half)

After source changes that made statements stale or added features. Build at the default level, then

    D=/tmp/pc; P=tools/precompile; export PROBE_ONCE=1
    python3 bench/tier2/cold_probe.py $D/corpus $(cat $P/corpus_first.txt $P/corpus.txt)
    python3 bench/tier2/cold_probe.py $D/corpus --engine jdyn-octave $(cat $P/corpus_octave.txt)
    python3 $P/add.py $D/raw $D/corpus && julia --project=. $P/encode.jl --add $D/raw .

The methods of Julia's Base on its own types go to `JDynStart/src/precompile_statements.txt`: only a package without dependencies keeps their code.
Methods that a loaded image holds inferred but not compiled get a copy in the package that lists them (`own!` in `JDynStart/src/statements.jl`).

## Making the lists again (about 2.5 hours; needs the set-up of `tools/setup/setup.sh`)

Do this after adding features, or when the test above fails. In a separate checkout, with `source /root/jl/env.sh`:

1. Trace. Build with `JDYN_PRECOMPILE_WORKLOAD=order1` (so that the images hold none of the lists; delete
   `~/.julia/compiled/v1.12/JDyn*` first), then

       D=/tmp/pc; P=tools/precompile
       export JDYN_PRECOMPILE_WORKLOAD=order1 PROBE_ONCE=1
       python3 bench/tier2/cold_probe.py $D/first $(cat $P/corpus_first.txt)
       python3 bench/tier2/cold_probe.py $D/corpus $(cat $P/corpus.txt)
       python3 bench/tier2/cold_probe.py $D/corpus --engine jdyn-octave $(cat $P/corpus_octave.txt)

2. Choose: `python3 tools/precompile/select.py $D/raw $D/first $D/corpus`
3. Write: `julia --project=. tools/precompile/encode.jl $D/raw .` (with the source that was traced)
4. Build with the default level and compare `held_out.txt`, files that are never traced:
   `python3 bench/tier2/cold_probe.py $D/check $(cat $P/held_out.txt); python3 bench/tier2/cold_report.py $D/check/jdyn`

## Figures

`figures/jdyn.raw` and `figures/start.raw` hold the statements for the first figures (built-in writer) and reports of a session, traced over 16 files, 40 ms or more each
(44 statements, about 6 s of compilation; roughly 20 ms more at each `using JDyn`). To add them: `julia --project=. tools/precompile/encode.jl --add tools/precompile/figures .`

`ext/precompile_statements.txt` belongs to the Plots extension: what Julia compiles again because Plots is loaded (docs/RUNTIME_PERF.md, "Figures"), 150 ms or more in a trace
of twelve files with Plots loaded. Traces: `--trace-compile=FILE --trace-compile-timing`.
