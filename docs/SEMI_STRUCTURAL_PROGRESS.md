# Progress note: port of the semi-structural tools (branch tool-semi; to be removed at the end)

- Done (25 Dec): src/semi_{parse,ols,gibbs,text,eval}.jl, registry entries, guide, scope file, test/test_semistructural.jl with test/ref_semi.
- Left: first run of the tests, the 32 acceptance files, README bug section from `JDyn.dynare_bugs_markdown()`.
- New suspicion in Dynare (not registered): a parameter called `i` (or `j`, `Inf`) in dyn_ols / sur: str2double('i') is a complex number.
