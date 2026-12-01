# Precompilation workload. Without it the first dynare() call of a Julia session spends minutes compiling JDyn
# (the model loader, the MATLAB-subset interpreter, the steady-state solver, perturbation, moments, ...); code
# compiled while the package is precompiled is stored in the package image. No PrecompileTools dependency: the
# statements run under `jl_generating_output`, i.e. only while the image is built. The model is a small RBC whose
# preprocessor output (Dynare 7.2) is kept in src/precompile_fixture/, so no preprocessor is needed at that time;
# its generated functions are loaded into the package's own modules (_WorkloadModel, see model.jl).
#
# The environment variable JDYN_PRECOMPILE_WORKLOAD chooses how much runs (read when the package image is built):
#   "order1": load, steady state, first-order solution, IRFs and simulation;
#   "estimation" (default): order1 plus a posterior-mode estimation (e.mod: the same RBC with one observable, 80 simulated points,
#                 run in a temporary copy of the fixture because estimation writes <fname>/Output/*);
#   "full": estimation plus order 2, which loads Dynare's k-order library (native code) while precompiling;
#   "none": nothing; installs are quickest, the first dynare() of each session slowest.
function _precompile_workload()
    level = lowercase(get(ENV, "JDYN_PRECOMPILE_WORKLOAD", "estimation"))
    level in ("none", "0", "false", "off") && return nothing
    fx = joinpath(@__DIR__, "precompile_fixture")      # w.mod preprocessed once (Dynare 7.2, output=second): no preprocessor needed
    try
        Logging.with_logger(Logging.NullLogger()) do
            ws = dynare(joinpath(fx, "w.mod"); output="second", _json_dir=joinpath(fx, "w", "model", "json"))
            set_param_value!(ws, "rho", 0.8)
            stoch_simul!(ws; order=1, irf=10, periods=300)
            level == "full" && stoch_simul!(ws; order=2, irf=5, periods=300)
            steady!(ws)
            first_order(ws.model)
            if level in ("estimation", "full")
                mktempdir() do d
                    for f in ("e.mod", "e_data.m"); cp(joinpath(fx, f), joinpath(d, f)); end
                    # the model's generated files stay in the fixture: files included from a deleted temp dir would make the image stale
                    dynare(joinpath(d, "e.mod"); output="second", _json_dir=joinpath(fx, "e", "model", "json"))
                end
            end
        end
    catch e
        @warn "JDyn precompile workload failed" exception=(e, catch_backtrace())
    end
    nothing
end

# The level is checked here, before the function is called: calling `_precompile_workload` makes Julia infer its whole body
# (and so the call tree of dynare()) first, even if it returns at once; for "none" that was ~100 s of precompile.
_precompile_level() = lowercase(get(ENV, "JDYN_PRECOMPILE_WORKLOAD", "estimation"))
ccall(:jl_generating_output, Cint, ()) == 1 && !(_precompile_level() in ("none", "0", "false", "off")) && Base.invokelatest(_precompile_workload)
