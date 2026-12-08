# Precompilation workload. Without it the first dynare() call of a Julia session spends minutes compiling JDyn
# (the model loader, the MATLAB-subset interpreter, the steady-state solver, perturbation, moments, ...); code
# compiled while the package is precompiled is stored in the package image. No PrecompileTools dependency: the
# statements run under `jl_generating_output`, i.e. only while the image is built. The model is a small RBC whose
# preprocessor output (Dynare 7.2) is kept in src/precompile_fixture/, so no preprocessor is needed at that time;
# its generated functions are loaded into the package's own modules (_WorkloadModel, see model.jl).
#
# Split into two packages (docs/BUILD_PERF.md section 10): JDynCore runs the "order1" part below when it is precompiled;
# the JDyn wrapper package runs the "estimation" (and "full") part in its own precompile step, so the two compile in two
# processes one after the other instead of one process holding both (peak resident memory is the larger of the two).
#
# The environment variable JDYN_PRECOMPILE_WORKLOAD chooses how much runs (read when the package image is built):
#   "order1": load, steady state, first-order solution, IRFs and simulation;
#   "estimation" (default): order1 plus a posterior-mode estimation (e.mod: the same RBC with one observable, 80 simulated points,
#                 run in a temporary copy of the fixture because estimation writes <fname>/Output/*);
#   "full": estimation plus order 2, which loads Dynare's k-order library (native code) while precompiling;
#   "none": nothing; installs are quickest, the first dynare() of each session slowest.
_precompile_level() = lowercase(get(ENV, "JDYN_PRECOMPILE_WORKLOAD", "estimation"))
_precompile_off(level) = level in ("none", "0", "false", "off")
_precompile_fixture() = joinpath(@__DIR__, "precompile_fixture")      # w.mod preprocessed once (Dynare 7.2, output=second): no preprocessor needed

# JDynCore's own part: every level but "none" runs the order-1 workload (load, steady state, first-order solution, IRFs, simulation).
function _precompile_order1()
    fx = _precompile_fixture()
    try
        Logging.with_logger(Logging.NullLogger()) do
            ws = dynare(joinpath(fx, "w.mod"); output="second", _json_dir=joinpath(fx, "w", "model", "json"))
            set_param_value!(ws, "rho", 0.8)
            stoch_simul!(ws; order=1, irf=10, periods=300)
            steady!(ws)
            first_order(ws.model)
        end
    catch e
        @warn "JDynCore precompile workload failed" exception=(e, catch_backtrace())
    end
    nothing
end

# The level is checked here, before the function is called: calling `_precompile_order1` makes Julia infer its whole body
# (and so the call tree of dynare()) first, even if it returns at once; for "none" that was ~100 s of precompile.
ccall(:jl_generating_output, Cint, ()) == 1 && !_precompile_off(_precompile_level()) && Base.invokelatest(_precompile_order1)
