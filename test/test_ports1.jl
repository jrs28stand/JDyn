# ports1 (docs/PORTS1_PROGRESS.md): filter_initial_state with the diffuse filter; weak-key caches release their keys.
using Test; include("common.jl")
using Random

quiet(f) = with_logger(f, NullLogger())

@testset "filter_initial_state with the diffuse filter (Dynare applies T twice; corrected by default)" begin
    src = read(joinpath(REF, "sd_ur.mod"), String)
    blk = "filter_initial_state;\ng(0) = 0.3;\ny(0) = 1.0;\nend;\nsteady;"
    txt = replace(src, "@#if CASE == 1\nsteady;" => "@#if CASE == 1\n" * blk)
    @test txt != src
    d = mktempdir()
    write(joinpath(d, "sd_ur.mod"), txt)
    cp(joinpath(REF, "est_ur_data.m"), joinpath(d, "est_ur_data.m"))
    m = quiet(() -> JDyn.Model(JDyn.run_preprocessor(joinpath(d, "sd_ur.mod"); extra_args=["-DCASE=1"])))
    for algo in (3, 4)
        good = quiet(() -> JDyn.smooth(m; kalman_algo=algo))
        bug = quiet(() -> JDyn.smooth(m; kalman_algo=algo, replicate_dynare_bugs=true))
        @test good.diffuse_periods > 0
        # corrected: T a0 is the first forecast and a0 the period-0 state: the transition identity holds from period 1
        @test maximum(values(JDyn.check_smoother(good))) < 1e-9
        # Dynare: T applied twice (algo 3: the forecast is T T a0 and the period-0 state T a0)
        @test JDyn.check_smoother(bug)["transition"] > 1e-3
        @test maximum(abs.(good.init_state .- bug.init_state)) > 1e-3
    end
    g3 = quiet(() -> JDyn.smooth(m; kalman_algo=3))
    g4 = quiet(() -> JDyn.smooth(m; kalman_algo=4))
    @test maximum(abs.(g3.smoothed .- g4.smoothed)) < 1e-8
    @test maximum(abs.(g3.init_state .- g4.init_state)) < 1e-8
end

# A WeakKeyDict whose value reaches its key keeps the key alive for ever (the _PF_HOST_WS leak of docs/MEMSAVE.md).
const _PORTS_RHO = joinpath(@__DIR__, "obc")
function _ports_probe(which::Symbol)
    m = load_copy(joinpath(_PORTS_RHO, "obc_zlb.mod"); output="second")
    ob = JDyn.Occbin(m)
    S = randn(MersenneTwister(1), 30, m.n_exo) .* 0.02
    if which == :obc_system
        JDyn.obc_system(ob; horizon=20)
    elseif which == :regime
        JDyn.obc_hor_simulate(JDyn.obc_ho_regime(ob; order=1, horizon=20, check_ahead=20), S)
        JDyn._regime_setup(ob)
    elseif which == :obc_ho
        JDyn.simulate(ob, S; obc_method=:news, obc_order=2, obc_horizon=20, check_ahead_periods=20, periods=30)
    elseif which == :rules
        JDyn.simulate(ob, S; periods=30)
    elseif which == :streams
        JDyn._streams(m)
    end
    (WeakRef(ob), WeakRef(m))
end
@testset "caches keyed weakly release their keys: $which" for which in (:obc_system, :regime, :obc_ho, :rules, :streams)
    w = _ports_probe(which)
    for _ in 1:3
        GC.gc(true)
    end
    @test w[1].value === nothing
    @test w[2].value === nothing
end
