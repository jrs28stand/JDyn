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

@testset "complex standard deviations where invhess is not a covariance matrix (dynare_estimation_1.m)" begin
    # a Hessian with a negative diagonal element: hsd is imaginary, invhess complex, the standard deviations complex
    hh = [2.0 0.5 0.1; 0.5 -1.0 0.2; 0.1 0.2 3.0]
    ic = JDyn.dynare_inverse_hessian(hh)
    @test ic isa Matrix{ComplexF64}
    # Dynare's formula as written, hsd*hsd' with the conjugate transpose (for an imaginary hsd it is not the inverse of hh: kept as Dynare has it)
    hsd = sqrt.(complex.(diag(hh)))
    @test ic == inv(hh ./ (hsd * hsd')) ./ (hsd * hsd')
    sd = JDyn.dynare_std(ic)
    @test all(i -> sd[i] ≈ sqrt(complex(ic[i, i])), 1:3)
    # a positive definite Hessian gives the real inverse, the real standard deviations
    h2 = [2.0 0.5; 0.5 3.0]
    @test JDyn.dynare_inverse_hessian(h2) == JDyn.inverse_hessian(h2)
    @test all(x -> x isa Float64, JDyn.dynare_std(JDyn.inverse_hessian(h2)))
    # positive Hessian diagonal, inverse with a negative diagonal element: a real invhess, an imaginary standard deviation
    mode = JDyn.ModeResult([0.0, 0.0], ["a", "b"], 0.0)
    h3 = [1.0 1.0000000001; 1.0000000001 1.0]       # indefinite, diagonal positive
    JDyn._set_inv_hessian!(mode, h3)
    @test mode.inv_hessian === nothing
    @test mode.inv_hessian_dyn isa Matrix{Float64}
    sd3 = JDyn.dynare_std(mode.inv_hessian_dyn)
    @test sd3[1] isa ComplexF64 && real(sd3[1]) == 0 && imag(sd3[1]) > 0
end

@testset "Dynare's MH files: segments, MAT writer, GetPosteriorMeanVariance bug (b)" begin
    # posterior_sampler_core.m: 25 draws, files of 10 rows: files 1, 2 and the first 5 rows of file 3
    @test JDyn._mh_segments(25, 10, 1, 1) == [(1, 10, 10, 0), (2, 10, 10, 0), (3, 5, 5, 0)]
    # appending 7 draws to a file of 4 rows (max 10): 6 rows in the first, 1 in the next
    @test JDyn._mh_segments(7, 10, 5, 3) == [(3, 10, 6, 4), (4, 1, 1, 0)]
    @test JDyn._mh_segments(0, 10, 1, 1) == []
    # the ordered level-5 writer: variables and struct fields keep their order
    d = mktempdir(); f = joinpath(d, "a.mat")
    JDyn.mat5_write(f, "x2" => [1.0 2.0; 3.0 4.0], "S" => JDyn.MatStruct("b" => 1.0, "a" => UInt32.([1, 2, 3])), "s" => "hi")
    ks = [k for k in keys(MAT.matread(f))]
    @test sort(ks) == ["S", "s", "x2"]
    r = MAT.matread(f)
    @test r["x2"] == [1.0 2.0; 3.0 4.0] && r["s"] == "hi"
    @test collect(keys(r["S"])) |> sort == ["a", "b"]
    # a file whose kept part is one draw: Dynare adds sum(x2)' (a scalar) to every element of the mean; corrected by default
    draws = reshape(Float64[1, 3, 5, 7, 2, 4, 6, 8], 1, 4, 2)      # 1 chain, 4 draws, 2 parameters
    mc = JDyn.MCMCResult(draws, zeros(1, 4), [1.0], ["a", "b"], zeros(1, 2), 0.0, trues(1, 4))
    mb = 32                                                         # ceil(32 / (npar + 2) / 8) = 1 draw per file
    mu, V = JDyn._mh_mean_variance(mc; maxbytes=mb)
    @test mu ≈ [4.0, 5.0]
    # replicate_dynare_bugs: the mean stays the scalar the running sums of sum(x2)' give (a running mean of the sums over the parameters)
    mub, _ = JDyn._mh_mean_variance(mc; maxbytes=mb, bugs=true)
    @test mub isa Float64 && mub ≈ (3 + 7 + 11 + 15) / 4
    # files of more than one draw: the two agree
    @test JDyn._mh_mean_variance(mc; maxbytes=1e8, bugs=true)[1] ≈ [4.0, 5.0]
end

@testset "record-and-replay of unseeded Octave generators (randg)" begin
    f = joinpath(@__DIR__, "data", "replay_prior_t2.txt")
    first = JDyn.ReplayRecording(f).calls[1]
    @test first.fn in ("randg", "rande")
    # no recording active: numbers of a Julia generator, deterministic after replay_seed!
    JDyn.replay_seed!(1); a = JDyn.gamrnd(2.0, 3.0); JDyn.replay_seed!(1); @test a == JDyn.gamrnd(2.0, 3.0)
    # the recording gives its numbers in order and checks the calls
    JDyn.replay_using(f) do rec
        c = rec.calls[1]
        if c.fn == "randg"
            sz = c.args[2] isa Matrix ? Int.(vec(c.args[2])) : nothing
            @test vec(JDyn.replay_randg(c.args[1], sz isa Vector ? Tuple(sz) : nothing, "double")) == vec(c.out)
        else
            @test vec(JDyn.replay_rande(Int.(vec(c.args[1])))) == vec(c.out)
        end
        @test rec.pos == 1
        # a call that differs from the next recorded one is refused
        nxt = rec.calls[2]
        bad = nxt.fn == "randg" ? () -> JDyn.replay_rande((1, 1)) : () -> JDyn.replay_randg(12345.0, (1, 1), "double")
        @test_throws JDyn.ReplayError bad()
    end
    @test JDyn.replay_current() === nothing
end

@testset "solve_algo=2: solve1.m / lnsrch1.m" begin
    fun(x) = [x[1]^2 + x[2] - 3, x[1] + x[2]^2 - 5]
    jac(x) = [2x[1] 1.0; 1.0 2x[2]]
    x, err = JDyn._dynare_solve1(fun, jac, [1.0, 1.0], 1:2, 1:2; tolf=1e-10, tolx=1e-12, maxit=50)
    @test !err && isapprox(x, [1.0, 2.0]; atol=1e-10)
    # the initial guess is a solution: errorflag false, x unchanged
    x0, err0 = JDyn._dynare_solve1(fun, jac, [1.0, 2.0], 1:2, 1:2; tolf=1e-10, tolx=1e-12, maxit=50)
    @test !err0 && x0 == [1.0, 2.0]
    # no solution (x^2 + 1 = 0): Dynare reports an error, no exception
    _, err1 = JDyn._dynare_solve1(x -> [x[1]^2 + 1], x -> reshape([2x[1]], 1, 1), [1.0], 1:1, 1:1; tolf=1e-10, tolx=1e-12, maxit=50)
    @test err1
    # the steady-state solver of dynare_solve routes algo 2 through it (same solution as the default solver)
    xs, ok, = JDyn._dynare_solve(fun, jac, [1.0, 1.0]; tolf=1e-10, tolx=1e-12, maxit=50, algo=2)
    @test ok && isapprox(xs, [1.0, 2.0]; atol=1e-9)
end
