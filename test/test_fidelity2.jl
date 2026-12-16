# fidelity2 (docs/FIDELITY2_PROGRESS.md): Octave mode extended (OSR objective, DSGE-VAR likelihood: test_optimal_policy.jl and
# test_dsge_var.jl), the smoother's compute_Pinf_Pstar in decision-rule order, the Octave-mode model translation.
include("common.jl")

function fid2_load(dir, mod; octave=true, drop=nothing)
    d = mktempdir()
    txt = read(joinpath(dir, mod * ".mod"), String)
    drop === nothing || (txt = first(txt, something(findfirst(drop, txt), length(txt) + 1)[1] - 1))     # cut the file there
    write(joinpath(d, mod * ".mod"), txt)
    prev = JDyn.set_octave_exact!(octave)
    try
        with_logger(NullLogger()) do
            JDyn.load(joinpath(d, mod * ".mod"))
        end
    finally
        JDyn.set_octave_exact!(prev)
    end
end

@testset "compute_Pinf_Pstar in decision-rule order (DsgeSmoother.m)" begin
    m = fid2_load(joinpath(DYNARE_SRC, "tests", "filter_step_ahead"), "trend_cycle_decomposition"; octave=false)
    sol = JDyn.first_order(m)
    G, H = Matrix{Float64}(sol.G), Matrix{Float64}(sol.H)
    ov = JDyn.dr_ordering(m.lead_lag_incidence)[1]
    iv = invperm(ov)
    Q = Matrix{Float64}(I, m.n_exo, m.n_exo)
    mf = [m.ie["y"]]
    Ps, Pi = JDyn._pinf_pstar_dr(m, mf, G, H, Q, 1 + 1e-6)
    PsD, PiD = JDyn.compute_Pinf_Pstar(iv[mf], G[ov, ov], H[ov, :], Q, 1 + 1e-6)
    @test Ps == PsD[iv, iv] && Pi == PiD[iv, iv]
    # the double unit root (yp, mu): both diffuse states are kept, as by Dynare
    @test count(>(0.5), eigvals(Symmetric(Pi))) == 2
end

@testset "Octave-mode translation of the MATLAB model files" begin
    # long expressions: the preprocessor's temporaries paren32_tmp_var_k (stochastic_simulations/example2long)
    d = joinpath(DYNARE_SRC, "tests", "stochastic_simulations")
    if isfile(joinpath(d, "example2long.mod"))
        mo = fid2_load(d, "example2long"; drop="if ~isfile")
        mj = fid2_load(d, "example2long"; octave=false, drop="if ~isfile")
        y = 1.0 .+ 0.01 .* (1:mj.n_endo)
        @test isdefined(mo.fns.mod, :__mnormcdf) && !isdefined(mj.fns.mod, :__mnormcdf)      # the translated functions are in use
        r1 = JDyn.static_resid(mo, y); r2 = JDyn.static_resid(mj, y)
        @test isapprox(r1, r2; rtol=1e-12, atol=1e-12)
    end
    # external functions cannot be translated: the Julia output is kept (no UndefVarError TEF_0)
    d = joinpath(DYNARE_SRC, "tests", "external_function")
    if isfile(joinpath(d, "no_deriv_given.mod"))
        dd = mktempdir()
        for f in readdir(d); isfile(joinpath(d, f)) && cp(joinpath(d, f), joinpath(dd, f)); end
        prev = JDyn.set_octave_exact!(true)
        ws = try
            with_logger(NullLogger()) do
                # no_deriv_given loads benchmark's results (a load of a missing file stops, as in Octave): run benchmark first,
                # as Dynare's test list does
                JDyn.dynare(joinpath(dd, "benchmark.mod"))
                JDyn.dynare(joinpath(dd, "no_deriv_given.mod"))
            end
        finally
            JDyn.set_octave_exact!(prev)
        end
        @test ws isa JDyn.DynareWorkspace
    end
end
