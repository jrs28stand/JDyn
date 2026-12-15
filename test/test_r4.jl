# Round r4 (docs/R4_PROGRESS.md): smoother_redux, heteroskedastic_filter in the univariate smoother (also with correlated measurement
# errors), filter_initial_state on a lagged variable, smoothed_state_uncertainty in the OccBin smoother, likelihood.restrict_state_space = false,
# lyapunov=fixed_point (Dynare's persistent warm start), the optim package's fmincon (sqp / __qp__) and optim UseParallel.
# References are Dynare 7.2 under Octave 8.4 (the numbers in the tests were read from the reference runs of the acceptance sweep, or
# produced by Octave scripts kept in test/ref_r4). The Dynare test files are read from the Dynare source tree (DYNARE_TESTS, default
# /root/ref/dynare-7.2/tests) and copied to a temporary folder; the tests that need it are skipped without it.
include(joinpath(@__DIR__, "common.jl"))
using Test, Logging, Random

quiet4(f) = with_logger(f, NullLogger())
const R4_DYN = get(ENV, "DYNARE_TESTS", "/root/ref/dynare-7.2/tests")
const R4_HAVE = isdir(R4_DYN) && haskey(ENV, "DYNARE_PREPROCESSOR") && isfile(ENV["DYNARE_PREPROCESSOR"])
const R4_TREE = Ref("")
"A fresh copy of the Dynare test tree the first time (tests write their output next to the .mod files); `id` e.g. \"kalman/lyapunov/fs2000_lyap\"."
function r4_dynare(id; kw...)
    if isempty(R4_TREE[])
        R4_TREE[] = mktempdir()
        for d in ("fs2000", "filter_step_ahead", "kalman_filter_smoother", "estimation", "kalman_initial_state", "occbin", "optimizers", "kalman")
            cp(joinpath(R4_DYN, d), joinpath(R4_TREE[], d))
        end
    end
    p = joinpath(R4_TREE[], id * ".mod")
    cd(dirname(p)) do
        quiet4(() -> JDyn.dynare(basename(p); replicate_dynare_bugs=true, random=:octave, kw...))
    end
end
relerr(a, b) = abs(a - b) / max(abs(b), 1e-300)

# ---------------------------------------------------------------------------------------------------------------- 1. smoother_redux
@testset "r4.1 smoother_redux" begin
    R4_HAVE || (@info "Dynare test tree or preprocessor not found: r4 file tests skipped"; return)
    # fs2000_smoother_redux.mod: its last calib_smoother has kalman_algo=2 and smoother_redux; Octave's numbers
    ws = r4_dynare("kalman_filter_smoother/fs2000_smoother_redux")
    oo = ws.oo_
    S = oo.Smoother
    @test relerr(oo.SmoothedVariables.k[end], 5.779845212769106) < 1e-12
    @test relerr(oo.SmoothedVariables.y[end], 0.5817033102250561) < 1e-12
    @test relerr(sum(S.Variance), 716.3221908269774) < 1e-11
    @test relerr(sum(S.State_uncertainty), 44.79552537327925) < 1e-11
    @test size(S.Variance) == (16, 16, 204) && size(S.State_uncertainty) == (16, 16, 203)
    # the period-0 state of the static variables is not stored by the restricted smoother: the steady state (level) remains
    @test S.Init_State.e == 1.0 && abs(S.Init_State.W - 4.595903784741778) < 1e-14 && abs(S.Init_State.k - 5.692442042858795) < 1e-12
    @test relerr(sum(oo.FilteredVariablesKStepAheadVariances), 1458.8161972967157) < 1e-11
    # trend_cycle_smoother_redux.mod: diffuse filter, kalman_algo 1 and 4; every variable is in the restricted state space
    wt = r4_dynare("kalman_filter_smoother/trend_cycle_smoother_redux")
    @test relerr(wt.oo_.SmoothedVariables.yp[end], 9.30893882791909) < 1e-12
    @test relerr(sum(wt.oo_.Smoother.State_uncertainty), 0.002604431820299055) < 1e-9
    @test relerr(sum(wt.oo_.Smoother.Variance), 1.446116625461462) < 1e-11
end

# unit level: the restricted smoother changes only what Dynare's reconstruction changes (a model with a static variable)
@testset "r4.1 smoother_redux: reconstruction of the static variables" begin
    R4_HAVE || return
    p = joinpath(R4_DYN, "kalman_filter_smoother", "fs2000_smoother_redux.mod")
    d = mktempdir()
    cp(joinpath(R4_DYN, "fs2000"), joinpath(d, "fs2000"))
    cp(joinpath(R4_DYN, "kalman_filter_smoother"), joinpath(d, "kalman_filter_smoother"))
    m = cd(joinpath(d, "kalman_filter_smoother")) do
        quiet4(() -> JDyn.load("fs2000_smoother_redux.mod"))
    end
    a = cd(joinpath(d, "kalman_filter_smoother")) do
        quiet4(() -> JDyn.smooth(m; datafile="fsdat_simul", loglinear=true, smoothed_state_uncertainty=true, filter_covariance=true, filtered_vars=true, filter_step_ahead=[3, 4]))
    end
    b = cd(joinpath(d, "kalman_filter_smoother")) do
        quiet4(() -> JDyn.smooth(m; datafile="fsdat_simul", loglinear=true, smoothed_state_uncertainty=true, filter_covariance=true, filtered_vars=true, filter_step_ahead=[3, 4], smoother_redux=true))
    end
    ov, _, cnt = JDyn.dr_ordering(m.lead_lag_incidence)
    restricted = ov[sort(union(invperm(ov)[a.obs_index], cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth))]
    for i in restricted
        v = m.endo_names[i]
        @test maximum(abs.(a.SmoothedVariables[v] .- b.SmoothedVariables[v])) < 1e-12
    end
    @test a.SmoothedShocks["e_a"] == b.SmoothedShocks["e_a"]
    static = setdiff(1:m.n_endo, restricted)
    @test !isempty(static)
    @test all(b.init_state[static] .== 0.0)
end

# ---------------------------------------------------------------------------------------------------------------- 2. heteroskedastic_filter
@testset "r4.2 heteroskedastic_filter: univariate smoother, correlated measurement errors" begin
    R4_HAVE || return
    # both files end with kalman_algo=4 (diffuse univariate smoother) runs with e_a's variance scaled to 0 in periods 100:120
    w = r4_dynare("estimation/heteroskedastic_shocks/fs2000_het")
    @test w.oo_.SmoothedShocks.e_a[100] == 0.0
    @test relerr(w.oo_.SmoothedShocks.e_a[151], -0.0013364753410983355) < 1e-6
    @test relerr(w.oo_.SmoothedVariables.k[end], 3.5363025152669714) < 1e-6
    @test relerr(sum(w.oo_.FilteredVariablesKStepAhead), 4864.727189269877) < 1e-6
    c = r4_dynare("estimation/heteroskedastic_shocks/fs2000_het_corr")
    @test c.oo_.SmoothedShocks.e_a[100] == 0.0
    @test relerr(c.oo_.SmoothedShocks.e_a[151], -0.0014172192136618555) < 1e-6
    @test relerr(c.oo_.SmoothedVariables.k[end], 3.5212288211706366) < 1e-6
    @test relerr(sum(c.oo_.FilteredVariablesKStepAhead), 4867.289552961848) < 1e-6
end

# ---------------------------------------------------------------------------------------------------------------- 3. filter_initial_state, lagged
@testset "r4.3 filter_initial_state on a lagged variable" begin
    R4_HAVE || return
    # fs2000_kalman_initial_2_lag.mod: m(-1) = mst (the auxiliary variable of the lag of m) next to k(0), P(0)
    d = mktempdir()
    cp(joinpath(R4_DYN, "fs2000"), joinpath(d, "fs2000"))
    cp(joinpath(R4_DYN, "kalman_initial_state"), joinpath(d, "kalman_initial_state"))
    f = joinpath(d, "kalman_initial_state", "fs2000_kalman_initial_2_lag.mod")
    txt = read(f, String)
    @test occursin("m(-1) = mst;", txt)
    write(f, replace(txt, "m(-1) = mst;" => "m(-1) = 1.05;"))        # the steady state of m is mst: a value that moves the state
    m = cd(joinpath(d, "kalman_initial_state")) do
        quiet4(() -> JDyn.load("fs2000_kalman_initial_2_lag.mod"))
    end
    sol = quiet4(() -> JDyn.first_order(m; params=copy(m.params), loglinear=true))
    a = JDyn._fis_state(m, sol.state_var, sol.ys, copy(m.params), true)
    ys = sol.ys                                                    # logs under loglinear
    aux = findfirst(a_ -> get(a_, "type", 0) == 1 && m.endo_names[Int(a_["orig_index"])] == "m" && a_["orig_lead_lag"] == -1, m.raw["aux_vars"])
    @test aux !== nothing
    i = Int(m.raw["aux_vars"][aux]["endo_index"])
    @test m.endo_names[i] == "AUX_ENDO_LAG_0_1"
    @test a[i] ≈ log(1.05) - ys[i] atol = 1e-14
    @test a[m.ie["P"]] ≈ log(2.5258) - ys[m.ie["P"]] atol = 1e-14
    @test a[m.ie["m"]] == 0.0                      # m(0) is not set
end

# ---------------------------------------------------------------------------------------------------------------- 4. OccBin
@testset "r4.4 OccBin: smoothed_state_uncertainty, likelihood.restrict_state_space = false" begin
    R4_HAVE || return
    w = r4_dynare("occbin/filter/NKM_calib_smoother")
    pk = w.vars["oo_PKF"]
    su = pk.Smoother.State_uncertainty
    # Octave's oo_PKF.Smoother.State_uncertainty (piecewise Kalman smoother, smoother_redux): sums of the whole array and of its first and last period
    @test size(su) == (24, 24, 110)
    @test relerr(sum(su), 0.3799737228265416) < 1e-11
    @test relerr(sum(su[:, :, 1]), 0.04150201266728212) < 1e-11
    @test abs(sum(su[:, :, end]) - 1.8472244326493528e-08) < 1e-17
    @test relerr(sum(pk.Smoother.Init_State_uncertainty), 0.04882156776552355) < 1e-11
    @test relerr(sum(w.oo_.occbin.linear_smoother.state_uncertainty0), 0.05484085251961781) < 1e-11
    # the two calib_smoother statements use their own occbin_setup (the first the piecewise Kalman filter, the second the inversion filter)
    @test haskey(pk.occbin.smoother, "warning_flag") && haskey(pk.occbin, "linear_smoother")
    n = r4_dynare("occbin/filter/NKM_non_restrict_state_space")
    @test relerr(sum(n.oo_.occbin.smoother.alphahat), -85.1653440073438) < 1e-9
    @test relerr(n.oo_.SmoothedVariables.inom[51], 0.9999596944541553) < 1e-11
end

# ---------------------------------------------------------------------------------------------------------------- 5. lyapunov = fixed_point
@testset "r4.5 lyapunov_symm method 3 (fixed point, persistent warm start)" begin
    rd(f) = [parse.(Float64, split(strip(l))) for l in eachline(f)]
    M = rd(joinpath(@__DIR__, "ref_r4", "lyap_fp_mats.txt")); O = rd(joinpath(@__DIR__, "ref_r4", "lyap_fp_out.txt"))
    mat(v) = reshape(v, 5, 5)
    # lyap_fp_octave.m: four calls in a row (first from b with <= 2000 iterations, then warm starts with <= 300, a fall back to the Schur method
    # with a message, and a later call that stays on the Schur method); Octave 8.4 gives these iteration counts and these bits
    st = JDyn.LyapunovFPState()
    for (k, calls) in enumerate(([261], [261, 169], [261, 169, 300], [261, 169, 300]))
        a, b = mat(M[2k-1]), mat(M[2k])
        x = with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                JDyn.lyapunov_solver(a, zeros(5, 5), zeros(5, 5), b; qz_criterium=1 - 1e-6, fp=true, fp_tol=1e-10, fp_state=st, oct=true)
            end
        end
        @test st.calls == calls
        @test x == mat(O[k])
    end
    @test st.method == 0
    # fs2000_lyap.mod's fixed-point estimation (mode_compute=4): Octave's iterations of every call, in order (lyapunov_symm.m instrumented)
    OCT = [239, 1, 102, 101, 62, 95, 106, 96, 20, 36, 96, 300]
    if R4_HAVE
        d = mktempdir()
        for f in ("fs2000_lyap_fp.mod", "fsdat_simul.m")
            cp(joinpath(@__DIR__, "ref_r4", f), joinpath(d, f))
        end
        empty!(JDyn.LYAPUNOV_FP_LOG)
        cd(d) do
            quiet4(() -> redirect_stdout(devnull) do
                JDyn.dynare("fs2000_lyap_fp.mod"; replicate_dynare_bugs=true, random=:octave)
            end)
        end
        @test JDyn.LYAPUNOV_FP_LOG == OCT
    end
end
