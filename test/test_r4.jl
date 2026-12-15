# Round r4 (docs/R4_PROGRESS.md): smoother_redux, heteroskedastic_filter in the univariate smoother (also with correlated measurement
# errors), filter_initial_state on a lagged variable, smoothed_state_uncertainty in the OccBin smoother, likelihood.restrict_state_space = false,
# lyapunov=fixed_point (Dynare's persistent warm start), the optim package's fmincon (sqp / __qp__) and optim UseParallel.
# References are Dynare 7.2 under Octave 8.4 (the numbers in the tests were read from the reference runs of the acceptance sweep, or
# produced by Octave scripts kept in test/ref_r4). The Dynare test files are read from the Dynare source tree (DYNARE_TESTS, default
# /root/ref/dynare-7.2/tests) and copied to a temporary folder; the tests that need it are skipped without it.
include(joinpath(@__DIR__, "common.jl"))
using Test, Logging, Random

# every run here under the testing standard's Octave mode (the references are Octave 8.4 traces); restored even on error
function quiet4(f)
    o = JDyn.JDynCore._OCTAVE_EXACT[]
    try
        JDyn.set_octave_exact!(true)
        with_logger(f, NullLogger())
    finally
        JDyn.set_octave_exact!(o)
    end
end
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
    # the testing standard (Octave mode, Dynare's bugs, Octave RNG): the reference numbers are Octave 8.4's, and estimation
    # amplifies last-digit differences of the default (OpenBLAS) path through the optimiser
    old = JDyn.JDynCore._OCTAVE_EXACT[]
    try
        JDyn.set_octave_exact!(true)
        cd(dirname(p)) do
            quiet4(() -> JDyn.dynare(basename(p); replicate_dynare_bugs=true, random=:octave, kw...))
        end
    finally
        JDyn.set_octave_exact!(old)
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
        # Before r6 lands (posterior_mode no longer re-evaluates the start point after initial_estimation_checks) JDyn makes one more call at the
        # start point: the extra `1` after the first call. That state is a known failure (broken); anything else is a failure.
        log = copy(JDyn.LYAPUNOV_FP_LOG)
        if log == OCT
            @test true
        elseif log == vcat(OCT[1:2], [1], OCT[3:end])
            @test_broken log == OCT
        else
            @test log == OCT
        end
    end
end

# ----------------------------------------------------------------------------------------------- 6. fmincon (octave_sqp / __qp__)
hexf(s) = reinterpret(Float64, parse(UInt64, s, base=16))
hexvec(s) = [hexf(s[i:i+15]) for i in 1:16:length(s)-15]

@testset "r4.6 fmincon: Octave's qp / sqp / glpk start, bit for bit" begin
    dir = joinpath(@__DIR__, "ref_r4")
    # qp_octave.m: 200 random bound-constrained QPs in the form sqp poses them (qp (x, B, c, F, g, [], [], d, C, Inf (size (d)), struct ("TolX", tol)));
    # Octave 8.4's qp results (the __qp__ builtin, with qp.m's glpk phase 1 where the start is infeasible), as hex
    L = readlines(joinpath(dir, "qp_cases.txt"))
    pos = Ref(1)
    function rdm()
        h = split(L[pos[]]); pos[] += 1
        r, c = parse(Int, h[2]), parse(Int, h[3])
        A = zeros(r, c)
        for a in 1:r
            t = split(L[pos[]]); pos[] += 1
            for b in 1:c
                A[a, b] = hexf(t[b])
            end
        end
        A
    end
    nc = parse(Int, L[1]); pos[] = 2
    nbad = 0; maxiter = 0
    pos[] = 2
    for k in 1:nc
        x = vec(rdm()); B = rdm(); c = vec(rdm()); d = vec(rdm()); C = rdm(); pO = vec(rdm()); lamO = vec(rdm())
        h = split(L[pos[]]); pos[] += 1
        infoO, itO = parse(Int, h[2]), parse(Int, h[3])
        objO = rdm()[1]
        p_, obj_, info_, lam_, it_ = JDyn.qp_octave(x, B, c, C, d)
        ok = info_ == infoO && p_ == pO && it_ == itO && lam_ == lamO && obj_ == objO
        nbad += !ok
        maxiter = max(maxiter, it_)
    end
    @test nbad == 0
    @test maxiter > 5                                    # the cases exercise the active-set changes, not only the first step
    # glpk_patterns.m: the start point Octave's glpk returns for the phase-1 LP of qp.m, for random patterns of lower-only, upper-only, two-sided
    # and absent bounds (GLPK with its presolver)
    G = readlines(joinpath(dir, "glpk_patterns.txt"))
    i = 1; ng = 0; bad = 0
    while i < length(G)
        n = parse(Int, G[i]); lo = hexvec(strip(G[i+1])); hi = hexvec(strip(G[i+2])); P = hexvec(strip(G[i+3])); i += 4
        E = Matrix{Float64}(I, n, n)
        lidx = findall(!=(-Inf), lo); uidx = findall(!=(Inf), hi)
        Ain = vcat(E[lidx, :], -E[uidx, :]); bin = vcat(lo[lidx], -hi[uidx])
        isempty(bin) && continue
        ng += 1
        bad += JDyn.JDynCore._fm_glpk_start(Ain, bin) == P ? 0 : 1
    end
    @test ng > 300 && bad == 0
end

@testset "r4.6 fmincon: mode_compute=1 (fs2000_1, numerical derivatives) follows Octave's sqp iterate by iterate" begin
    R4_HAVE || return
    # fs2000_1.mod's first estimation (numerical derivatives); sqp.m of Octave 8.4 traced (sqp_traced.m: x and the objective after every iteration)
    d = mktempdir()
    cp(joinpath(R4_DYN, "fs2000"), joinpath(d, "fs2000"))
    cp(joinpath(R4_DYN, "optimizers"), joinpath(d, "optimizers"))
    src = read(joinpath(d, "optimizers", "fs2000_1.mod"), String)
    i = findfirst("  % analytical derivatives", src)[1]
    write(joinpath(d, "optimizers", "fs2000_1num.mod"), replace(src[1:i-1] * "end\n", "  profile clear; profile on;\n" => "", "  @#include \"optimizer_function_count.inc\"\n" => ""))
    tr = readlines(joinpath(@__DIR__, "ref_r4", "fs2000_1num_sqp_trace.txt"))
    iters = [split(l) for l in tr if !startswith(l, "SQPEND") && !startswith(l, "MODE")]
    end_line = first(l for l in tr if startswith(l, "SQPEND"))
    dbg = Any[]
    JDyn.JDynCore.FMINCON_DEBUG[] = dbg
    old_oct = JDyn.JDynCore._OCTAVE_EXACT[]
    JDyn.set_octave_exact!(true)                          # the trace is Octave 8.4's: the testing standard (Octave mode)
    ws = try
        cd(joinpath(d, "optimizers")) do
            quiet4(() -> redirect_stdout(devnull) do
                JDyn.dynare("fs2000_1num.mod"; replicate_dynare_bugs=true, random=:octave)
            end)
        end
    finally
        JDyn.JDynCore.FMINCON_DEBUG[] = nothing
        JDyn.set_octave_exact!(old_oct)
    end
    @test length(dbg) == length(iters) == 26
    for (k, (x, obj, B, alpha, qinfo)) in enumerate(dbg)
        @test x == hexvec(iters[k][1])
        @test obj == hexf(iters[k][2])
        qinfo == 0 || @test false
    end
    @test vec(ws.oo_.posterior.optimization.mode) == hexvec(iters[end][1])      # sqp stops at info 104 before accepting its last trial point
    oi = ws.oo_.posterior.optimization.optimization_info
    @test oi.exitflag == 2                                 # sqp info 104 (step shorter than TolX): fmincon's cvg 2
    @test occursin("iter=27 nf=137 info=104", end_line)
end

# ------------------------------------------------------------------------------------------------------------ 7. optim UseParallel
@testset "r4.7 optim UseParallel: fmincon in parallel is the serial run; refused elsewhere" begin
    R4_HAVE || return
    d = mktempdir()
    cp(joinpath(R4_DYN, "fs2000"), joinpath(d, "fs2000"))
    cp(joinpath(R4_DYN, "optimizers"), joinpath(d, "optimizers"))
    cp(joinpath(R4_DYN, "optimal_policy"), joinpath(d, "optimal_policy"))
    src = read(joinpath(d, "optimizers", "fs2000_1.mod"), String)
    i = findfirst("  % analytical derivatives", src)[1]
    base = replace(src[1:i-1] * "end\n", "  profile clear; profile on;\n" => "", "  @#include \"optimizer_function_count.inc\"\n" => "")
    mk(name, txt) = (write(joinpath(d, "optimizers", name * ".mod"), txt); name)
    run_(name) = cd(joinpath(d, "optimizers")) do
        quiet4(() -> redirect_stdout(devnull) do
            JDyn.dynare(name * ".mod"; replicate_dynare_bugs=true, random=:octave)
        end)
    end
    errmsg(f) = try; f(); ""; catch e; sprint(showerror, e); end
    # UseParallel=true with another optimiser than fmincon is refused, false is accepted
    msg = errmsg(() -> run_(mk("fs2000_up_csminwel", replace(base, "mode_compute=1, silent_optimizer" => "mode_compute=4, silent_optimizer, optim=('UseParallel', true)"))))
    @test occursin("UseParallel=true with mode_compute=4 is not supported", msg)
    @test errmsg(() -> run_(mk("fs2000_up_csminwel_false", replace(base, "mode_compute=1, silent_optimizer" => "mode_compute=4, silent_optimizer, optim=('UseParallel', false)")))) == ""
    # fmincon: serial and UseParallel=true give the same iterates, bit for bit
    dbg0 = Any[]; dbg1 = Any[]
    JDyn.FMINCON_DEBUG[] = dbg0
    ws0 = try run_(mk("fs2000_up_serial", base)) finally JDyn.FMINCON_DEBUG[] = nothing end
    JDyn.FMINCON_DEBUG[] = dbg1
    empty!(JDyn.FD_GATHER_STATS.threads); JDyn.FD_GATHER_STATS.calls[] = 0
    ws1 = try run_(mk("fs2000_up_par", replace(base, "silent_optimizer, order=1" => "silent_optimizer, optim=('UseParallel', true), order=1"))) finally JDyn.FMINCON_DEBUG[] = nothing end
    @test length(dbg0) == length(dbg1) == 26
    @test all(a[1] == b[1] && a[2] == b[2] for (a, b) in zip(dbg0, dbg1))
    @test ws0.oo_.posterior.optimization.mode == ws1.oo_.posterior.optimization.mode
    @test ws0.oo_.posterior.optimization.log_density == ws1.oo_.posterior.optimization.log_density
    if Threads.nthreads() >= 2
        @test JDyn.FD_GATHER_STATS.calls[] >= 26                  # one finite-difference gradient per iteration, evaluated by the threads
        @test length(JDyn.FD_GATHER_STATS.threads) >= 2
    else
        @info "r4.7: one Julia thread: the parallel evaluation itself was not exercised (start the tests with -t 2)"
        @test JDyn.FD_GATHER_STATS.calls[] == 0
    end
    # osr: opt_algo=3 with UseParallel=true is refused
    osr = read(joinpath(d, "optimal_policy", "OSR", "osr_obj_corr_algo_3.mod"), String)
    f3 = joinpath(d, "optimal_policy", "OSR", "osr_up3.mod")
    write(f3, replace(osr, "osr(opt_algo=3,silent_optimizer,order=1);" => "osr(opt_algo=3,silent_optimizer,order=1,optim=('UseParallel',true));"; count=1))
    msg = cd(joinpath(d, "optimal_policy", "OSR")) do
        errmsg(() -> quiet4(() -> redirect_stdout(devnull) do
            JDyn.dynare("osr_up3.mod"; replicate_dynare_bugs=true, random=:octave)
        end))
    end
    @test occursin("UseParallel=true with osr opt_algo=3 is not supported", msg)
end

@testset "r4.6 fmincon: osr opt_algo=1 follows Octave's sqp iterate by iterate" begin
    R4_HAVE || return
    # osr_obj_corr_algo_3.mod with opt_algo=1 in its first osr statement; the later osr statements keep the option (Dynare's options_ persist),
    # so fmincon runs three times: Octave 8.4's traced sqp.m gives 80 iterations in all
    d = mktempdir()
    mkpath(joinpath(d, "optimal_policy"))
    cp(joinpath(R4_DYN, "optimal_policy", "OSR"), joinpath(d, "optimal_policy", "OSR"))
    f = joinpath(d, "optimal_policy", "OSR", "osr_fm1.mod")
    write(f, replace(read(joinpath(d, "optimal_policy", "OSR", "osr_obj_corr_algo_3.mod"), String), "osr(opt_algo=3,silent_optimizer,order=1);" => "osr(opt_algo=1,silent_optimizer,order=1);"; count=1))
    tr = [split(l) for l in readlines(joinpath(@__DIR__, "ref_r4", "osr_fm1_sqp_trace.txt"))]
    dbg = Any[]
    JDyn.FMINCON_DEBUG[] = dbg
    try
        cd(dirname(f)) do
            quiet4(() -> redirect_stdout(devnull) do
                JDyn.dynare("osr_fm1.mod"; replicate_dynare_bugs=true, random=:octave)
            end)
        end
    finally
        JDyn.FMINCON_DEBUG[] = nothing
    end
    @test length(dbg) == length(tr) == 80
    @test all(dbg[k][1] == hexvec(tr[k][1]) && dbg[k][2] == hexf(tr[k][2]) for k in 1:min(length(dbg), length(tr)))
end
