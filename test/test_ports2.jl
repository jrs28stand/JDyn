# ports2 branch tests
using Test, JDyn, Random, Logging, MAT

@testset "dynare_solve redraw rule shared with the backward routines (steady.jl)" begin
    # f(x) = [log(x1) - 1, x2 - 3]: NaN at x1 = 0 (the default), so the guess is repaired.
    fun(x) = [log(x[1]) - 1.0, x[2] - 3.0]
    jac(x) = [1 / x[1] 0.0; 0.0 1.0]
    x0 = [0.0, 2.0]
    xc, okc = JDyn._dynare_solve(fun, jac, x0; tolf=1e-10, tolx=1e-12, maxit=50, rng=MersenneTwister(1), bugs=false)[1:2]
    @test okc && xc ≈ [exp(1.0), 3.0]                     # corrected: the 0 entry is redrawn
    okr = JDyn._dynare_solve(fun, jac, x0; tolf=1e-10, tolx=1e-12, maxit=50, rng=MersenneTwister(1), bugs=true)[2]
    @test !okr                                            # Dynare's find(x) redraws x2 and keeps x1 = 0
end

@testset "korder-varexo-det: order 3 with varexo_det" begin
    src = read(joinpath(@__DIR__, "ref_parity", "xdet", "xdet_o2.mod"), String)
    src = replace(src, r"stoch_simul\([^)]*\)[^;]*;" => "stoch_simul(order=3, nograph, noprint);")
    d = mktempdir(); f = joinpath(d, "xdet3.mod"); write(f, src)
    ws = Logging.with_logger(Logging.NullLogger()) do
        JDyn.dynare(f; output="third")
    end
    @test size(ws.oo_.dr.ghx, 1) > 0                       # corrected: solved with varexo_det at its steady state
    err = try Logging.with_logger(Logging.NullLogger()) do; JDyn.dynare(f; output="third", replicate_dynare_bugs=true); end; nothing catch e; e end
    @test err !== nothing && occursin("out of bound", sprint(showerror, err))
end

@testset "options_.simul.* assigned by the file after a pfwee command (pfwee_marginal_linearization)" begin
    # the command's homotopy_max_completion_share = 0.8 / homotopy_marginal_linearization_fallback were kept (the file's own resets
    # were dropped), so the file's hand simulations extrapolated and its own check failed (max abs diff 1.96 against 1e-3)
    d = mktempdir(); f = joinpath(d, "pfwee_marginal_linearization.mod")
    cp(joinpath(@__DIR__, "data", "pfwee_marginal_linearization.mod"), f)
    ws = Logging.with_logger(Logging.NullLogger()) do
        JDyn.dynare(f)
    end
    @test ws.vars["endo_abs_diff"] < 1e-3                    # Octave: 5.34496e-4
    @test ws.vars["exo_abs_diff"] <= 1e-15
end

# ---------------------------------------------------------------------------------------------- posterior draws files
@testset "_posterior_draws<k>.mat and set_parameters_locally against Dynare 7.2 / Octave 8.4 (mhf.mod)" begin
    D = joinpath(@__DIR__, "data", "mh_files")
    function run_mhf(; mb=nothing, bugs=false)
        d = mktempdir()
        for f in ("mode_in.mat", "fsdat_simul.m"); cp(joinpath(D, f), joinpath(d, f)); end
        txt = read(joinpath(D, "mhf.mod"), String)
        if mb !== nothing
            key = "estimation(order=1, datafile='fsdat_simul', nobs=192, mode_compute=0, mode_file='mode_in', loglinear, mh_replic=41"
            txt = replace(txt, key => "options_.MaximumNumberOfMegaBytes=$mb;\n" * key)
        end
        write(joinpath(d, "mhf.mod"), txt)
        cd(d) do
            ws = Logging.with_logger(Logging.NullLogger()) do
                JDyn.dynare(joinpath(d, "mhf.mod"); mcmc_rng=:octave, random=:octave, replicate_dynare_bugs=bugs)
            end
            ws, d
        end
    end
    ref = MAT.matread(joinpath(D, "octave", "mhf_posterior_draws1.mat"))
    ws, d = run_mhf(bugs=true)          # the corrected posterior mean (mh-posterior-mean-variance) differs from Octave's mean_check
    got = MAT.matread(joinpath(d, "mhf", "metropolis", "mhf_posterior_draws1.mat"))
    @test size(got["pdraws"]) == size(ref["pdraws"]) == (3, 2)
    for i in 1:3
        @test got["pdraws"][i, 1] ≈ ref["pdraws"][i, 1] rtol = 1e-9
        a, b = got["pdraws"][i, 2], ref["pdraws"][i, 2]
        @test collect(keys(a)) == collect(keys(b)) || sort(collect(keys(a))) == sort(collect(keys(b)))
        for k in ("ghx", "ghu", "gx", "Gy", "state_var", "order_var", "inv_order_var", "ys", "sdim", "edim")
            @test a[k] ≈ b[k] rtol = 1e-8 atol = 1e-12
        end
        @test a["eigval"][[1, 3, 7]] ≈ b["eigval"][[1, 3, 7]] atol = 1e-9     # the two infinite eigenvalues are rounding noise (1e15 in Octave)
    end
    for k in keys(ref["estim_params_"])
        @test isequal(got["estim_params_"][k], ref["estim_params_"][k])
    end
    chk = MAT.matread(joinpath(d, "chk.mat")); rchk = MAT.matread(joinpath(D, "octave", "chk.mat"))
    for k in ("sig_check", "par_check", "mean_check", "var_check")
        @test chk[k] ≈ rchk[k] rtol = 1e-12 atol = 1e-15
    end
    # several files (Octave's octave_small: MAX_mega_bytes of two and a half draws, no decision rules): Dynare's pdraws(i,1) index bug
    JDyn.POSTERIOR_DRAWS_FILE_MB[] = 2.5 * 9 * 8 / 1048576
    try
        for bugs in (true, false)
            ws, d = run_mhf(mb=0.001, bugs=bugs)
            f1 = MAT.matread(joinpath(d, "mhf", "metropolis", "mhf_posterior_draws1.mat"))["pdraws"]
            f2 = MAT.matread(joinpath(d, "mhf", "metropolis", "mhf_posterior_draws2.mat"))["pdraws"]
            r1 = MAT.matread(joinpath(D, "octave_small", "mhf_posterior_draws1.mat"))["pdraws"]
            r2 = MAT.matread(joinpath(D, "octave_small", "mhf_posterior_draws2.mat"))["pdraws"]
            @test size(f1) == size(r1) == (2, 1)
            @test f1 ≈ r1 rtol = 1e-9
            if bugs
                @test size(f2) == size(r2) == (3, 1)                     # the draw lands in row 3 of a 1-row cell array
                @test isempty(f2[1, 1]) && isempty(f2[2, 1])
                @test f2[3, 1] ≈ r2[3, 1] rtol = 1e-9
            else
                @test size(f2) == (1, 1)
                @test f2[1, 1] ≈ r2[3, 1] rtol = 1e-9
            end
        end
    finally
        JDyn.POSTERIOR_DRAWS_FILE_MB[] = 100.0
    end
    # with the decision rules in several files Dynare stops at set_parameters_locally(M_, pdraws{linee,1})
    JDyn.POSTERIOR_DRAWS_FILE_MB[] = 2.5 * (9 * 8 / 1048576 + 8 * sum(length(v) for (k, v) in ref["pdraws"][1, 2]) / 1048576)
    try
        err = try run_mhf(bugs=true); nothing catch e; e end
        @test err !== nothing && occursin("xparam1(1): out of bound 0", sprint(showerror, err))
    finally
        JDyn.POSTERIOR_DRAWS_FILE_MB[] = 100.0
    end
end

@testset "method_of_moments without a matched_moments block: Dynare's error" begin
    d = mktempdir()
    src = read(joinpath(@__DIR__, "data", "mh_files", "mhf.mod"), String)
    i = findfirst("estimation(", src).start
    write(joinpath(d, "mom.mod"), src[1:i-1] * "method_of_moments(mom_method=GMM, datafile='fsdat_simul', order=1);\n")
    for f in ("fsdat_simul.m",); cp(joinpath(@__DIR__, "data", "mh_files", f), joinpath(d, f)); end
    err = try Logging.with_logger(Logging.NullLogger()) do; JDyn.dynare(joinpath(d, "mom.mod")); end; nothing catch e; e end
    @test err !== nothing && occursin("You need to provide a 'matched_moments' block", sprint(showerror, err))
end

# ---------------------------------------------------------------------------------------------- the prior command
# Octave 8.4 / Dynare 7.2 references (pydyn's reference/prior, made with the record of randg / rande replayed here): prior_t (9 parameters,
# beta, gamma, inverse gamma, normal; 300 draws), prior_t2 (all the shapes, 120 draws, irfs, compute_moments_varendo), prior_t3 (prior optimize).
@testset "prior command: prior_sampler, moments(distribution), irfs(distribution), compute_moments_varendo('prior') against Dynare 7.2" begin
    pd = joinpath(@__DIR__, "data", "prior")
    function run_prior(case)
        d = mktempdir(); cp(joinpath(pd, case * ".mod"), joinpath(d, case * ".mod"))
        local ws, finished
        cd(d) do
            Logging.with_logger(Logging.NullLogger()) do
                redirect_stdout(devnull) do
                    JDyn.replay_using(joinpath(pd, "replay_" * case * ".txt")) do rec
                        ws = JDyn.dynare(joinpath(d, case * ".mod"); random=:octave, replicate_dynare_bugs=true)      # Dynare's densities (kernel-density-grid-shift)
                        finished = JDyn.replay_finished(rec)
                    end
                end
            end
        end
        ws, finished, joinpath(d, case, "prior")
    end
    function check_files(case)
        ws, finished, base = run_prior(case)
        ref = MAT.matread(joinpath(pd, "octave_" * case * ".mat"))
        @test finished                                              # every recorded randg / rande call was used, in order
        bt = MAT.matread(joinpath(base, "definition.mat"))["bayestopt_"]
        for f in ("pshape", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "jscale")
            a, b = vec(Float64.(bt[f])), vec(Float64.(ref["def"][f]))
            @test all(isequal.(a, b) .| (abs.(a .- b) .<= 1e-12 .* max.(1, abs.(b))))
        end
        draws = MAT.matread(joinpath(base, "draws", "prior_draws1.mat"))
        p = draws["pdraws"]
        P = hcat([vec(p[i, 1]) for i in 1:size(p, 1)]...)
        @test maximum(abs.(P .- ref["draws"]["params"])) <= 1e-13
        @test Int[p[i, 2] for i in 1:size(p, 1)] == Int.(vec(ref["draws"]["info"]))
        @test haskey(draws, "estim_params_")
        dr = p[1, 3]
        @test dr["ghx"] ≈ ref["draws"]["ghx0"] rtol = 1e-9 atol = 1e-11
        @test dr["ghu"] ≈ ref["draws"]["ghu0"] rtol = 1e-9 atol = 1e-11
        @test vec(dr["ys"]) ≈ vec(ref["draws"]["ys0"]) rtol = 1e-9 atol = 1e-11
        e = MAT.matread(joinpath(base, case * "_endogenous_variables_prior_draws.mat"))
        @test e["FirstOrderMoments"] ≈ ref["endo"]["FirstOrderMoments"] rtol = 1e-8 atol = 1e-10
        @test e["SecondOrderMoments"] ≈ ref["endo"]["SecondOrderMoments"] rtol = 1e-8 atol = 1e-10
        ws, e, ref
    end
    check_files("prior_t")
    ws, e, ref = check_files("prior_t2")
    @test e["ImpulseResponseFunctions"]["e"] ≈ ref["endo"]["irf"]["e"] rtol = 1e-8 atol = 1e-10
    # oo_.PriorTheoreticalMoments.dsge: the variables of the list for covariances, all of options_.varlist for correlations
    leaves(x, path, out) = x isa JDyn.MStruct ? foreach(k -> leaves(x[k], path * "/" * String(k), out), keys(x)) :
                           x isa JDyn.Cell ? foreach(((i, v),) -> leaves(v, path * "/c" * string(i - 1), out), enumerate(x.items)) :
                           (out[path] = x isa Number ? [Float64(x)] : vec(Float64.(x)))
    rleaves(x, path, out) = x isa Dict ? foreach(((k, v),) -> rleaves(v, path * "/" * k, out), x) : (out[path] = x isa Number ? [Float64(x)] : vec(Float64.(x)))
    got = Dict{String,Vector{Float64}}(); want = Dict{String,Vector{Float64}}()
    leaves(ws.oo_["PriorTheoreticalMoments"]["dsge"], "", got)
    rleaves(ref["mom"]["dsge"], "", want)
    @test Set(keys(got)) == Set(keys(want))
    @test all(k -> haskey(got, k) && length(got[k]) == length(want[k]) && isapprox(got[k], want[k]; rtol=1e-7, atol=1e-9), keys(want))
end

@testset "prior optimize against Dynare 7.2 (random initial guess from Dynare's randn)" begin
    pd = joinpath(@__DIR__, "data", "prior")
    d = mktempdir(); cp(joinpath(pd, "prior_t3.mod"), joinpath(d, "prior_t3.mod"))
    logf = joinpath(d, "stdout.txt")
    cd(d) do
        Logging.with_logger(Logging.NullLogger()) do
            open(logf, "w") do io
                redirect_stdout(io) do
                    JDyn.dynare(joinpath(d, "prior_t3.mod"); random=:octave)
                end
            end
        end
    end
    txt = read(logf, String)
    ref = JDyn.JSON.parsefile(joinpath(pd, "octave_prior_t3_optimize.json"))
    rx = eachmatch(r"parameter \d+: (\S+)\.\n\s+Initial condition \.+ (\S+)\.\n\s+Prior mode \.+ (\S+)\.\n\s+Optimized prior mode \.+ (\S+)\.\n", txt)
    got = Dict(m.captures[1] => parse.(Float64, m.captures[2:4]) for m in rx)
    @test Set(keys(got)) == Set(keys(ref))
    for (k, v) in ref
        g = got[k]
        @test g[1] == v[1]                                           # the initial guess: Octave's randn stream
        @test (isnan(g[2]) && v[2] === nothing) || abs(g[2] - v[2]) < 1e-5
        @test abs(g[3] - v[3]) < 2e-4 * max(1.0, abs(v[3]))
    end
end

@testset "prior command with draws that do not solve (BK indeterminacy), against Dynare 7.2 / Octave 8.4 (pfail.mod)" begin
    pd = joinpath(@__DIR__, "data", "prior")
    function run_pfail(; bugs, order1=false)
        d = mktempdir()
        src = read(joinpath(pd, "pfail.mod"), String)
        order1 && (src = replace(src, "oo_ = compute_moments_varendo" => "options_.order = 1;\noo_ = compute_moments_varendo"))
        write(joinpath(d, "pfail.mod"), src)
        logf = joinpath(d, "stdout.txt")
        ws = nothing; err = nothing
        cd(d) do
            Logging.with_logger(Logging.NullLogger()) do
                open(logf, "w") do io
                    redirect_stdout(io) do
                        JDyn.replay_using(joinpath(pd, "replay_pfail.txt")) do rec
                            try
                                ws = JDyn.dynare(joinpath(d, "pfail.mod"); random=:octave, replicate_dynare_bugs=bugs)
                            catch e
                                err = e
                            end
                        end
                    end
                end
            end
        end
        ws, err, read(logf, String), joinpath(d, "pfail", "prior")
    end
    ref = MAT.matread(joinpath(pd, "octave_pfail.mat"))
    # Dynare's own behaviour: the command stops at the first draw that does not solve (the first one here)
    ws, err, txt, base = run_pfail(bugs=true)
    @test err !== nothing && occursin("scalar cannot be indexed with .", sprint(showerror, err))
    @test occursin("Prior mass = 0.57\nBK indeterminacy share                = 0.43\nBK unstability share                  = 0\n", txt)   # Octave's
    @test occursin("Cannot solve the model on the prior mode (info = 4, Blanchard & Kahn conditions are not satisfied: indeterminacy.)", txt)
    draws = MAT.matread(joinpath(base, "draws", "prior_draws1.mat"))["pdraws"]
    @test Int[draws[i, 2] for i in 1:size(draws, 1)] == Int.(vec(ref["draws"]["info"]))
    P = hcat([vec(draws[i, 1]) for i in 1:size(draws, 1)]...)
    @test maximum(abs.(P .- ref["draws"]["params"])) <= 1e-13
    k = Int(ref["draws"]["first_ok"])
    @test draws[k, 3]["ghx"] ≈ ref["draws"]["ghx0"] rtol = 1e-9 atol = 1e-11
    @test all(isempty, draws[1:k-1, 3])                              # no decision rule for a draw that did not solve
    e = MAT.matread(joinpath(base, "pfail_endogenous_variables_prior_draws.mat"))
    for key in ("FirstOrderMoments", "SecondOrderMoments")
        a, b = e[key], ref["endo"][key]
        @test isequal(isnan.(a), isnan.(b))                          # NaN for the draws that do not solve
        @test a[.!isnan.(a)] ≈ b[.!isnan.(b)] rtol = 1e-8 atol = 1e-10
    end
    @test e["ImpulseResponseFunctions"]["e"] ≈ ref["endo"]["irf"]["e"] nans = true rtol = 1e-8 atol = 1e-10
    # corrected (the default): the moments are those of the draws that solve
    ws1, err1, txt1, _ = run_pfail(bugs=false)                       # `prior moments` restores options_.order: the moments are skipped at order 2
    @test err1 === nothing && occursin("theoretical moments at order>1 require pruning. Skipping computations.", txt1)
    @test !haskey(ws1.oo_, "PriorTheoreticalMoments")
    ws2, err2, _, _ = run_pfail(bugs=false, order1=true)
    @test err2 === nothing
    cov = ws2.oo_["PriorTheoreticalMoments"]["dsge"]["covariance"]
    @test isfinite(cov["Mean"]["pi"]["pi"]) && cov["Mean"]["pi"]["pi"] > 0
    # with the decision rules not saved Dynare stops whatever the draws
    JDyn.POSTERIOR_DRAWS_FILE_MB[] = 100.0
    d = mktempdir(); src = read(joinpath(pd, "pfail.mod"), String)
    write(joinpath(d, "pnodr.mod"), replace(src, "prior simulate moments(distribution) irfs(distribution);\nprior moments;\n" => "options_.MaximumNumberOfMegaBytes = 1e-5;\noptions_.order = 1;\nprior table;\n"))
    errn = try cd(d) do; Logging.with_logger(Logging.NullLogger()) do; redirect_stdout(devnull) do
            JDyn.replay_using(joinpath(pd, "replay_pfail.txt")) do rec
                JDyn.dynare(joinpath(d, "pnodr.mod"); random=:octave, replicate_dynare_bugs=true)
            end
        end; end; end; nothing catch e; e end
    @test errn !== nothing && occursin("matrix cannot be indexed with {", sprint(showerror, errn))
end

@testset "prior irfs(distribution) with auxiliary variables (Octave: =: nonconformant arguments (op1 is 4x8, op2 is 5x8))" begin
    pd = joinpath(@__DIR__, "data", "prior")
    function run_paux(bugs)
        d = mktempdir(); cp(joinpath(pd, "paux.mod"), joinpath(d, "paux.mod"))
        local ws
        cd(d) do
            Logging.with_logger(Logging.NullLogger()) do
                redirect_stdout(devnull) do
                    ws = JDyn.dynare(joinpath(d, "paux.mod"); random=:octave, replicate_dynare_bugs=bugs)
                end
            end
        end
        d
    end
    err = try run_paux(true); nothing catch e; e end
    @test err !== nothing && occursin("=: nonconformant arguments (op1 is 4x8, op2 is 5x8)", sprint(showerror, err))
    d = run_paux(false)
    e = MAT.matread(joinpath(d, "paux", "prior", "paux_endogenous_variables_prior_draws.mat"))
    @test size(e["ImpulseResponseFunctions"]["e"]) == (4, 8, 20)
    @test all(isfinite, e["ImpulseResponseFunctions"]["e"])
end
