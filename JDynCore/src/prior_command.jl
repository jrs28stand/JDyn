# The `prior` command (matlab/cli/prior.m), prior_sampler.m, @dprior/draw.m, print_table_prior.m, optimize_prior.m and
# compute_moments_varendo('prior', ...) (prior_analysis.m) of Dynare 7.2. Port of pydyn's results_prior.py.
#
# Files, under <fname>/prior:
#   definition.mat                     bayestopt_ as set_prior.m saves it (written when absent or changed);
#   draws/prior_draws<k>.mat           pdraws (the parameter draws, INFO and, with drsave, the decision rules) and estim_params_;
#   <fname>_endogenous_variables_prior_draws.mat   (`prior moments(distribution)` / `irfs(distribution)`).
#
# The gamma, beta, inverse gamma and Weibull priors are drawn from Octave's gamrnd / betarnd / wblrnd (randg, rande), which Dynare does not
# seed: a Dynare run cannot be repeated. src/replay.jl replays the numbers an Octave run recorded (JDYN_REPLAY_FILE, `replay_using`); without a
# recording they come from a Julia generator (a sample of the prior, not Octave's).

const _PRIOR_WORDS = ("plot", "table", "moments", "simulate", "optimize", "moments(distribution)", "irfs(distribution)")
const _PRIOR_NAMES = ("Beta", "Gamma", "Gaussian", "Inverted Gamma", "Uniform", "Inverted Gamma -- 2", "Dirichlet", "Weibull")

# ------------------------------------------------------------------------------------------------------------ @dprior/draw.m
"""
    prior_draw_dynare(prior, lb, ub, r) -> Vector

One draw of `@dprior/draw.m` (priors truncated to [lb, ub]): the uniform group from `rand`, the normal group from `randn` (the streams `r`,
Octave's with `random=:octave`), then the gamma, beta, inverse gamma 1, inverse gamma 2 and Weibull groups from `gamrnd`, `betarnd` and `wblrnd`
(src/replay.jl) in this order, each group redrawn at the entries outside [lb, ub] (the whole uniform group, as draw.m does).
"""
function prior_draw_dynare(p::Prior, lb::AbstractVector, ub::AbstractVector, r)
    x = fill(NaN, length(p.shape))
    oob(idx) = [k for k in eachindex(idx) if (x[idx[k]] > ub[idx[k]]) | (x[idx[k]] < lb[idx[k]])]
    idx = findall(==(5), p.shape)
    if !isempty(idx)
        mk() = _urand(r, length(idx)) .* (p.p4[idx] .- p.p3[idx]) .+ p.p3[idx]
        x[idx] = mk()
        while !isempty(oob(idx))
            x[idx] = mk()
        end
    end
    idx = findall(==(3), p.shape)
    if !isempty(idx)
        x[idx] = _nrand(r, length(idx)) .* p.p7[idx] .+ p.p6[idx]
        bad = oob(idx)
        while !isempty(bad)
            j = idx[bad]
            x[j] = _nrand(r, length(j)) .* p.p7[j] .+ p.p6[j]
            bad = oob(idx)
        end
    end
    makers = (
        (2, j -> vec(gamrnd(p.p6[j], p.p7[j])) .+ p.p3[j]),
        (1, j -> (p.p4[j] .- p.p3[j]) .* vec(betarnd(p.p6[j], p.p7[j])) .+ p.p3[j]),
        (4, j -> sqrt.(1.0 ./ vec(gamrnd(p.p7[j] ./ 2, 2.0 ./ p.p6[j]))) .+ p.p3[j]),
        (6, j -> 1.0 ./ vec(gamrnd(p.p7[j] ./ 2, 2.0 ./ p.p6[j])) .+ p.p3[j]),
        (8, j -> vec(wblrnd(p.p7[j], p.p6[j])) .+ p.p3[j]))
    for (code, make) in makers
        idx = findall(==(code), p.shape)
        isempty(idx) && continue
        x[idx] = make(idx)
        bad = oob(idx)
        while !isempty(bad)
            j = idx[bad]
            x[j] = make(j)
            bad = oob(idx)
        end
    end
    x
end

# ------------------------------------------------------------------------------------------------------------ INFO(1) of a draw
"""
Dynare's `INFO(1)` of `dynare_resolve` at the parameter vector `theta` (0 when the model solves): 20 / 21 / 24 / 26 for the steady state,
3 / 4 / 5 / 7 for Blanchard-Kahn, 6 for a decision rule that is NaN or Inf (and the complex steady state or Jacobian codes of Octave mode).
"""
_prior_solve_info(est::Estimation, theta::AbstractVector) = Int(_prior_solve_infovec(est, theta)[1])
"The `info` vector of `dynare_resolve`/`evaluate_steady_state` at `theta`: `[code, info(2)]` (info(2) is resid'*resid for code 20, NaN where JDyn has no value)."
function _prior_solve_infovec(est::Estimation, theta::AbstractVector)
    try
        ys, G, Hs, params = solve(est, theta)
        restrictions = _endo_restrictions(est.model)
        if !isempty(restrictions)
            v = _restriction_info(restrictions, est, theta, ys, G, Hs, params, covariances(est, theta)[1])
            v[1] == 0 || return [v[1], v[2]]
        end
        return [0.0, NaN]
    catch e
        m = est.model
        if e isa SteadyStateError
            c = e.code in (19, 21, 22, 23, 24) ? e.code :
                (e.code == 24 || occursin("NaN or Inf", e.msg)) ? 24 : occursin("strictly positive", e.msg) ? 26 : e.code == 22 ? 22 : 20
            return [Float64(c), c in (19, 20, 21, 23) ? e.penalty : NaN]
        elseif e isa LoglinearError
            return [26.0, isfinite(e.penalty) ? e.penalty : NaN]
        elseif e isa BlanchardKahnError
            e.code in (6, 8, 10) && return [Float64(e.code), e.penalty]                  # stochastic_solvers.m's Jacobian checks
            occursin("NaN or Inf", e.msg) && return [6.0, NaN]
            return [occursin("0/0", e.msg) ? 7.0 : occursin("rank condition", e.msg) ? 5.0 : occursin("indeterminacy", e.msg) ? 4.0 : 3.0, isfinite(e.penalty) ? e.penalty : NaN]
        elseif e isa DomainError || e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException
            return [20.0, NaN]
        end
        rethrow()
    end
end

# ------------------------------------------------------------------------------------------------------------ prior_sampler.m
const _PRIOR_COUNTERS = Dict(1 => :static_undefined, 2 => :dll, 3 => :bk_unstability, 4 => :bk_indeterminacy, 5 => :bk_singularity,
                             6 => :complex_jacobian, 19 => :steadystate_file_exit, 20 => :no_steadystate, 21 => :complex_steadystate,
                             22 => :nan_steadystate, 23 => :complex_params, 24 => :nan_params, 26 => :nonpositive_steadystate,
                             49 => :endogenous_prior_violation)

"The `results` structure of `prior_sampler.m`."
struct PriorSamplerResults
    bk_indeterminacy_share::Float64
    bk_unstability_share::Float64
    bk_singularity_share::Float64
    dll_problem_share::Float64
    ss_problem_share::Float64
    ss_complex_share::Float64
    ss_nonpositive_share::Float64
    ass_problem_share::Float64
    jacobian_problem_share::Float64
    endogenous_prior_violation_share::Float64
    garbage_share::Float64
    mean::Vector{Float64}
    variance::Matrix{Float64}
    mass::Float64
    params::Matrix{Float64}          # one row per draw
    info::Vector{Int}
    files::Vector{String}
end

"`recursive_prior_moments` of prior_sampler.m: `m0`, `s0` the moments after `iter - 1` draws, `x` the new draw."
function _recursive_prior_moments(m0::Vector{Float64}, s0::Matrix{Float64}, x::Vector{Float64}, iter::Int)
    m1 = m0 .+ (x .- m0) ./ iter
    qq = m1 * m1'
    s1 = s0 .+ ((x * x' .- qq .- s0) .+ (iter - 1) .* (m0 * m0' .- qq')) ./ iter
    m1, s1
end

"`<fname>/prior`: the directory of the prior files."
prior_directory(m::Model) = output_folder(m, "prior")

function _prior_drsave(ws, est)
    dr0 = get(ws.oo_, "dr", nothing)
    mb = Float64(_optf(ws, "MaximumNumberOfMegaBytes", 111.0))
    size_ = dr0 isa MStruct ? _dr_megabytes(dr0) : 0.0
    !(size_ * _optf(ws, "prior_mc", 20000.0) > mb)
end

"""
    prior_sampler!(ws, est, drsave; nsim) -> PriorSamplerResults

`prior_sampler(drsave, M_, bayestopt_, options_, oo_, estim_params_)`: `options_.prior_mc` draws of the prior (`prior_draw_dynare`), the model
solved at each, `<fname>/prior/draws/prior_draws<k>.mat` written (`pdraws`, `estim_params_`) and the shares of the failures counted.
"""
function prior_sampler!(ws, est::Estimation, drsave::Bool; nsim::Integer=Int(_optf(ws, "prior_mc", 20000.0)))
    m = est.model
    pr = est.prior
    dir = joinpath(prior_directory(m), "draws")
    mkpath(dir)
    npar = est.n
    lb, ub = prior_bounds(pr, Float64(est.options["prior_trunc"]))
    rng = dynare_rng(ws)
    per_file = ceil(Int, _optf(ws, "MaxNumberOfBytes", 1e8) / npar / m.n_endo / 8)
    sizes = nsim <= per_file ? [nsim] : (nf = ceil(Int, nsim / per_file); vcat(fill(per_file, nf - 1), nsim - per_file * (nf - 1)))
    ep = MatStruct(_estim_params_pairs(est)...)
    dr0 = get(ws.oo_, "dr", nothing)
    counts = Dict{Symbol,Int}(v => 0 for v in values(_PRIOR_COUNTERS)); unknown = 0
    mean_ = zeros(npar); cov_ = zeros(npar, npar)
    params_all = fill(NaN, nsim, npar); info_all = zeros(Int, nsim)
    newblock(n) = drsave ? (c = Matrix{Any}(undef, n, 3); fill!(c, zeros(0, 0)); c) : fill(NaN, n, npar + 1)
    block = newblock(sizes[1])
    line, fnum = 0, 0
    files = String[]
    for it in 1:nsim
        theta = prior_draw_dynare(pr, lb, ub, rng)
        info = _prior_solve_info(est, theta)
        params_all[it, :] = theta; info_all[it] = info
        line += 1
        if drsave
            block[line, 1] = reshape(theta, :, 1)
            block[line, 2] = Float64(info)
            info == 0 && (block[line, 3] = _ms_to_mat(_posterior_draw_rules(ws, est, reshape(theta, 1, :), dr0)[1]))
        else
            block[line, 1:npar] = theta
            block[line, npar+1] = info
        end
        if info == 0
            mean_, cov_ = _recursive_prior_moments(mean_, cov_, theta, it)
        else
            c = get(_PRIOR_COUNTERS, info, nothing)
            c === nothing ? (unknown += 1) : (counts[c] += 1)
        end
        if line == sizes[fnum+1]
            fnum += 1
            f = joinpath(dir, "prior_draws$(fnum).mat")
            mat5_write(f, "pdraws" => block, "estim_params_" => ep)
            push!(files, f)
            fnum < length(sizes) && (block = newblock(sizes[fnum+1]))
            line = 0
        end
    end
    n = nsim
    sh(k) = counts[k] / n
    garbage = sh(:bk_indeterminacy) + sh(:bk_unstability) + sh(:bk_singularity) + sh(:dll) + sh(:no_steadystate) + sh(:steadystate_file_exit) +
              sh(:complex_steadystate) + sh(:nonpositive_steadystate) + sh(:complex_jacobian) + sh(:endogenous_prior_violation) + unknown / n
    PriorSamplerResults(sh(:bk_indeterminacy), sh(:bk_unstability), sh(:bk_singularity), sh(:dll), sh(:no_steadystate), sh(:complex_steadystate),
                        sh(:nonpositive_steadystate), sh(:steadystate_file_exit), sh(:complex_jacobian), sh(:endogenous_prior_violation),
                        garbage, mean_, cov_, 1 - garbage, params_all, info_all, files)
end

# ------------------------------------------------------------------------------------------------------------ set_prior.m: definition.mat
"""
`set_prior.m`'s `<fname>/prior/definition.mat` (`bayestopt_`), written when it is absent or when the prior has changed (`any(p - old.p)`; Octave's
`any` does not count a NaN difference, as for the mode of a uniform prior).
"""
function write_prior_definition!(est::Estimation)
    m = est.model
    path = joinpath(prior_directory(m), "definition.mat")
    pr = est.prior
    mode = prior_mode(pr)
    mode[pr.shape .== 0] .= 0.0
    col(v) = reshape(Float64.(v), :, 1)
    js = est.jscale_individual
    names = Matrix{Any}(undef, est.n, 1)
    for (i, nm) in enumerate(est.names)
        names[i, 1] = nm
    end
    bt = Dict{String,Vector{Float64}}("pshape" => Float64.(pr.shape), "p1" => pr.p1, "p2" => pr.p2, "p3" => pr.p3, "p4" => pr.p4, "p5" => mode,
                                      "p6" => pr.p6, "p7" => pr.p7, "jscale" => Float64.(js))
    if isfile(path)
        old = try mat_read(path)["bayestopt_"] catch; nothing end
        if old !== nothing && all(k -> haskey(old, k) && length(old[k]) == length(bt[k]), ("p1", "p2", "p3", "p4", "p5", "p6", "p7"))
            same = true
            for k in ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
                d = bt[k] .- vec([Float64.(old[k]);])         # one parameter: MAT reads a scalar back
                any(x -> x != 0 && !isnan(x), d) && (same = false; break)
            end
            same && return path
        end
        rm(path)
    end
    mat5_write(path, "bayestopt_" => MatStruct(["pshape", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "jscale", "name"],
                                               Any[col(bt["pshape"]), col(bt["p1"]), col(bt["p2"]), col(bt["p3"]), col(bt["p4"]), col(mode), col(bt["p6"]),
                                                   col(bt["p7"]), col(bt["jscale"]), names]))
    path
end

# ------------------------------------------------------------------------------------------------------------ displays
_f46(x) = isnan(x) ? "   NaN" : isinf(x) ? (x > 0 ? "   Inf" : "  -Inf") : Printf.format(Printf.Format("%6.4f"), x)

function _prior_print_table(ws, est::Estimation)
    p = est.prior
    q = (1.0 - Float64(_optf(ws, "prior_interval", 0.9))) / 2.0
    hlb, hub = prior_bounds(p, q)
    lb, ub = prior_bounds(p, Float64(est.options["prior_trunc"]))
    mode = prior_mode(p)
    names = [dynare_parameter_name(est, i) for i in 1:est.n]
    rows = String[]
    for i in 1:est.n
        sh = p.shape[i]
        lo, hi = p.p3[i], p.p4[i]
        if sh in (1, 5)
            isinf(lb[i]) || (lo = max(lo, lb[i]))
            isinf(ub[i]) || (hi = min(hi, ub[i]))
        elseif sh in (2, 4, 6, 8)
            isinf(lb[i]) || (lo = max(lo, lb[i]))
            hi = isinf(ub[i]) ? Inf : ub[i]
        elseif sh == 3
            lo = (isinf(p.p3[i]) && isinf(lb[i])) ? -Inf : (isinf(lb[i]) ? p.p3[i] : max(p.p3[i], lb[i]))
            hi = (isinf(p.p4[i]) && isinf(ub[i])) ? Inf : (isinf(ub[i]) ? p.p4[i] : min(p.p4[i], ub[i]))
        else
            error("get_prior_info:: Dynare bug!")
        end
        mstr = isnan(mode[i]) ? "NaN" : _f46(mode[i])
        push!(rows, string(rpad(_PRIOR_NAMES[sh], 19), " \t ", _f46(p.p1[i]), " \t ", mstr, " \t ", _f46(p.p2[i]), " \t ", _f46(lo), " \t ", _f46(hi), " \t ",
                           _f46(hlb[i]), " \t ", _f46(hub[i])))
    end
    # print_table_prior.m: strvcat tables (rows padded with blanks to the widest), the names on the left of the table; names wider than the
    # 10 characters of "PARAMETER " resize the lines of the left column and separate the two with a "--" column
    w = max(length.(names)..., length("PARAMETER "))
    resize = any(n -> length(n) > 10, names)
    T1 = vcat(["-"^w, "PARAMETER ", "-"^w], names, ["-"^w])
    T2 = vcat(["-"^133, "Prior shape      \t Prior mean \t Prior mode \t Prior std. \t Prior lb \t Prior ub \t Prior HPD lb \t Prior HPH ub", "-"^133],
              rows, ["-"^133])
    w2 = maximum(length, T2)
    println("\n")
    for k in eachindex(T1)
        sep = !resize ? "" : (k == 1 || k == 3 || k == length(T1) ? "--" : "  ")
        println(rpad(T1[k], w), sep, rpad(T2[k], w2))
    end
    println("\n")
end

function _prior_print_results(ws, r::PriorSamplerResults)
    println("\n")
    println("Prior mass = ", _num2str(r.mass))
    println("BK indeterminacy share                = ", _num2str(r.bk_indeterminacy_share))
    println("BK unstability share                  = ", _num2str(r.bk_unstability_share))
    println("BK singularity share                  = ", _num2str(r.bk_singularity_share))
    println("Complex Jacobian share                = ", _num2str(r.jacobian_problem_share))
    println("mjdgges crash share                   = ", _num2str(r.dll_problem_share))
    println("Steady state problem share            = ", _num2str(r.ss_problem_share))
    println("Complex steady state share            = ", _num2str(r.ss_complex_share))
    println("Endogenous prior violation share      = ", _num2str(r.endogenous_prior_violation_share))
    _optb(ws, "loglinear", false) && println("Nonpositive steady state share        = ", _num2str(r.ss_nonpositive_share))
    println("Analytical steady state problem share = ", _num2str(r.ass_problem_share))
    println("\n")
end

"`print_moments_implied_prior.m` (strvcat tables: rows padded to the longest, columns joined by two blanks)."
function _prior_print_implied(m::Model, mm, vm, mv, vv)
    n = orig_endo_nbr(m)
    names = m.endo_names[1:n]
    println("(Implied) Prior moments of the endogenous variables' expectation")
    println("-"^64)
    function table(cols::Vector{Vector{String}})
        w = [maximum(length, c) for c in cols]
        nr = length(cols[1])
        lines = [join([rpad(cols[j][i], w[j]) for j in eachindex(cols)], "  ") for i in 1:nr]
        l0 = "-"^(length(lines[1]) + 1)
        println(l0); println(lines[1]); println(l0)
        foreach(println, lines[2:end]); println(l0)
    end
    t1 = vcat(["VARIABLE "], names)
    t2 = vcat(["Prior mean \t Prior st. dev."], [Printf.format(Printf.Format(" %6.4f \t %6.4f"), mm[i], sqrt(vm[i])) for i in 1:n])
    println("\n"); table([t1, t2]); println("\n")
    println("(Implied) Prior moments of the endogenous variables' (co)variance")
    println("-"^61)
    a, b, c, d = ["VARIABLE-1"], ["VARIABLE-2"], ["Prior mean"], ["Prior st.dev."]
    for i in 1:n, j in i:n
        push!(a, names[i]); push!(b, names[j])
        push!(c, Printf.format(Printf.Format("%12.8f"), mv[i, j])); push!(d, Printf.format(Printf.Format("%12.8f"), vv[i, j]))
    end
    println("\n"); table([a, b, c, d]); println("\n")
end

# ------------------------------------------------------------------------------------------------------------ the sub-commands
"The Estimation of the `prior` command: prior.m sets options_.order = 1 (and qz_criterium) for the duration of the command."
function _prior_est(ws)
    old = get(ws.options_, "order", nothing)
    ws.options_.order = 1.0
    try
        e = get(ws.state, :est_init, nothing)
        e isa Estimation && e.options["order"] != 1 && delete!(ws.state, :est_init)
        _pp_est(ws)
    finally
        old === nothing ? delete!(ws.options_, "order") : (ws.options_.order = old)
    end
end

"The first and second order moments of the original endogenous variables at one parameter vector (`disp_th_moments`: mean and variance)."
function _prior_th_moments(est::Estimation, theta::AbstractVector, ivar::Vector{Int})
    m = est.model
    sol = first_order(m; params=model_params(est, theta), qz_criterium=est.options["qz_criterium"], loglinear=est.options["loglinear"])
    Sigma, _ = local_covariances(est, Float64.(theta))
    R = Rules(m, as_dr(sol))
    o = copy(_moment_options(est, 0)); o["nodecomposition"] = true
    gamma, stat = _th_autocovariances(R, Sigma, ivar, o)
    mean_ = Float64.(sol.steady_state[ivar])
    for k in eachindex(ivar)
        k in stat || (mean_[k] = NaN)
    end
    mean_, Matrix{Float64}(gamma[1]), sol, Sigma
end

"`get_error_message.m` (src/dynare_errors.jl) for the `info` vector `_prior_solve_infovec` returns."
_info_message(info::AbstractVector, est::Estimation) = dynare_error_message(info; linear=_est_flag(get(est.options, "linear", false)),
                                                                               qz_zero_threshold=Float64(get(est.options, "qz_zero_threshold", 1e-6)))

function _prior_moments_at_mode(ws, est::Estimation)
    x = prior_mode(est.prior)
    k = isnan.(x)
    x[k] = est.prior.p1[k]
    infov = _prior_solve_infovec(est, x)
    info = Int(infov[1])
    if info != 0
        println()
        println("Cannot solve the model on the prior mode (info = $info, $(_info_message(infov, est)))")
        println()
        return true                                      # prior.m returns here: the rest of the command is skipped
    end
    m = est.model
    ivar = collect(1:orig_endo_nbr(m))
    mean_, V, sol_, Sigma_ = _prior_th_moments(est, x, ivar)
    ws.oo_.steady_state = _col(Float64.(vec(sol_.steady_state)))          # prior.m: resol's oo_ is kept
    if _optb(ws, "TeX", false) && !_optb(ws, "noprint", false)       # disp_th_moments.m writes the th_* tables when options_.TeX
        mom_ = theoretical_moments(m, as_dr(sol_); Sigma_e=Sigma_, order=1)
        tex_theoretical_moments(m, mom_; loglinear=_est_flag(get(est.options, "loglinear", false)))
    end
    if !_optb(ws, "noprint", false)
        println("\nMOMENTS OF ENDOGENOUS VARIABLES (at the prior mode)\n")
        println(rpad("VARIABLE", 16), lpad("MEAN", 14), lpad("STD. DEV.", 14), lpad("VARIANCE", 14))
        for (i, v) in enumerate(ivar)
            s2 = V[i, i]
            println(rpad(m.endo_names[v], 16), lpad(Printf.format(Printf.Format("%.4f"), mean_[i]), 14),
                    lpad(Printf.format(Printf.Format("%.4f"), s2 >= 0 ? sqrt(s2) : NaN), 14), lpad(Printf.format(Printf.Format("%.4f"), s2), 14))
        end
        println()
    end
    false
end

function _prior_draw_files(m::Model)
    d = joinpath(prior_directory(m), "draws")
    isdir(d) || return String[]
    sort([joinpath(d, f) for f in readdir(d) if startswith(f, "prior_draws")])
end

"The draws of the prior_draws files in file and row order: `(theta, info)` of every row."
function _prior_draws_from_files(m::Model, npar::Int)
    P = Vector{Vector{Float64}}(); I = Int[]
    numeric = false
    for f in _prior_draw_files(m)
        pd = mat_read(f)["pdraws"]
        numeric = pd isa AbstractMatrix{Float64}
        if numeric
            for j in axes(pd, 1)
                push!(P, Float64.(pd[j, 1:npar])); push!(I, Int(pd[j, end]))
            end
        else
            for j in axes(pd, 1)
                push!(P, Float64.(vec(pd[j, 1]))); push!(I, Int(pd[j, 2]))
            end
        end
    end
    P, I, numeric
end

function _prior_distribution(ws, est::Estimation, want_moments::Bool, want_irfs::Bool)
    m = est.model
    n = orig_endo_nbr(m)
    nsim = Int(_optf(ws, "prior_mc", 20000.0))
    P, I, _ = _prior_draws_from_files(m, est.n)
    ivar = collect(1:n)
    out = Pair{String,Any}[]
    F = S = nothing
    irfs = nothing
    nirf = Int(_optf(ws, "irf", 40.0))
    if want_moments
        F = fill(NaN, n, nsim); S = fill(NaN, n, n, nsim)
    end
    sel = Int[]
    if want_irfs
        shocks = _optf(ws, "irf_shocks", nothing)
        names = _shock_list(shocks, m)
        sel = sort(unique(Int[findfirst(==(s), m.exo_names) for s in names]))
        irfs = Dict(i => fill(NaN, n, nirf, nsim) for i in sel)
    end
    relative = _optb(ws, "relative_irf", false)
    tiny = Float64(_optf(ws, "add_tiny_number_to_cholesky", 1e-14))
    bugs = _optb(ws, "replicate_dynare_bugs", false)
    for (it, (theta, info)) in enumerate(zip(P, I))
        (info == 0 && it <= nsim) || continue
        mean_, V, sol, Sigma = _prior_th_moments(est, theta, ivar)
        if want_moments
            F[:, it] = mean_; S[:, :, it] = V
        end
        if want_irfs
            cs = get_lower_cholesky_covariance(Sigma; add_tiny=tiny)
            for i in sel
                if cs[i, i] > 5e-7
                    if n != m.n_endo && dynare_bug("prior-irfs-auxiliary-variables", bugs)
                        throw(EstimationError("prior: =: nonconformant arguments (op1 is $(n)x$(nirf), op2 is $(m.n_endo)x$(nirf)) (Dynare 7.2's irfs(distribution) stores the responses of all the endogenous variables, auxiliary ones included, in arrays of the original ones)"))
                    end
                    y = permutedims(irf(sol, cs[:, i]; periods=nirf))[1:n, :]
                    relative && (y = 100.0 .* y ./ cs[i, i])
                    irfs[i][:, :, it] = y
                end
            end
        end
    end
    path = joinpath(prior_directory(m), "$(m.name)_endogenous_variables_prior_draws.mat")
    vars = Pair{String,Any}[]
    if want_moments
        push!(vars, "FirstOrderMoments" => F, "SecondOrderMoments" => S)
    end
    if want_irfs
        push!(vars, "ImpulseResponseFunctions" => MatStruct(String[m.exo_names[i] for i in sel], Any[irfs[i] for i in sel]))
    end
    isempty(vars) || mat5_write(path, vars...)
    if want_moments && !_optb(ws, "noprint", false)
        keepF = [k for k in 1:nsim if !any(isnan, view(F, :, k))]
        keepS = [k for k in 1:nsim if !any(isnan, view(S, :, :, k))]
        F2, S2 = F[:, keepF], S[:, :, keepS]
        ef = vec(sum(F2; dims=2)) ./ size(F2, 2)
        vf = vec(sum((F2 .- ef) .^ 2; dims=2)) ./ size(F2, 2)
        es = dropdims(sum(S2; dims=3); dims=3) ./ size(S2, 3)
        vs = dropdims(sum((S2 .- es) .^ 2; dims=3); dims=3) ./ size(S2, 3)
        _prior_print_implied(m, ef, vf, es, vs)
    end
    nothing
end

function _prior_optimize(ws, est::Estimation)
    mc = _optf(ws, "mode_compute", 5.0)
    mc = (mc isa Real) ? Int(mc) : 5
    mc in (4, 5) || throw(EstimationError("prior optimize: JDyn maximises the prior density with newrat (mode_compute=5, Dynare's default) or csminwel (mode_compute=4) only; got mode_compute=$mc"))
    p = est.prior
    rng = dynare_rng(ws)
    x1 = copy(p.p1)
    scale, it = 1.0, 0
    local xinit
    while true
        xinit = x1 .+ scale .* _nrand(rng, length(x1))
        if all(xinit .> p.p3) && all(xinit .< p.p4)
            _prior_solve_info(est, xinit) == 0 && break
        elseif it == 2000
            scale /= 1.1; it = 0
        else
            it += 1
        end
    end
    # minus_logged_prior_density.m: outside the support (info 41, 42) or where the model does not solve, Inf with the endogenous penalty
    function fcn(x)
        x = Float64.(x)
        if any(x .< p.p3)
            k = x .< p.p3
            return (Inf, 41, sum(abs2, p.p3[k] .- x[k]), Float64[])
        end
        if any(x .> p.p4)
            k = x .> p.p4
            return (Inf, 42, sum(abs2, x[k] .- p.p4[k]), Float64[])
        end
        info = _prior_solve_info(est, x)
        if info != 0
            return (Inf, info, 0.1, Float64[])
        end
        v = -logpdf(p, x)
        isfinite(v) || return (Inf, 40, 0.1, Float64[])
        (v, 0, 0.0, Float64[])
    end
    opt = merge(line_optim(est.model, mc), _parse_optim_opt(est.options["optim_opt"]))
    try; refuse_useparallel(opt, "the prior optimisation (mode_compute=$mc)"); catch err; err isa FminconError ? throw(EstimationError(err.msg)) : rethrow(); end
    local xp
    if mc == 5
        crit = Float64(get(opt, "TolFun", 1e-5))
        r = newrat(fcn, xinit, p.p3, p.p4; ftol=crit, nit=Int(get(opt, "MaxIter", 1000)), htol=Float64(get(opt, "TolGstep", NaN)),
                   htol_rel=Float64(get(opt, "TolGstepRel", NaN)), gradient_epsilon=Float64(get(line_optim(est.model, 4), "NumgradEpsilon", 1e-6)))
        xp = r[1]
    else
        r = csminwel(x -> (f = fcn(x); (f[1], f[2], f[3])), xinit; crit=Float64(get(opt, "TolFun", 1e-7)), nit=Int(get(opt, "MaxIter", 1000)),
                     method=Int(get(opt, "NumgradAlgorithm", 2)), epsilon=Float64(get(opt, "NumgradEpsilon", 1e-6)), rng=rng)
        xp = r[2]
    end
    mode = prior_mode(p)
    println("\n")
    println("------------------")
    println("PRIOR OPTIMIZATION")
    println("------------------")
    println()
    for i in 1:est.n
        println("parameter $i: ", dynare_parameter_name(est, i), ".")
        println("  Initial condition ........ ", _num2str(xinit[i]), ".")
        println("  Prior mode ............... ", _num2str(mode[i]), ".")
        println("  Optimized prior mode ..... ", _num2str(xp[i]), ".")
        println()
    end
    println("\n")
    xp
end

# ------------------------------------------------------------------------------------------------------------ the command
function _prior_command!(ws, words::Vector{String})
    _sync_restrictions!(ws)
    if isempty(words) || words == ["help"]
        return nothing
    end
    m = ws.model
    haskey(m.options, "estimated_params") || (@warn "No prior detected!"; return nothing)
    est = _prior_est(ws)
    if !is_bayesian(est.prior)
        @warn "No prior detected!"
        return nothing
    end
    any(w -> w in _PRIOR_WORDS, words) || throw(ModelError("prior: Unexpected arguments!"))
    # set_prior.m and dynare_estimation_init.m: <fname>/prior/definition.mat, oo_.prior, the state-space fields of oo_.dr
    write_prior_definition!(est)
    oo = ws.oo_
    _store_prior!(oo, est)
    _store_dr_estimation!(oo, m)
    ws.options_.varlist = Cell(Any[String(x) for x in m.endo_names], (length(m.endo_names), 1))
    ws.options_.number_of_observed_variables = Float64(length(m.varobs))
    ws_ = Set(words)
    dist = "moments(distribution)" in ws_ || "irfs(distribution)" in ws_
    if "plot" in ws_
        gf_ = _graph_format_option(ws)
        _optb(ws, "TeX", false) && (get(ws.options_, "graph_format", nothing) === nothing ||                    # Dynare's default graph_format is eps
                                    "eps" in lowercase.(String.(gf_ isa AbstractString ? [gf_] : gf_))) && tex_priors_loader(est.model, est.n)
        _figs_on(ws) && _emit_figures!(ws, prior_figures(est))
    end
    "table" in ws_ && _prior_print_table(ws, est)
    if "simulate" in ws_
        _prior_print_results(ws, prior_sampler!(ws, est, dist))
    end
    "optimize" in ws_ && _prior_optimize(ws, est)
    if "moments" in ws_ && _prior_moments_at_mode(ws, est)
        # `return` inside prior.m: options_.order = 1 (set for the duration of the command) is not restored
        dynare_bug("prior-order-not-restored", _optb(ws, "replicate_dynare_bugs", false)) && (ws.options_.order = 1.0)
        return nothing
    end
    if dist
        "simulate" in ws_ || prior_sampler!(ws, est, true)
        _prior_distribution(ws, est, "moments(distribution)" in ws_, "irfs(distribution)" in ws_)
    end
    nothing
end

bi!("prior") do I, a, nout
    all(x -> x isa AbstractString, a) || _unsup("prior: the arguments are the names of the sub-commands", "function")
    ws = _pfo_ws(I)
    _apply_matlab_options!(ws)
    _model_to_M!(ws)
    logged_guess = _estimation_init_logged_ss!(ws)          # estimation-init-logged-steady-state (src/results.jl): prior.m calls dynare_estimation_init
    try
        logged_guess && _logged_guess_init_solve!(ws)
        _prior_command!(ws, String[String(x) for x in a])
    catch e
        (logged_guess && (err = _logged_guess_error(e)) !== nothing) ? throw(err) : rethrow()
    end
    Any[]
end

# ------------------------------------------------------------------------------------------------------------ compute_moments_varendo('prior')
"`get_variables_list`: `options_.varlist`, or `options_.varobs` when it is empty (the variables whose moments are computed for every draw)."
function _prior_varlist(ws, est::Estimation)
    v = _optf(ws, "varlist", nothing)
    # dynare_estimation.m: options_.varlist = check_list_of_variables(...) (the list after `estimation`, or consider_all_endogenous & co)
    dflt() = try moment_variable_list(est) catch; String[x for x in est.varobs] end
    v === nothing && return dflt()
    l = v isa Cell ? String[String(x) for x in v.items] : v isa AbstractString ? String[v] : String[String(x) for x in v]
    isempty(l) ? dflt() : l
end

"The rows `ridx` and columns `cidx` of the first two dimensions of a family's arrays."
function _sub_family(f::Union{Nothing,MomentFamily}, ridx, cidx)
    f === nothing && return nothing
    sel(a) = a === nothing ? nothing : a[ridx, cidx, ntuple(_ -> Colon(), ndims(a) - 2)...]
    MomentFamily(sel(f.mean), sel(f.median), sel(f.variance), sel(f.hpd_inf), sel(f.hpd_sup), sel(f.deciles), sel(f.density))
end

"""
`oo_.PriorTheoreticalMoments.dsge` (`prior_analysis` through `compute_moments_varendo('prior')`): the draws of `prior_sampler` are made when
`check_prior_analysis_data` finds none (no draws folder or file) or finds `definition.mat` newer than the last draws file, else the files are
used; the moments of the draws that solve go through the posterior-moments code. Covariances, contemporaneous correlations and the
decompositions are reported for the variables of `var_list`, the correlations for all of `options_.varlist`.
"""
function _prior_theoretical_moments(ws, est::Estimation, var_list::Vector{String})
    m = est.model
    files = _prior_draw_files(m)
    defn = joinpath(prior_directory(m), "definition.mat")
    stale = !isempty(files) && isfile(defn) && mtime(defn) > mtime(files[end])
    isdir(joinpath(prior_directory(m), "draws")) || println("check_prior_analysis_data:: Can't find any prior draws file!")
    isempty(files) || stale ? prior_sampler!(ws, est, _prior_drsave(ws, est)) : nothing
    P, I, numeric = _prior_draws_from_files(m, est.n)
    bugs = _optb(ws, "replicate_dynare_bugs", false)
    # dsge_simulated_theoretical_covariance.m reads the draws files as `temp.pdraws{linee,1}` / `dr = temp.pdraws{linee,2}`: it stops on a file
    # without decision rules (numeric pdraws) and at the first draw that did not solve (its decision rule is empty, or the INFO code)
    numeric && dynare_bug("prior-moments-no-saved-dr", bugs) &&
        throw(EstimationError("compute_moments_varendo: matrix cannot be indexed with { (dsge_simulated_theoretical_covariance reads pdraws{linee,1} of a prior_draws file written without decision rules: they did not fit in options_.MaximumNumberOfMegaBytes)"))
    k = findfirst(!=(0), I)
    k !== nothing && dynare_bug("prior-moments-failed-draws", bugs) &&
        throw(EstimationError("compute_moments_varendo: $(k == 1 ? "scalar" : "matrix") cannot be indexed with . (th_autocovariances reads the decision rule of prior draw $k, which did not solve the model: info = $(I[k]))"))
    ok = isempty(P) ? zeros(0, est.n) : permutedims(reduce(hcat, P[I .== 0]))
    V = _prior_varlist(ws, est)
    miss = [v for v in var_list if !(v in V)]
    isempty(miss) || throw(EstimationError("compute_moments_varendo: $(miss[1]) is not in options_.varlist (the variables whose moments the prior draws are processed for)"))
    steps = _optf(ws, "conditional_variance_decomposition", nothing)
    steps = steps === nothing ? Int[] : Int.(round.(Float64.(steps isa Real ? [steps] : vec(collect(steps)))))
    r = posterior_theoretical_moments(est; params=ok, var_list=V, ar=Int(_optf(ws, "ar", 5.0)), steps=steps,
                                      nodecomposition=_optb(ws, "nodecomposition", false),
                                      contemporaneous_correlation=_optb(ws, "contemporaneous_correlation", false),
                                      mh_conf_sig=Float64(_optf(ws, "mh_conf_sig", 0.9)), kind="Prior")
    keep = var_list
    ridx = Int[findfirst(==(v), V) for v in keep]
    r2 = PosteriorTheoreticalMoments(var_names=keep, exo_names=r.exo_names, me_var_names=[v for v in r.me_var_names if v in keep], steps=r.steps, ar=r.ar,
        mh_conf_sig=r.mh_conf_sig, n_draws=r.n_draws, covariance=_sub_family(r.covariance, ridx, ridx),
        contemporaneous_correlation=_sub_family(r.contemporaneous_correlation, ridx, ridx), correlation=nothing,
        variance_decomposition=_sub_family(r.variance_decomposition, ridx, :),
        variance_decomposition_me=_sub_family(r.variance_decomposition_me, Int[i for (i, v) in enumerate(r.me_var_names) if v in keep], :),
        conditional_variance_decomposition=_sub_family(r.conditional_variance_decomposition, ridx, :),
        conditional_variance_decomposition_me=_sub_family(r.conditional_variance_decomposition_me, Int[i for (i, v) in enumerate(r.me_var_names) if v in keep], :),
        kind="Prior", params=r.params, draws=nothing)
    D1 = MStruct(); store_moments!(D1, r)
    D2 = MStruct(); store_moments!(D2, r2)
    d1 = D1["PriorTheoreticalMoments"]["dsge"]; d2 = D2["PriorTheoreticalMoments"]["dsge"]
    out = MStruct()
    for k in keys(d1)
        out[k] = k == "correlation" ? d1[k] : get(d2, k, d1[k])
    end
    out
end

bi!("compute_moments_varendo") do I, a, nout
    (length(a) in (5, 6) && a[1] isa AbstractString && lowercase(String(a[1])) == "prior" && a[2] isa MStruct && a[3] isa MStruct && a[4] isa MStruct) ||
        _unsup("compute_moments_varendo other than ('prior', options_, M_, oo_, estim_params_[, var_list_]) (the posterior moments are those of the estimation command, moments_varendo)", "function")
    ws = _pfo_ws(I)
    _apply_matlab_options!(ws)
    _model_to_M!(ws)
    oo = clone(a[4])
    haskey(oo, "PriorTheoreticalMoments") && delete!(oo, "PriorTheoreticalMoments")
    println("Estimation::compute_moments_varendo: I'm computing endogenous moments (this may take a while)... ")
    order = Int(_optf(ws, "order", 2.0))               # Dynare's default options_.order is 2
    if order == 1
        if _optb(ws, "one_sided_hp_filter", false)
            println("Estimation::compute_moments_varendo: theoretical moments incompatible with one-sided HP filter. Skipping computations.")
            return Any[oo]
        end
    elseif !_optb(ws, "pruning", false)
        println("Estimation::compute_moments_varendo: theoretical moments at order>1 require pruning. Skipping computations.")
        return Any[oo]
    end
    est = _prior_est(ws)
    var_list = if length(a) == 6
        v = a[6]
        v isa Cell ? String[String(x) for x in v.items] : v isa AbstractString ? String[v] : String[String(x) for x in v]
    else
        String[x for x in est.varobs]
    end
    isempty(var_list) && return Any[oo]
    order == 1 || _unsup("compute_moments_varendo('prior') at order > 1", "function")
    is_bayesian(est.prior) || throw(ModelError("compute_moments_varendo: no prior"))
    write_prior_definition!(est)
    dsge = _prior_theoretical_moments(ws, est, var_list)
    P = MStruct(); P["dsge"] = dsge
    oo["PriorTheoreticalMoments"] = P
    Any[oo]
end
