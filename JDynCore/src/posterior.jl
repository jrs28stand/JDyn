# Posterior analysis over the draws of a Metropolis-Hastings run: Dynare's sub-sample of draws (`get_posterior_subsample.m`,
# `set_number_of_subdraws.m`), posterior impulse responses (`bayesian_irf`, `PosteriorIRF.m`) and the shared summary of a set of
# series over draws (`posterior_moments.m`, `pm3.m`).
#
#     mc = sample_posterior(est; mode=mode)               # or the chains of a Dynare run
#     ir = posterior_irf(est, mc)                         # sub-draws from the model's stream, as Dynare
#     ir = posterior_irf(est; params=draws)               # Dynare's own sub-draws, replayed
#     ir["y_ea"].Mean, ir.mean, ir.hpd_inf, ...           # (periods x series), series ordered shock by shock
#
# Derived from Dynare 7.2's matlab/estimation/{PosteriorIRF, PosteriorIRF_core1, get_posterior_subsample,
# set_number_of_subdraws, posterior_moments}.m and matlab/stochastic_solver/{irf, getIrfShocksIndx}.m (GPL-3.0-or-later,
# Dynare Team), through pydyn's port (pydyn/posterior.py). Conventions kept on purpose: the impulse of shock i is column i of
# the lower Cholesky factor of Sigma_e (one standard deviation; the contemporaneous effect on later correlated shocks is
# included); with `relative_irf` the responses are multiplied by 100 and divided by that standard deviation; shocks with a
# standard deviation of at most 5e-7 and responses that move by less than 1e-12 over the horizon are left at zero; a draw at
# which the model cannot be solved is an error. Dynare 7.2 stores no kernel density for IRFs (only Mean, Median, Var, deciles,
# HPDinf, HPDsup). Impulse responses are first order only: `order > 1` (generalised IRFs over draws) raises.

"Number of draws kept per chain after the burn-in (`set_number_of_subdraws.m`'s NumberOfDrawsPerChain)."
kept_per_chain(mc::MCMCResult; drop=mc.drop) = size(mc.draws, 2) - floor(Int, drop * size(mc.draws, 2))

"""
    number_of_subdraws(mc, est=nothing; sub_draws=nothing, drop) -> Int

`set_number_of_subdraws.m`: `sub_draws` if given (Dynare compares it with draws x chains x chains and raises when it is larger),
else `min(posterior_max_subsample_draws, kept draws of all chains)`.
"""
function number_of_subdraws(mc::MCMCResult, est=nothing; sub_draws=nothing, drop=mc.drop)
    per_chain = kept_per_chain(mc; drop=drop)
    nb = size(mc.draws, 1)
    total = per_chain * nb
    o = est === nothing ? Dict{String,Any}() : est.options
    sd = sub_draws === nothing ? get(o, "sub_draws", nothing) : sub_draws
    if sd === nothing || (sd isa AbstractVector && isempty(sd))
        return Int(min(get(o, "posterior_max_subsample_draws", 1200), total))
    end
    sd = Int(sd)
    sd > total * nb && throw(EstimationError("The value of option sub_draws ($sd) is greater than the number of available draws in the MCMC ($(total * nb))!"))
    sd
end

"""
    posterior_subsample(mc, size; drop, rng) -> (draws (size x n), log_posterior (size))

`get_posterior_subsample.m`: `size` pairs (chain, draw) picked uniformly with replacement among the kept draws, then ordered by
MH file (`file_draws` draws of a chain per file) and chain (stable; `sortrows(SampleAddress,[3 2])`). The picks are `ceil(rand * nblck)` and `ceil(rand * kept)`, two uniforms per sample, as Dynare; `rng` is the
generator (Julia's, so the draws are not those of MATLAB or Octave).
"""
function posterior_subsample(mc::MCMCResult, size::Integer; drop=mc.drop, rng=Random.default_rng(), file_draws=nothing)
    haskey(mc.info, :issmc) && return _particle_subsample(mc, size, rng)
    _posterior_subsample(mc.draws, mc.log_posterior, size, max(0, floor(Int, drop * Base.size(mc.draws, 2))); rng=rng, file_draws=file_draws)
end
function _posterior_subsample(draws::Array{Float64,3}, logpost::Matrix{Float64}, size::Integer, first::Int; rng=Random.default_rng(), file_draws=nothing)
    nb, T, n = Base.size(draws)
    kept = T - first
    chain = zeros(Int, size)
    draw = zeros(Int, size)
    for i in 1:size
        chain[i] = clamp(ceil(Int, rand(rng) * nb), 1, nb)
        draw[i] = clamp(ceil(Int, rand(rng) * kept), 1, kept)
    end
    file = file_draws === nothing ? ones(Int, size) : (first .+ draw .- 1) .÷ Int(file_draws) .+ 1
    ord = sortperm(collect(zip(file, chain)); alg=MergeSort)
    out = zeros(size, n)
    lp = zeros(size)
    for (k, i) in enumerate(ord)
        out[k, :] = draws[chain[i], first+draw[i], :]
        lp[k] = logpost[chain[i], first+draw[i]]
    end
    out, lp
end

"""
`get_posterior_subsample.m` for the samplers without Metropolis-Hastings files: `ceil(rand(size,1)*draws)`, with replacement and in the order drawn. It has no
branch for `dsmh` (DYNARE_STOPS, `dsmh-no-subsample`: the same draws as for `hssmc`) and `online` (refused): Dynare 7.2 stops there ('pdraws' undefined).
"""
function _particle_subsample(mc::MCMCResult, size::Integer, rng)
    method = mc.info[:method]
    method in (HSSMC, DSMH, DIME) || throw(EstimationError("Dynare 7.2 stops here: get_posterior_subsample.m has no branch for posterior_sampling_method=$method ('pdraws' undefined). " *
        "bayesian_irf and moments_varendo do not work with it, and smoother / filtered variables / forecast only with sub_draws equal to the number of particles ($(Base.size(mc.draws, 2)))"))
    n = Base.size(mc.draws, 2)
    at = [clamp(ceil(Int, u * n), 1, n) for u in _urand(rng, Int(size))]
    lp = mc.log_posterior[1, at]
    if method == DIME                       # get_posterior_subsample.m reads lprobs(DrawNumbers): the array of all the iterations at a number that counts the kept ones
        theirs = mc.info[:result].lprobs[at]
        theirs != lp && dynare_bug("dime-logpost-index", mc.info[:result].replicate) && (lp = theirs)
    end
    mc.draws[1, at, :], lp
end

"Pooled kept draws and their log posterior, chain after chain (`GetAllPosteriorDraws.m`): (nblck * kept, n), (nblck * kept)."
function pooled_draws(mc::MCMCResult; drop=mc.drop)
    first = max(0, floor(Int, drop * size(mc.draws, 2)))
    d = mc.draws[:, first+1:end, :]
    lp = mc.log_posterior[:, first+1:end]
    reshape(permutedims(d, (2, 1, 3)), :, size(d, 3)), vec(lp)
end

"""
    posterior_draws(est, mc; sub_draws=nothing, drop, rng) -> (draws, log_posterior)

The parameter vectors the posterior statistics run over (`prior_posterior_statistics.m`): with `B` equal to the kept draws of one
chain Dynare reads all pooled draws and uses the first B rows of them (the first chain); otherwise the random sub-sample.
"""
function posterior_draws(est::Estimation, mc::MCMCResult; sub_draws=nothing, drop=mc.drop, rng=dynare_rng(est.model))
    B = number_of_subdraws(mc, est; sub_draws=sub_draws, drop=drop)
    if B == kept_per_chain(mc; drop=drop)
        x, lp = pooled_draws(mc; drop=drop)
        return x[1:B, :], lp[1:B]
    end
    posterior_subsample(mc, B; drop=drop, rng=rng, file_draws=_max_nruns(est.options, est.n))
end

# ====================================================================== summary of series over draws
"""
    SeriesStats

`posterior_moments.m` of every column of a (draws x series) array: mean, median, variance, the HPD limits (NaN when
`round((1 - mh_conf_sig) * draws) <= 2`), the nine deciles (NaN with fewer than 10 draws) and optionally the kernel density
(512 x 2 per series; NaN for a variance below 1e-12).
"""
struct SeriesStats
    mean::Vector{Float64}
    median::Vector{Float64}
    var::Vector{Float64}
    hpd_inf::Vector{Float64}
    hpd_sup::Vector{Float64}
    deciles::Matrix{Float64}               # (9, series)
    density::Union{Nothing,Array{Float64,3}}   # (grid, 2, series)
end

"""
    series_stats(x::AbstractMatrix, mh_conf_sig; density=false, gridpoints=512) -> SeriesStats

`x` is (draws x series). `repeats` are the identical parameter draws behind the rows (bug `kernel-density-repeated-draws-tolerance`);
`skip[j]` leaves column `j` NaN.
"""
function series_stats(x::AbstractMatrix, mh_conf_sig::Real; density::Bool=false, gridpoints::Union{Int,DensityOptions}=512,
                      repeats::Union{Nothing,RepeatedDraws}=nothing, skip=nothing)
    ns = size(x, 2)
    mu, med, v, hi, hs = (fill(NaN, ns) for _ in 1:5)
    dec = fill(NaN, 9, ns)
    dens = density ? fill(NaN, _ngrid(gridpoints), 2, ns) : nothing
    for j in 1:ns
        skip !== nothing && skip[j] && continue          # a column nobody asks for (the lower triangle of a symmetric family)
        col = sort!(Float64.(view(x, :, j)))                # both functions sort, which takes no time here
        a, b, c, hpd, d = posterior_moments(col, mh_conf_sig)
        mu[j], med[j], v[j], hi[j], hs[j] = a, b, c, hpd[1], hpd[2]
        dec[:, j] = d
        density && (dens[:, :, j] = _posterior_density(col; ngrid=gridpoints, repeats=repeats))
    end
    SeriesStats(mu, med, v, hi, hs, dec, dens)
end

"""
Dynare's `options_.estimation.moments_posterior_density`: (indicator, grid points / kernel / bandwidth). The smoother and forecast statistics (pm3.m)
use all of them; the theoretical moments read the indicator only (their densities have Dynare's defaults).
"""
function _density_options(est::Estimation)
    opt(k, d) = (v = get(est.options, "estimation.moments_posterior_density." * k, d); v = v isa AbstractArray && length(v) == 1 ? v[1] : v; v === nothing ? d : v)
    ind = _est_flag(opt("indicator", true))
    d = DensityOptions(Int(opt("gridpoints", 512)), lowercase(String(opt("kernel_function", "gaussian"))), Int(opt("bandwidth", 0)))
    ind && _check_density_options(d)
    ind, d
end

# ====================================================================== posterior IRFs
"Shocks for which IRFs are computed (`getIrfShocksIndx.m`): all, or the unique indices of `irf_shocks` in declaration order."
function irf_shock_indices(m::Model, names)
    (names === nothing || isempty(names)) && return collect(1:length(m.exo_names))
    names = names isa AbstractString ? [names] : names
    idx = Int[]
    for s in names
        k = findfirst(==(String(s)), m.exo_names)
        k === nothing && throw(EstimationError("irf_shocks: $s is not an exogenous variable"))
        push!(idx, k)
    end
    sort!(unique!(idx))
end

_irf_shock_names(v) = v isa AbstractDict ? String.(get(v, "symbol_list", String[])) : v === nothing ? nothing : v isa AbstractString ? [String(v)] : String.(collect(v))

"""
    irf_at(est, theta; periods=40, relative_irf=false, shocks=nothing, variables=nothing) -> Array (periods, variables, shocks)

First-order impulse responses at `theta` as `PosteriorIRF_core1.m` computes them (shocks in declaration order; `shocks` are the
indices to compute, the others stay zero; `variables` names, default all). Throws `SteadyStateError` / `BlanchardKahnError`
when the model cannot be solved.
"""
function irf_at(est::Estimation, theta::AbstractVector; periods::Integer=40, relative_irf::Bool=false, shocks=nothing, variables=nothing)
    m = est.model
    Q, _ = local_covariances(est, theta)
    _, G, H, _ = solve(est, theta)
    SS = get_lower_cholesky_covariance(Q)
    idx = variables === nothing ? collect(1:length(m.endo_names)) : Int[m.ie[v] for v in variables]
    shocks = shocks === nothing ? collect(1:length(m.exo_names)) : shocks
    out = zeros(periods, length(idx), length(m.exo_names))
    y = zeros(periods, size(G, 1))
    for i in shocks
        SS[i, i] > 5e-7 || continue
        cur = H * SS[:, i]
        for t in 1:periods
            y[t, :] = cur
            cur = G * cur
        end
        relative_irf && (y .= 100 .* y ./ SS[i, i])
        for (jj, j) in enumerate(idx)
            c = view(y, :, j)
            maximum(c) - minimum(c) > 1e-12 && (out[:, jj, i] = c)
        end
    end
    out
end

"""
    posterior_decision_rule(est, theta) -> (dr, Sigma_e)

The order-2 decision rule (Dynare's `compute_decision_rules` after `set_parameters_locally`) and the shock covariance matrix at the
parameter vector `theta` of an `Estimation` with a nonlinear filter (order 2). Throws `SteadyStateError`, `BlanchardKahnError` or `KOrderError`
when the model cannot be solved.
"""
function posterior_decision_rule(est::Estimation, theta::AbstractVector)
    o = est.options
    m = est.model
    nl = o["nl"]
    Q, _ = local_covariances(est, theta)
    Q = Matrix{Float64}(Q)
    ys, params = steady_state(m; params=model_params(est, theta))
    dr = solve_decision_rule(m, nl.order; kos=(nl.order >= 3 || get(o, "k_order_solver", false) == true), ys=Vector{Float64}(ys),
                             params=Vector{Float64}(params), pruning=false, loglinear=false, qz_criterium=o["qz_criterium"], Sigma_e=Q)
    dr, Q
end

"""
    irf_at_order2(est, theta, rng; periods, relative_irf, shocks, variables, replic, drop) -> Array(periods, variables, exogenous)

`PosteriorIRF_core1.m` for one draw at order 2: generalised IRFs (`irf.m`, `replic` simulations of `periods + drop` periods drawn from `rng`
for every shock with `SS(i,i) > 5e-7`, in declaration order), the pruned simulation when the model has `pruning`. With `relative_irf` the shock
is normalised to `SS(:,i)./SS(i,i)/100` and, as in Dynare's code, not multiplied by 100 afterwards (that is done for order 1 only).
"""
function irf_at_order2(est::Estimation, theta::AbstractVector, rng; periods::Integer=40, relative_irf::Bool=false, shocks=nothing, variables=nothing,
                       replic::Integer=50, drop::Integer=100)
    m = est.model
    dr, Q = posterior_decision_rule(est, theta)
    SS = get_lower_cholesky_covariance(Q)
    idx = variables === nothing ? collect(1:length(m.endo_names)) : Int[m.ie[v] for v in variables]
    shocks = shocks === nothing ? collect(1:length(m.exo_names)) : shocks
    pruning = est.options["nl"].model_pruning
    out = zeros(periods, length(idx), length(m.exo_names))
    for i in shocks
        SS[i, i] > 5e-7 || continue
        impulse = relative_irf ? SS[:, i] ./ SS[i, i] ./ 100 : SS[:, i]
        y = irf(dr, impulse; Sigma_e=Q, periods=periods, order=est.options["nl"].order, pruning=pruning, drop=drop, replic=replic, rng=rng)
        for (jj, j) in enumerate(idx)
            c = view(y, :, j)
            maximum(c) - minimum(c) > 1e-12 && (out[:, jj, i] = c)
        end
    end
    out
end

"""
    PosteriorIRF

Posterior distribution of impulse responses (`oo_.PosteriorIRF.dsge`). `names` are `variable_shock`, shock by shock then variable;
the arrays have one column per name: `mean`, `median`, `var`, `hpd_inf`, `hpd_sup` (periods x series), `deciles` (periods x 9 x series).
`ir[name]` gives a NamedTuple with Dynare's field names.
"""
struct PosteriorIRF
    names::Vector{String}
    variables::Vector{String}
    shocks::Vector{String}
    mean::Matrix{Float64}
    median::Matrix{Float64}
    var::Matrix{Float64}
    hpd_inf::Matrix{Float64}
    hpd_sup::Matrix{Float64}
    deciles::Array{Float64,3}
    mh_conf_sig::Float64
    params::Matrix{Float64}
    draws::Union{Nothing,Array{Float64,4}}        # (draws, periods, variables, shocks in declaration order)
end

function Base.getindex(r::PosteriorIRF, name::AbstractString)
    k = findfirst(==(name), r.names)
    k === nothing && throw(KeyError(name))
    (Mean=r.mean[:, k], Median=r.median[:, k], Var=r.var[:, k], HPDinf=r.hpd_inf[:, k], HPDsup=r.hpd_sup[:, k], deciles=r.deciles[:, :, k])
end

"""
    posterior_irf(est, mc=nothing; params=nothing, periods, relative_irf, irf_shocks, variables, sub_draws, mh_conf_sig, drop, rng, keep_draws=false)

Posterior mean, median, variance, deciles and HPD bands of first-order impulse responses (`bayesian_irf`, `PosteriorIRF.m`). The model is
solved at `sub_draws` parameter vectors drawn from `mc` (`posterior_subsample`; the model's stream by default) or at the rows of
`params` (Dynare's own draws replayed), and `irf_at` evaluated at each. Defaults come from the estimation command: `irf` (40),
`relative_irf`, `irf_shocks`, `mh_conf_sig`, `sub_draws`; `variables` default to the list after the command, else the observed variables.
"""
function posterior_irf(est::Estimation, mc::Union{Nothing,MCMCResult}=nothing; params=nothing, periods=nothing, relative_irf=nothing,
                       irf_shocks=nothing, variables=nothing, sub_draws=nothing, mh_conf_sig=nothing, drop=nothing, rng=nothing,
                       keep_draws::Bool=false, var_list=nothing, replic::Integer=50, girf_drop::Integer=100)
    o = est.options
    m = est.model
    # order 2 (a nonlinear-filter Estimation): PosteriorIRF_core1.m solves the model at order 2 at each draw and calls irf.m, i.e. the
    # simulation-based generalised IRF with options_.replic draws of the global stream per shock and draw
    nl = get(o, "nl", nothing)
    if nl === nothing && Int(get(o, "order", 1)) != 1                # (with a nonlinear filter: orders 2 and 3)
        throw(EstimationError("bayesian_irf with order > 1 is not implemented"))
    end
    p = periods === nothing ? get(o, "irf", 0) : periods
    periods = (p === nothing || p == 0 || (p isa AbstractVector && isempty(p))) ? 40 : Int(p)
    relative_irf = relative_irf === nothing ? _est_flag(get(o, "relative_irf", false)) : relative_irf
    mh_conf_sig = mh_conf_sig === nothing ? Float64(o["mh_conf_sig"]) : Float64(mh_conf_sig)
    vl = variables !== nothing ? String.(variables) : var_list !== nothing ? String.(var_list) : String[]
    isempty(vl) && (vl = String.(_estimation_var_list_est(est)))
    isempty(vl) && (vl = copy(est.varobs))
    for v in vl
        haskey(m.ie, v) || throw(EstimationError("PosteriorIRF: $v is not a declared endogenous variable"))
    end
    shocks = irf_shock_indices(m, irf_shocks === nothing ? _irf_shock_names(get(o, "irf_shocks", nothing)) : irf_shocks)
    if params === nothing
        mc === nothing && throw(ArgumentError("posterior_irf needs the chains (mc) or parameter draws (params=...)"))
        drop = drop === nothing ? mc.drop : drop
        B = number_of_subdraws(mc, est; sub_draws=sub_draws, drop=drop)
        params, _ = posterior_subsample(mc, B; drop=drop, rng=rng === nothing ? dynare_rng(m) : rng)
    end
    params = Matrix{Float64}(params isa AbstractVector ? reshape(params, 1, :) : params)
    B = size(params, 1)
    _iround((1 - mh_conf_sig) * B) < 2 &&
        @info "PosteriorIRF:: options_.mh_conf_sig times options_.sub_draws is too small to generate HPDIs. I am omitting them."
    nexo = length(m.exo_names)
    stock = zeros(B, periods, length(vl), nexo)
    grng = nl === nothing ? nothing : (rng === nothing ? dynare_rng(m) : rng)      # the global stream, in Dynare's order: draw by draw, shock by shock
    _each_draw(est, B) do est, k                                  # nonlinear models: in one thread (`parallel_objections`), so the stream keeps its order
        stock[k, :, :, :] = try
            nl === nothing ? irf_at(est, view(params, k, :); periods=periods, relative_irf=relative_irf, shocks=shocks, variables=vl) :
                irf_at_order2(est, view(params, k, :), grng; periods=periods, relative_irf=relative_irf, shocks=shocks, variables=vl,
                              replic=replic, drop=girf_drop)
        catch e
            e isa Union{SteadyStateError,BlanchardKahnError,LoglinearError,KOrderError} || rethrow()
            throw(EstimationError("PosteriorIRF :: Dynare is unable to solve the model ($(sprint(showerror, e))) with sample posterior"))
        end
    end
    names = String[]
    cols = Tuple{Int,Int}[]
    for i in shocks, (j, v) in enumerate(vl)
        push!(names, "$(v)_$(m.exo_names[i])")
        push!(cols, (j, i))
    end
    ns = length(cols)
    M, Md, V, HI, HS = (zeros(periods, ns) for _ in 1:5)
    D = zeros(periods, 9, ns)
    for (s, (j, i)) in enumerate(cols), t in 1:periods
        a, b, c, hpd, d = posterior_moments(view(stock, :, t, j, i), mh_conf_sig)
        M[t, s], Md[t, s], V[t, s], HI[t, s], HS[t, s] = a, b, c, hpd[1], hpd[2]
        D[t, :, s] = d
    end
    PosteriorIRF(names, vl, [m.exo_names[i] for i in shocks], M, Md, V, HI, HS, D, mh_conf_sig, params, keep_draws ? stock : nothing)
end

"The variable list after the estimation command of the statement `est` was built from (empty if none)."
function _estimation_var_list_est(est::Estimation)
    try
        _estimation_var_list(est.model, (;))
    catch
        String[]
    end
end

"`oo_.PosteriorIRF.dsge.{Mean, Median, Var, deciles, HPDinf, HPDsup}.<variable>_<shock>` (columns; deciles periods x 9)."
function store_posterior_irf!(oo::MStruct, r::PosteriorIRF; field::AbstractString="dsge")
    P = get(oo, "PosteriorIRF", nothing)
    P isa MStruct || (P = MStruct(); oo.PosteriorIRF = P)
    D = get(P, field, nothing)                    # the fields of an earlier estimation for other variables stay, as in Dynare
    D isa MStruct || (D = MStruct())
    fields = (("Mean", r.mean), ("Median", r.median), ("Var", r.var), ("deciles", nothing), ("HPDinf", r.hpd_inf), ("HPDsup", r.hpd_sup))
    for (f, a) in fields
        S = get(D, f, nothing)
        S isa MStruct || (S = MStruct())
        for (k, nm) in enumerate(r.names)
            S[nm] = a === nothing ? Matrix{Float64}(r.deciles[:, :, k]) : _col(a[:, k])
        end
        D[f] = S
    end
    P[field] = D                                  # "dsge", or "bvardsge" for the DSGE-VAR responses
    oo
end
