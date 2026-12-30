# Posterior distributions of theoretical moments (Dynare's moments_varendo: compute_moments_varendo.m, prior_posterior_statistics,
# dsge_simulated_theoretical_*, covariance_mc_analysis, correlation_mc_analysis, variance_decomposition_mc_analysis,
# conditional_variance_decomposition_mc_analysis, check_list_of_variables.m of Dynare 7.2) and of smoothed / filtered series
# (prior_posterior_statistics_core.m, pm3.m). Adapted from Dynare (GPL-3.0-or-later, (C) the Dynare Team); see NOTICE.
# Validated against Dynare by replaying its sub-draws (test/test_posterior_moments.jl).

# ====================================================================== statistics of arrays of draws
"""
Distribution of one kind of moment over draws: arrays shaped like the moment (`S...`), `deciles` (`S..., 9`) and `density`
(`S..., gridpoints, 2`) or `nothing`.
"""
struct MomentFamily
    mean::Array{Float64}
    median::Array{Float64}
    variance::Array{Float64}
    hpd_inf::Array{Float64}
    hpd_sup::Array{Float64}
    deciles::Array{Float64}
    density::Union{Nothing,Array{Float64}}
end

"`posterior_moments.m` of every series of `x` (draws first, any trailing shape `S`)."
function moment_family(x::AbstractArray, mh_conf_sig::Real; density::Bool=true, gridpoints::Union{Int,DensityOptions}=512,
                       repeats::Union{Nothing,RepeatedDraws}=nothing, pair_only::Bool=false)
    nd = size(x, 1)
    S = size(x)[2:end]
    # pair_only: a symmetric family (covariances): only the pairs i <= j are computed (covariance_mc_analysis.m), _symmetrise copies them
    skip = nothing
    if pair_only
        ci = CartesianIndices(S)
        skip = [ci[c][1] > ci[c][2] for c in 1:length(ci)]
    end
    st = series_stats(reshape(x isa Array{Float64} ? x : Float64.(x), nd, :), mh_conf_sig; density=density, gridpoints=gridpoints, repeats=repeats, skip=skip)
    rs(v) = reshape(v, S...)
    dec = reshape(permutedims(st.deciles), S..., 9)
    dens = st.density === nothing ? nothing : reshape(permutedims(st.density, (3, 1, 2)), S..., _ngrid(gridpoints), 2)
    MomentFamily(rs(st.mean), rs(st.median), rs(st.var), rs(st.hpd_inf), rs(st.hpd_sup), dec, dens)
end

"Fill the lower triangle (first two dimensions) from the upper one: Dynare stores covariances for the variable listed first."
function _symmetrise(fam::MomentFamily)
    function sym(a)
        a === nothing && return nothing
        a = copy(a)
        n = size(a, 1)
        rest = ntuple(_ -> Colon(), ndims(a) - 2)
        for i in 1:n, j in i+1:n
            a[j, i, rest...] = a[i, j, rest...]
        end
        a
    end
    MomentFamily(sym(fam.mean), sym(fam.median), sym(fam.variance), sym(fam.hpd_inf), sym(fam.hpd_sup), sym(fam.deciles), sym(fam.density))
end

# ====================================================================== variable list and options
"""
    moment_variable_list(est; var_list=nothing, consider=nothing) -> Vector{String}

Variables whose moments are computed (`check_list_of_variables.m`): `var_list` (default: the list after the `estimation` command),
made unique; without a list the `consider_all_endogenous` / `consider_all_endogenous_and_auxiliary` / `consider_only_observed`
option; with neither Dynare asks, and `nointeractive` (as here) selects all original endogenous variables. A list together with
a `consider_*` option is an error, as in Dynare.
"""
function moment_variable_list(est::Estimation; var_list=nothing, consider=nothing)
    m = est.model
    # check_list_of_variables.m: an empty list (dynare()'s statement without variables) is no list: the consider_* option decides
    var_list !== nothing && isempty(var_list) && (var_list = nothing)
    stmt = _estimation_var_list_est(est)       # the list after the estimation command in the .mod file
    given = var_list === nothing ? stmt : String.(collect(var_list))
    flag = consider
    if flag === nothing
        for (k, v) in (("consider_all_endogenous", :all), ("consider_all_endogenous_and_auxiliary", :aux), ("consider_only_observed", :obs))
            _est_flag(get(est.options, k, false)) && (flag = v)
        end
    end
    # Dynare's rule concerns the .mod file's list; a list passed here explicitly takes precedence over the consider_* options
    var_list === nothing && !isempty(stmt) && flag !== nothing &&
        throw(EstimationError("You cannot use the consider_all_endogenous, consider_all_endogenous_and_auxiliary or consider_only_observed options when listing variables after the estimation command"))
    var_list === nothing || (flag = nothing)
    if isempty(given)
        given = flag === nothing || flag == :all ? orig_endo_names(m) :
                flag == :aux ? copy(m.endo_names) :
                flag == :obs ? copy(est.varobs) : throw(EstimationError("unknown endogenous variable selection $flag"))
    end
    unknown = [v for v in given if !haskey(m.ie, v)]
    isempty(unknown) || throw(EstimationError("The following symbols are not endogenous variables: " * join(unknown, " ")))
    out = String[]
    for v in given
        v in out && (@warn "$v is specified twice in the variable list and is considered only once"; continue)
        push!(out, v)
    end
    out
end

_eopt(est::Estimation, name, value, default) = value !== nothing ? value : (v = get(est.options, name, nothing); v === nothing ? default : v)

function _moment_options(est::Estimation, ar::Int)
    m = est.model
    o = _mom_options(m, Dict{String,Any}("ar" => ar, "qz_criterium" => est.options["qz_criterium"],
                                         "lyapunov_complex_threshold" => est.options["lyapunov_complex_threshold"]))
    (o["hp_filter"] != 0 || o["one_sided_hp_filter"] != 0 || o["bandpass"]) &&
        throw(EstimationError("a stoch_simul statement of the .mod file sets a filter (hp_filter, one_sided_hp_filter or bandpass_filter): Dynare would carry it into the posterior moments depending on the order of the statements; remove it from the file"))
    o["order"] = 1
    o
end

# ====================================================================== moments at one parameter vector
"""
    theoretical_moments_at(est, theta; var_list, ar, steps, nodecomposition) -> NamedTuple

Moments entering the posterior distributions at one parameter vector: `variance` (n x n), `autocorr` (n x n x ar), `decomposition`
(n x nexo, fractions, or `nothing`), `decomposition_me` (observed variables of the list x (nexo + 1)), `conditional` (n x nexo x steps)
and `conditional_me`. Unit-root variables give NaN.
"""
function theoretical_moments_at(est::Estimation, theta::AbstractVector; var_list=nothing, ar=nothing, steps=nothing, nodecomposition::Bool=false)
    vl = moment_variable_list(est; var_list=var_list)
    ar = Int(_eopt(est, "ar", ar, 5))
    st = _eopt(est, "conditional_variance_decomposition", steps, Int[])
    st = st isa Real ? [Int(st)] : Int.(vec(collect(st)))
    ivar = Int[est.model.ie[v] for v in vl]
    _moments_one(est, Float64.(theta), ivar, _moment_options(est, ar), ar, st, nodecomposition)
end

function _moments_one(est::Estimation, theta::Vector{Float64}, ivar::Vector{Int}, o, ar::Int, steps::Vector{Int}, nodecomposition::Bool; stored=nothing,
                      replicate::Bool=_model_replicate_bugs(est.model))
    m = est.model
    n, nexo = length(ivar), length(m.exo_names)
    if haskey(est.options, "nl")
        # pruned_SS.pruned_state_space_system(M_, options_, dr, obs_var, options_.ar, 1, 0) at the draw's rules of order 2 or 3
        dr, Q = posterior_decision_rule(est, theta)
        R = Rules(m, dr)
        _, Var_y, _, Corr_yi = est.options["nl"].order == 3 ? Base.invokelatest(_pruned_order3, R, dr, Q, ivar, o; replicate=replicate) : _pruned_order2(R, Q, ivar, o)
        ac = fill(NaN, n, n, ar)
        for i in 1:ar
            ac[:, :, i] = Corr_yi[i]
        end
        return (variance=Var_y, autocorr=ac, decomposition=nothing, decomposition_me=nothing, conditional=nothing, conditional_me=nothing)
    end
    sol = stored !== nothing ? stored : first_order(m; params=model_params(est, theta), qz_criterium=est.options["qz_criterium"], loglinear=est.options["loglinear"])
    Sigma, Hm = local_covariances(est, theta)
    Hd = Float64.(diag(Hm))
    R = Rules(m, as_dr(sol))
    vid = est.obs_decl
    oo = copy(o)
    oo["nodecomposition"] = nodecomposition || nexo < 2
    gamma, stat = _th_autocovariances(R, Sigma, ivar, oo)
    ac = fill(NaN, n, n, ar)
    for i in 1:ar
        ac[:, :, i] = gamma[i+1]
    end
    dec = dec_me = cvd = cvd_me = nothing
    if nexo > 1
        if !nodecomposition
            dec = gamma[ar+2] === nothing ? fill(NaN, n, nexo) : gamma[ar+2]
            obs_pos, isub, iobs = _intersect_stable(ivar, vid)
            if any(!=(0), Hd) && !isempty(obs_pos)
                v = diag(gamma[1])[isub]
                me = dec[isub, :] .* (v ./ (v .+ Hd[iobs]))
                dec_me = hcat(me, 1.0 .- sum(me; dims=2))
            end
        end
        if !isempty(steps)
            cvd, cvd_me = conditional_variance_decomposition(m, R, steps; var_list=ivar, Sigma_e=Sigma, H=Hd, varobs_id=vid, replicate=replicate)
        end
    end
    (variance=gamma[1], autocorr=ac, decomposition=dec, decomposition_me=dec_me, conditional=cvd, conditional_me=cvd_me)
end

# ====================================================================== posterior distribution of the moments
"""
Dynare's `oo_.PosteriorTheoreticalMoments.dsge` as arrays. Variables in `var_names` order, shocks in declaration order.
`covariance` and `contemporaneous_correlation` are (n, n) with the upper triangle as Dynare stores it, mirrored; `correlation` is
(n, n, ar) with entry (a, b, k) the distribution of corr(y_a,t, y_b,t-k); `variance_decomposition` (n, nexo) in fractions and
`variance_decomposition_me` (observed variables of the list, nexo + 1; the last column is the measurement error);
`conditional_variance_decomposition` (n, nexo, steps) and `..._me` (observed, nexo + 1, steps). A family is `nothing` when Dynare
does not compute it. `draws` (with `keep_draws`) has the per-draw moments.
"""
Base.@kwdef struct PosteriorTheoreticalMoments
    var_names::Vector{String}
    exo_names::Vector{String}
    me_var_names::Vector{String}
    steps::Vector{Int}
    ar::Int
    mh_conf_sig::Float64
    n_draws::Int
    covariance::Union{Nothing,MomentFamily} = nothing
    contemporaneous_correlation::Union{Nothing,MomentFamily} = nothing
    correlation::Union{Nothing,MomentFamily} = nothing
    variance_decomposition::Union{Nothing,MomentFamily} = nothing
    variance_decomposition_me::Union{Nothing,MomentFamily} = nothing
    conditional_variance_decomposition::Union{Nothing,MomentFamily} = nothing
    conditional_variance_decomposition_me::Union{Nothing,MomentFamily} = nothing
    kind::String = "Posterior"
    params::Matrix{Float64} = zeros(0, 0)
    draws::Union{Nothing,NamedTuple} = nothing
end
Base.show(io::IO, r::PosteriorTheoreticalMoments) = print(io, "PosteriorTheoreticalMoments(", r.n_draws, " draws, ", length(r.var_names), " variables, ar ", r.ar, ")")

function _theta_draws(est::Estimation, mc, params, sub_draws, drop, rng, what)
    sub_draws !== nothing && Int(sub_draws) < 1 && throw(EstimationError("$what: sub_draws must be a positive integer, got $sub_draws"))
    if params === nothing
        mc === nothing && throw(ArgumentError("$what needs the chains (mc) or parameter draws (params)"))
        P, _ = posterior_draws(est, mc; sub_draws=sub_draws, drop=drop === nothing ? mc.drop : drop, rng=rng === nothing ? dynare_rng(est.model) : rng)
        return Matrix{Float64}(P)
    end
    Matrix{Float64}(params isa AbstractVector ? reshape(params, 1, :) : params)
end

"""
    posterior_theoretical_moments(est, mc=nothing; params=nothing, var_list, sub_draws, ar, steps, nodecomposition,
        contemporaneous_correlation, mh_conf_sig, density=true, drop, rng, keep_draws=false, consider) -> PosteriorTheoreticalMoments

`moments_varendo`: the model is solved at `sub_draws` parameter vectors drawn from the kept draws of `mc` (or at the rows of
`params`), the first-order theoretical moments of the variables of the list computed at each, and the distribution of every moment
over the draws summarised as `posterior_moments.m` does. `stored_rules` (one `FirstOrderSolution` per draw, in order): the rules `select_posterior_draws` stored with the draws, read instead of solving again. Defaults come from the `estimation` statement (`ar` 5,
`conditional_variance_decomposition`, `nodecomposition`, `contemporaneous_correlation`, `mh_conf_sig`, `sub_draws`, the variable list
or `consider_*`). Decompositions need more than one shock (Dynare skips them otherwise) and are given for stationary variables.
"""
function posterior_theoretical_moments(est::Estimation, mc::Union{Nothing,MCMCResult}=nothing; params=nothing, var_list=nothing,
                                       sub_draws=nothing, ar=nothing, steps=nothing, nodecomposition=nothing,
                                       contemporaneous_correlation=nothing, mh_conf_sig=nothing, density=nothing, drop=nothing,
                                       rng=nothing, keep_draws::Bool=false, consider=nothing, kind::String="Posterior",
                                       replicate_dynare_bugs::Bool=_model_replicate_bugs(est.model), stored_rules=nothing)
    m = est.model
    # orders 2 and 3 (nonlinear filter): dsge_simulated_theoretical_covariance.m's pruned_state_space_system branch: variances and correlations of the
    # pruned second-order system at each draw; compute_moments_varendo.m skips the decompositions above order 1
    nl = get(est.options, "nl", nothing)
    if nl !== nothing
        nl.model_pruning || throw(EstimationError("posterior theoretical moments at order > 1 need pruning; the posterior stage skips the computation as Dynare does"))
    elseif est.options["order"] != 1
        throw(EstimationError("posterior theoretical moments: only first-order models are supported"))
    end
    order2 = nl !== nothing
    vl = moment_variable_list(est; var_list=var_list, consider=consider)
    ar = Int(_eopt(est, "ar", ar, 5))
    st = _eopt(est, "conditional_variance_decomposition", steps, Int[])
    st = st isa Real ? [Int(st)] : Int.(vec(collect(st)))
    order2 || any(<=(0), st) && throw(EstimationError("Conditional variance decomposition: All periods must be strictly positive"))
    order2 && (st = Int[])
    nodec = _est_flag(_eopt(est, "nodecomposition", nodecomposition, false)) || order2
    ccorr = _est_flag(_eopt(est, "contemporaneous_correlation", contemporaneous_correlation, false))
    conf = Float64(_eopt(est, "mh_conf_sig", mh_conf_sig, 0.9))
    dens_on, _ = _density_options(est)
    density === nothing || (dens_on = density)
    theta = _theta_draws(est, mc, params, sub_draws, drop, rng, "posterior_theoretical_moments")
    nd = size(theta, 1)
    _iround((1 - conf) * nd) < 2 && @warn "posterior_theoretical_moments: mh_conf_sig times the number of draws is too small to generate HPD intervals"
    o = _moment_options(est, ar)
    ivar = Int[m.ie[v] for v in vl]
    n, nexo = length(ivar), length(m.exo_names)
    obs_pos, isub, iobs = _intersect_stable(ivar, est.obs_decl)
    # measurement errors present: Dynare looks at M_.H before the loop; here the first draw's
    _, H1 = covariances(est, theta[1, :])
    me_present = any(!=(0), diag(H1)) && !isempty(obs_pos)
    me_names = me_present ? String[m.endo_names[i] for i in obs_pos] : String[]
    V = zeros(nd, n, n)
    AC = zeros(nd, n, n, ar)
    VD = (nexo > 1 && !nodec) ? zeros(nd, n, nexo) : nothing
    VDME = (VD !== nothing && me_present) ? zeros(nd, length(obs_pos), nexo + 1) : nothing
    CV = (nexo > 1 && !isempty(st)) ? zeros(nd, n, nexo, length(st)) : nothing
    CVME = (CV !== nothing && me_present) ? zeros(nd, length(obs_pos), nexo + 1, length(st)) : nothing
    _each_draw(est, nd) do est, k
        local r
        r = try
            _moments_one(est, theta[k, :], ivar, o, ar, st, nodec; stored=stored_rules === nothing ? nothing : stored_rules[k], replicate=replicate_dynare_bugs)
        catch e
            e isa InterruptException && rethrow()
            throw(EstimationError("posterior moments: unable to compute the moments at draw $k ($(sprint(showerror, e)))"))
        end
        V[k, :, :] = r.variance
        AC[k, :, :, :] = r.autocorr
        if VD !== nothing
            VD[k, :, :] = r.decomposition
            VDME === nothing || (VDME[k, :, :] = r.decomposition_me)
        end
        if CV !== nothing
            CV[k, :, :, :] = permutedims(r.conditional, (1, 3, 2))
            CVME === nothing || (CVME[k, :, :, :] = permutedims(r.conditional_me, (1, 3, 2)))
        end
    end
    # compute_moments_varendo.m defines observable_name_requested_vars (line 168) only inside `if ~NoDecomposition`; the conditional
    # decomposition with measurement error uses it (line 260): with nodecomposition Dynare stops there (after the draws)
    if CVME !== nothing && nodec && dynare_bug("cvd-me-nodecomposition", replicate_dynare_bugs)
        throw(EstimationError("'observable_name_requested_vars' undefined (compute_moments_varendo with nodecomposition, conditional_variance_decomposition and a measurement error on a listed observed variable)"))
    end
    rd = RepeatedDraws(theta; replicate=replicate_dynare_bugs)       # the draws behind every density
    fam(x; kw...) = moment_family(x, conf; density=dens_on, repeats=rd, kw...)           # covariance_mc_analysis.m, ...: only the indicator
    cov = _symmetrise(fam(V; pair_only=true))
    cc = nothing
    if ccorr
        sd = [sqrt(V[k, i, i]) for k in 1:nd, i in 1:n]
        c = V ./ reshape(sd, nd, n, 1) ./ reshape(sd, nd, 1, n)
        c[V .== 0] .= 0.0                     # covariance_mc_analysis: 0 correlations where the covariance is 0
        cc = _symmetrise(fam(c; pair_only=true))
    end
    PosteriorTheoreticalMoments(var_names=vl, exo_names=copy(m.exo_names), me_var_names=me_names, steps=st, ar=ar, mh_conf_sig=conf,
        n_draws=nd, covariance=cov, contemporaneous_correlation=cc, correlation=ar > 0 ? fam(AC) : nothing,
        variance_decomposition=VD === nothing ? nothing : fam(VD), variance_decomposition_me=VDME === nothing ? nothing : fam(VDME),
        conditional_variance_decomposition=CV === nothing ? nothing : fam(CV),
        conditional_variance_decomposition_me=CVME === nothing ? nothing : fam(CVME), kind=kind, params=theta,
        draws=keep_draws ? (variance=V, autocorr=AC, decomposition=VD, decomposition_me=VDME, conditional=CV, conditional_me=CVME) : nothing)
end

# ---------------------------------------------------------------------- oo_ layout
const _MOMENT_STATS = (("Mean", :mean), ("Median", :median), ("Variance", :variance), ("HPDinf", :hpd_inf), ("HPDsup", :hpd_sup),
                       ("deciles", :deciles), ("density", :density))

function _fill_family!(D::MStruct, fam::MomentFamily, rows, cols; pair_only::Bool=false, vector::Bool=false, steps::Bool=false)
    for (key, f) in _MOMENT_STATS
        a = getfield(fam, f)
        a === nothing && continue
        S = MStruct()
        for (i, r) in enumerate(rows)
            T = get(S, r, nothing)
            T isa MStruct || (T = MStruct(); S[r] = T)
            for (j, c) in enumerate(cols)
                pair_only && j < i && continue
                T[c] = if !(vector || steps)
                    key == "deciles" ? _col(a[i, j, :]) : key == "density" ? Matrix{Float64}(a[i, j, :, :]) : Float64(a[i, j])
                elseif vector       # (n, n, ar): ar x 1 columns, deciles / density in an ar x 1 cell
                    key == "deciles" ? Cell(Any[_col(a[i, j, k, :]) for k in axes(a, 3)], (size(a, 3), 1)) :
                    key == "density" ? Cell(Any[Matrix{Float64}(a[i, j, k, :, :]) for k in axes(a, 3)], (size(a, 3), 1)) :
                    _col(a[i, j, :])
                else                # (n, nexo, steps): row over the steps, deciles 9 x steps, density grid x 2 x steps
                    key == "deciles" ? Matrix{Float64}(permutedims(a[i, j, :, :])) :
                    key == "density" ? Array{Float64,3}(permutedims(a[i, j, :, :, :], (2, 3, 1))) :
                    reshape(Float64.(a[i, j, :]), 1, :)
                end
            end
        end
        D[key] = S
    end
    D
end

"`oo_.PosteriorTheoreticalMoments.dsge` (`PriorTheoreticalMoments` for `kind=\"Prior\"`), field by field as Dynare writes it."
function store_moments!(oo::MStruct, r::PosteriorTheoreticalMoments)
    top = r.kind * "TheoreticalMoments"
    P = get(oo, top, nothing)
    P isa MStruct || (P = MStruct(); oo[top] = P)
    D = MStruct()
    v, x = r.var_names, r.exo_names
    r.covariance === nothing || (D["covariance"] = _fill_family!(MStruct(), r.covariance, v, v; pair_only=true))
    r.contemporaneous_correlation === nothing ||
        (D["contemporeaneous_correlation"] = _fill_family!(MStruct(), r.contemporaneous_correlation, v, v; pair_only=true))
    r.correlation === nothing || (D["correlation"] = _fill_family!(MStruct(), r.correlation, v, v; vector=true))
    r.variance_decomposition === nothing || (D["VarianceDecomposition"] = _fill_family!(MStruct(), r.variance_decomposition, v, x))
    r.variance_decomposition_me === nothing ||
        (D["VarianceDecompositionME"] = _fill_family!(MStruct(), r.variance_decomposition_me, r.me_var_names, vcat(x, "ME")))
    for (name, fam, rows, cols) in (("ConditionalVarianceDecomposition", r.conditional_variance_decomposition, v, x),
                                    ("ConditionalVarianceDecompositionME", r.conditional_variance_decomposition_me, r.me_var_names, vcat(x, "ME")))
        fam === nothing && continue
        S = _fill_family!(MStruct(), fam, rows, cols; steps=true)
        S["Steps"] = reshape(Float64.(r.steps), :, 1)          # as the option is stored in options_
        D[name] = S
    end
    P["dsge"] = D
    oo
end

# ====================================================================== smoothed, updated and filtered series
"""
Distribution over draws of a set of time series (one call of `pm3.m`): `names` and arrays in Dynare's layout: `mean`, `median`,
`var`, `hpd_inf`, `hpd_sup` (periods x series), `deciles` (9 x periods x series), `density` (gridpoints x 2 x periods x series) or `nothing`.
"""
struct SeriesDistribution
    names::Vector{String}
    mean::Matrix{Float64}
    median::Matrix{Float64}
    var::Matrix{Float64}
    hpd_inf::Matrix{Float64}
    hpd_sup::Matrix{Float64}
    deciles::Array{Float64,3}
    density::Union{Nothing,AbstractArray{Float64,4}}          # LazyDensities for long series
end

"""
`oo_.<name>.density.<variable>` of a long series (gridpoints x 2 x periods) without holding it: the posterior kernel densities of
the smoothed series of a 10,000-period sample are 82 MB per variable and Dynare stores ~30 of them (Octave's `accept_save` drops arrays of
over 5e6 elements), and a model with 200 periods and 15 variables still holds 70 MB of them after every estimation. A `LazyDensity` keeps the draws (draws x periods) and computes the very same array (`_posterior_density` of each period's
draws) when it is read; one materialised array is cached, `Array(a)` copies it. Series with fewer than `LAZY_DENSITY_MIN` elements per
variable stay ordinary arrays.
"""
struct LazyDensity <: AbstractArray{Float64,3}
    sample::Matrix{Float64}          # draws x periods
    gridpoints::Union{Int,DensityOptions}
    repeats::Union{Nothing,RepeatedDraws}
end
LazyDensity(sample, gridpoints) = LazyDensity(sample, gridpoints, nothing)
const LAZY_DENSITY_MIN = 50_000
const _LD_CACHE = Ref{Any}(nothing)
Base.size(a::LazyDensity) = (_ngrid(a.gridpoints), 2, size(a.sample, 2))
Base.IndexStyle(::Type{LazyDensity}) = IndexCartesian()
"The array `a` stands for (one is cached)."
function materialize(a::LazyDensity)
    c = _LD_CACHE[]
    c !== nothing && c[1] === a && return c[2]::Array{Float64,3}
    _LD_CACHE[] = nothing
    out = fill(NaN, size(a))
    for t in 1:size(a.sample, 2)
        out[:, :, t] = _posterior_density(view(a.sample, :, t); ngrid=a.gridpoints, repeats=a.repeats)
    end
    _LD_CACHE[] = (a, out)
    out
end
Base.getindex(a::LazyDensity, i::Int, j::Int, k::Int) = materialize(a)[i, j, k]
Base.Array{Float64,3}(a::LazyDensity) = copy(materialize(a))
Base.copy(a::LazyDensity) = copy(materialize(a))
"The densities of several series as the (gridpoints x 2 x periods x series) array that short series have: `v[i]` is the array of series `i`."
struct LazyDensities <: AbstractArray{Float64,4}
    v::Vector{LazyDensity}
end
Base.size(a::LazyDensities) = (size(a.v[1])..., length(a.v))
Base.IndexStyle(::Type{LazyDensities}) = IndexCartesian()
Base.getindex(a::LazyDensities, i::Int, j::Int, k::Int, l::Int) = a.v[l][i, j, k]
_to_mat(v::LazyDensity) = v                                 # `save`: computed when it is written, one after the other
clear_lazy_density_cache!() = (_LD_CACHE[] = nothing; nothing)

"`x` is (draws, periods, series)."
function series_distribution(names, x::AbstractArray{Float64,3}, mh_conf_sig::Real; density::Bool=true, gridpoints::Union{Int,DensityOptions}=512,
                             repeats::Union{Nothing,RepeatedDraws}=nothing)
    lazy = density && 2 * _ngrid(gridpoints) * size(x, 2) >= LAZY_DENSITY_MIN
    nd, T, n = size(x)
    st = series_stats(reshape(x isa Array{Float64} ? x : Float64.(x), nd, :), mh_conf_sig; density=density && !lazy, gridpoints=gridpoints, repeats=repeats)
    dens = st.density === nothing ? nothing : reshape(st.density, _ngrid(gridpoints), 2, T, n)
    lazy && size(x, 3) > 0 && (dens = LazyDensities([LazyDensity(Matrix{Float64}(x[:, :, i]), gridpoints, repeats) for i in 1:size(x, 3)]))
    rs(v) = reshape(v, T, n)
    SeriesDistribution(String.(names), rs(st.mean), rs(st.median), rs(st.var), rs(st.hpd_inf), rs(st.hpd_sup), reshape(st.deciles, 9, T, n), dens)
end

"""
What `pm3.m` stores for a covariance array over the draws (`oo_.FilterCovariance`, `oo_.Smoother.State_uncertainty`,
`oo_.Smoother.Init_State_uncertainty`): all variables, equal-tailed intervals (NaN from fewer than 3 draws), deciles (NaN from fewer than 10).
"""
struct CovarianceBands
    mean::Array{Float64}
    median::Array{Float64}
    variance::Array{Float64}
    deciles::Array{Float64}
    hpd_inf::Array{Float64}
    hpd_sup::Array{Float64}
end
function covariance_bands(draws::Vector{Array{Float64,N}}, conf::Float64) where {N}
    S = size(draws[1])
    B = CovarianceBands(zeros(S), zeros(S), zeros(S), fill(NaN, S..., 9), fill(NaN, S), fill(NaN, S))
    _covariance_bands!(B.mean, B.median, B.variance, reshape(B.deciles, :, 9), B.hpd_inf, B.hpd_sup, draws, conf)
    B
end
"""
The arrays of all draws, a column for each: in memory, or in a temporary file where they take more than `_DRAW_MEMORY` bytes (Smets-Wouters: 2.9 MB for each draw of the smoothed state's
covariance matrices, so 3.5 GB for the default 1,200). `store!` takes a draw, `covariance_bands` reads a block of elements at a time.
"""
mutable struct _DrawArrays
    nd::Int
    dims::Tuple
    data::Matrix{Float64}
    path::String
    lock::ReentrantLock
    limit::Int
end
"`stores`: how many share the memory."
_DrawArrays(nd::Int, stores::Int=1) = _DrawArrays(nd, (), zeros(0, 0), "", ReentrantLock(), _DRAW_MEMORY[] ÷ stores)
const _DRAW_MEMORY = Ref(2^30)
function store!(D::_DrawArrays, k::Int, X::Array{Float64})
    lock(D.lock) do
        if D.dims === ()
            D.dims = size(X)
            if 8 * length(X) * D.nd > D.limit
                D.path = tempname()                                # (removed when the session ends if the run fails before `_drop!`)
            else
                D.data = Matrix{Float64}(undef, length(X), D.nd)
            end
        end
        D.dims == size(X) || throw(DimensionMismatch("the draws have arrays of different sizes"))
        if isempty(D.path)
            copyto!(view(D.data, :, k), vec(X))
        else
            open(io -> (seek(io, 8 * length(X) * (k - 1)); write(io, X)), D.path; read=true, write=true, create=true)
        end
    end
    nothing
end
_drop!(D::_DrawArrays) = (isempty(D.path) || rm(D.path; force=true); D.data = zeros(0, 0); nothing)
"The bands of the draws `at` of `D`, which is emptied."
function covariance_bands(D::_DrawArrays, at::Vector{Int}, conf::Float64)
    S = D.dims
    n, m = prod(S), length(at)
    B = CovarianceBands(zeros(S), zeros(S), zeros(S), fill(NaN, S..., 9), fill(NaN, S), fill(NaN, S))
    size_ = 4096
    part, block = Vector{Float64}(undef, size_), Matrix{Float64}(undef, m, size_)
    io = isempty(D.path) ? nothing : open(D.path)
    try
        for a in 1:size_:n
            r = a:min(a + size_ - 1, n)
            for (j, k) in enumerate(at)
                if io === nothing
                    copyto!(part, 1, D.data, n * (k - 1) + a, length(r))
                else
                    seek(io, 8 * (n * (k - 1) + a - 1)); read!(io, view(part, 1:length(r)))
                end
                @inbounds for i in eachindex(r); block[j, i] = part[i]; end
            end
            _covariance_bands!(view(B.mean, r), view(B.median, r), view(B.variance, r), view(reshape(B.deciles, :, 9), r, :), view(B.hpd_inf, r), view(B.hpd_sup, r),
                               [view(block, :, i) for i in eachindex(r)], conf, Val(:columns))
        end
    finally
        io === nothing || close(io)
        _drop!(D)
    end
    B
end
_covariance_bands!(mean, median, variance, deciles, lo, hi, draws, conf::Float64) = _bands!(mean, median, variance, deciles, lo, hi, (k, i) -> draws[k][i], length(draws), length(draws[1]), conf)
_covariance_bands!(mean, median, variance, deciles, lo, hi, cols, conf::Float64, ::Val{:columns}) = _bands!(mean, median, variance, deciles, lo, hi, (k, i) -> cols[i][k], length(cols[1]), length(cols), conf)
function _bands!(mean, median, variance, deciles, lo, hi, at::F, n::Int, elements::Int, conf::Float64) where {F}
    v = zeros(n)
    probs = (1:9) .* 0.1
    p1 = (1 - conf) / 2
    for i in 1:elements
        s = 0.0
        for k in 1:n
            v[k] = at(k, i); s += v[k]
        end
        mean[i] = m = s / n
        ss = 0.0
        for k in 1:n
            ss += abs2(v[k] - m)
        end
        variance[i] = n > 1 ? ss / (n - 1) : 0.0
        sort!(v)
        median[i] = isodd(n) ? v[(n+1)÷2] : (v[n÷2] + v[n÷2+1]) / 2
        n > 2 && (lo[i] = _sorted_quantile_r5(v, p1); hi[i] = _sorted_quantile_r5(v, p1 + conf))
        if n > 9
            for (j, p) in enumerate(probs)
                deciles[i, j] = _sorted_quantile_r5(v, p)
            end
        end
    end
end

Base.@kwdef struct PosteriorSmootherStatistics
    var_names::Vector{String}
    mh_conf_sig::Float64
    n_draws::Int
    smoothed_variables::Union{Nothing,SeriesDistribution} = nothing
    updated_variables::Union{Nothing,SeriesDistribution} = nothing
    smoothed_shocks::Union{Nothing,SeriesDistribution} = nothing
    smoothed_measurement_errors::Union{Nothing,SeriesDistribution} = nothing
    constant::Union{Nothing,SeriesDistribution} = nothing
    trend::Union{Nothing,SeriesDistribution} = nothing
    trend_coeff::Union{Nothing,SeriesDistribution} = nothing
    init_state::Union{Nothing,SeriesDistribution} = nothing
    filtered_variables::Union{Nothing,SeriesDistribution} = nothing
    filtered_k_step_ahead::Dict{Int,SeriesDistribution} = Dict{Int,SeriesDistribution}()
    filtered_k_step_ahead_mean::Union{Nothing,Array{Float64,3}} = nothing
    filtered_k_step_ahead_variances::Union{Nothing,Array{Float64,3}} = nothing
    filter_step_ahead::Vector{Int} = Int[]
    params::Matrix{Float64} = zeros(0, 0)
    draws::Union{Nothing,Dict{String,Any}} = nothing
    loglinear::Bool = false
    filter_covariance::Union{Nothing,CovarianceBands} = nothing
    state_uncertainty::Union{Nothing,CovarianceBands} = nothing
    init_state_uncertainty::Union{Nothing,CovarianceBands} = nothing
    occbin_regimes::Any = nothing                       # OccbinRegimeBands (src/occbin_posterior.jl) of an OccBin model
end
Base.show(io::IO, r::PosteriorSmootherStatistics) = print(io, "PosteriorSmootherStatistics(", r.n_draws, " draws, ", length(r.var_names), " variables)")

# out[d, t, j] = A[d][t, cols[j]], written in the order of the memory
function _stack_draws!(out::Array{Float64,3}, A::Vector{Matrix{Float64}}, cols)
    T = size(out, 2)
    @inbounds for (jj, j) in enumerate(cols), t0 in 1:8:T, d in eachindex(A)       # eight periods share a cache line
        a = A[d]
        for t in t0:min(t0 + 7, T)
            out[d, t, jj] = a[t, j]
        end
    end
    out
end

"What `prior_posterior_statistics_core.m` stores for one draw (all variables in declaration order)."
function _draw_series(est::Estimation, res::SmootherResult, fsa::Vector{Int})
    nm = res.endo_names
    n = length(nm)
    mf = res.obs_index
    T = size(res.smoothed, 1)
    mat(d) = reduce(hcat, [d[v] for v in nm])
    cst, sv, uv = mat(res.Constant), mat(res.SmoothedVariables), mat(res.UpdatedVariables)
    trend = fill(NaN, T, n)
    for i in mf
        trend[:, i] = res.Trend[nm[i]]
    end
    tcoef = zeros(n)
    tcoef[mf] = res.TrendCoeffs[mf]
    init = Float64[res.Init_State[v] for v in nm]
    level = init .- res.init_state                 # the constant added to deviations (steady state, in logs under loglinear)
    init[mf] = res.init_state[mf] .+ res.obs_constant .+ trend[1, mf]
    fa = nothing
    if !isempty(fsa)
        # The observed variables as prior_posterior_statistics_core.m adds them up, in every column: (aK + constant) + trend, the trend
        # continued beyond the sample from its last value (the smoother's own k-step array adds trend(t - k) + k*coefficient, as
        # store_smoother_results.m: the same value, rounded otherwise; columns without a forecast, aK = 0, get the constant itself)
        fa = copy(res.FilteredVariablesKStepAhead)
        mx = size(fa, 3) - T
        trend_ext = vcat(trend[:, mf], trend[end:end, mf] .+ (1:mx) .* reshape(tcoef[mf], 1, :))
        prefilter = _est_flag(get(est.options, "prefilter", false))
        aK = _est_flag(get(res.options, "smoother_redux", false)) ? zeros(0, 0, 0) : res.filtered_dev
        for (j, k) in enumerate(res.filter_step_ahead)
            hi = size(fa, 3) - (mx - k)
            for c in axes(fa, 3)
                if !isempty(aK)
                    fa[j, mf, c] = prefilter ? ((aK[k, mf, c] .+ level[mf]) .+ (res.obs_constant .- level[mf])) .+ trend_ext[c, :] :
                                   (aK[k, mf, c] .+ res.obs_constant) .+ trend_ext[c, :]
                elseif c <= k || c > hi
                    fa[j, mf, c] = fa[j, mf, c] .- level[mf] .+ res.obs_constant .+ trend_ext[c, :]
                end
            end
        end
    end
    # prior_posterior_statistics_core.m adds log(SteadyState) to every variable under loglinear, also to the auxiliary variables of lagged
    # and led exogenous variables, whose steady state is 0 and which store_smoother_results.m (the frequentist smoother) leaves in levels:
    # their draws are -Inf there. A Dynare 7.2 defect: corrected by default (the smoothed shock, as the frequentist smoother), reproduced
    # under replicate_dynare_bugs=true.
    if _est_flag(get(est.options, "loglinear", false))
        aux_idx = findall(.!log_mask(est.model))
        if !isempty(aux_idx) && dynare_bug("posterior-smoother-auxiliary-loglinear", _est_flag(get(res.options, "replicate_dynare_bugs", false)))
            for i in aux_idx
                cst[:, i] .= -Inf; sv[:, i] .= -Inf; uv[:, i] .= -Inf; init[i] = -Inf
            end
        end
    end
    (smooth=sv, update=uv, innov=res.shocks, error=isempty(res.measurement_errors) ? nothing : res.measurement_errors,
     constant=cst, trend=trend, trend_coeff=tcoef, init_state=init, filter_step_ahead=fa)
end

function _memtrace(tag)
    get(ENV, "JDYN_MEMTRACE", "") == "" && return
    GC.gc()
    open("/tmp/memtrace.log", "a") do io
        println(io, time(), " ", tag, " live=", round(Base.gc_live_bytes()/2^20), "MB maxrss=", round(Sys.maxrss()/2^20), "MB")
    end
end

"""
prior_posterior_statistics_core.m solves the model at the draw (`compute_decision_rules`) before DsgeSmoother solves it again
(`dynare_resolve`): under discretion each solution starts from the previous one (discretionary_policy_1.m's persistent Hold), so the
first solve matters. A failure is left to the second solve.
"""
function _presolve_draw(est::Estimation, theta::AbstractVector)
    is_discretionary(est.model) || return nothing
    try
        first_order(est.model; params=model_params(est, theta), qz_criterium=est.options["qz_criterium"], loglinear=est.options["loglinear"])
    catch e
        e isa Union{BlanchardKahnError,SteadyStateError,LoglinearError} || rethrow()
    end
    nothing
end

"""
    posterior_smoother_statistics(est, mc=nothing; params=nothing, var_list, sub_draws, smoother, filtered_vars, filter_step_ahead,
        mh_conf_sig, density, drop, rng, keep_draws=false, smoother_kw...) -> PosteriorSmootherStatistics

Posterior distributions of smoothed, updated and filtered variables, shocks and measurement errors (the smoother branch of
`prior_posterior_statistics`, summarised by `pm3`): the Kalman smoother runs at every draw. `smoother`, `filtered_vars` and
`filter_step_ahead` default to the statement's options (`filtered_vars` alone means `filter_step_ahead = 1`, and
`filter_step_ahead` alone switches `filtered_vars` on). `filter_covariance` and, with `smoother`, `smoothed_state_uncertainty` (passed to the
smoother) add the distributions of these covariances (`filter_covariance`, `state_uncertainty`, `init_state_uncertainty`: `CovarianceBands`).
"""
function posterior_smoother_statistics(est::Estimation, mc::Union{Nothing,MCMCResult}=nothing; params=nothing, var_list=nothing,
                                       sub_draws=nothing, smoother=nothing, filtered_vars=nothing, filter_step_ahead=nothing,
                                       mh_conf_sig=nothing, density=nothing, drop=nothing, rng=nothing, keep_draws::Bool=false,
                                       smoother_kw...)
    m = est.model
    smo = _est_flag(_eopt(est, "smoother", smoother, false))
    fsa0 = _eopt(est, "filter_step_ahead", filter_step_ahead, Int[])
    fsa = fsa0 isa Real ? [Int(fsa0)] : Int.(vec(collect(fsa0)))
    fv = _est_flag(_eopt(est, "filtered_vars", filtered_vars, false))
    fv && isempty(fsa) && (fsa = [1])
    !isempty(fsa) && (fv = true)
    want(key) = _est_flag(get(smoother_kw, Symbol(key), get(est.options, key, false)))
    fcov, unc = want("filter_covariance"), smo && want("smoothed_state_uncertainty")
    occ = _occbin_posterior_smoother(est)                       # the OccBin smoother at every draw (src/occbin_posterior.jl)
    if occ && Bool(occbin_options(est)["smoother.inversion_filter"])          # the inversion filter gives neither forecasts nor covariances
        fv = fcov = unc = false; fsa = Int[]
        smo || throw(EstimationError("smoother_inversion_filter: filtered_vars, filter_step_ahead and filter_covariance have no effect with it; ask for smoother"))
    end
    (smo || fv || fcov) || throw(ArgumentError("neither smoother nor filtered_vars / filter_step_ahead requested"))
    conf = Float64(_eopt(est, "mh_conf_sig", mh_conf_sig, 0.9))
    dens_on, gp = _density_options(est)
    density === nothing || (dens_on = density)
    theta = _theta_draws(est, mc, params, sub_draws, drop, rng, "posterior_smoother_statistics")
    nd = size(theta, 1)
    names = moment_variable_list(est; var_list=var_list)       # check_list_of_variables.m: also consider_all_endogenous(_and_auxiliary)
    sel = Int[m.ie[v] for v in names]
    kw = Dict{Symbol,Any}(smoother_kw)
    kw[:filter_covariance] = fcov; kw[:smoothed_state_uncertainty] = unc
    rep = Bool(get(kw, :replicate_dynare_bugs, _model_replicate_bugs(m)))         # the smoother keeps it too (its statistics replicate Dynare's -Inf auxiliaries)
    # pm3.m (line 108) takes stock(1,:,2:n2+1,:) as the one-step-ahead forecast: the FIRST listed filter_step_ahead element, which is the
    # one-step-ahead forecast only when that element is 1
    first_step_bug = fv && fsa[1] != 1 && dynare_bug("pm3-filtered-variables-step", rep)
    fsa_run = (!fv || first_step_bug || 1 in fsa) ? fsa : vcat(fsa, 1)
    srt = sort(unique(fsa_run))
    isempty(fsa_run) || (kw[:filter_step_ahead] = srt)
    _mt = _memtrace
    _mt("smoother start")
    stores = Vector{Any}(undef, nd)
    covs = (V=_DrawArrays(nd, 1 + (fcov && unc)), U=_DrawArrays(nd, 1 + (fcov && unc)), U0=_DrawArrays(nd))
    regs = Vector{Any}(nothing, nd)
    ok = trues(nd)
    # the draws of the initial states of an OccBin model come from one generator, in order
    each = occ && unc ? (f -> foreach(k -> f(est, k), 1:nd)) : (f -> _each_draw(f, est, nd))
    each() do est, k
        local m, res, q, kw2_
        m = est.model
        k % 10 == 0 && _mt("draw $k")
        _presolve_draw(est, theta[k, :])
        res = try
            try
                occ ? _with_draw_options(est) do
                    _occbin_draw_smoother(est, (; more...) -> smooth(m; estimation=est, theta=theta[k, :], merge(kw, Dict{Symbol,Any}(more))...), dynare_rng(m); uncertainty=unc)
                end : smooth(m; estimation=est, theta=theta[k, :], kw...)
            catch e0
                # prior_posterior_statistics_core.m (run_smoother): after info 3 or 4 at a draw the retry loosens qz_criterium to
                # 1 + (qz_criterium - 1)*10 and calls compute_decision_rules(M_, opts_local, oo_) with three arguments instead of six: the
                # call stops with "'endo_steady_state' undefined" (`posterior-draw-qz-retry`). Corrected: the retry is made properly.
                ((e0 isa BlanchardKahnError && Int(bk_info_vector(e0)[1]) in (3, 4)) || (e0 isa SmootherError && occursin("Blanchard-Kahn conditions not satisfied", e0.msg))) || rethrow()
                dynare_bug("posterior-draw-qz-retry", rep) && throw(EstimationError("'endo_steady_state' undefined"))
                q = get(kw, :qz_criterium, nothing)
                q = q === nothing ? Float64(est.options["qz_criterium"]) : Float64(q)
                kw2_ = copy(kw); kw2_[:qz_criterium] = 1 + (q - 1) * 10
                occ ? _with_draw_options(est) do
                    _occbin_draw_smoother(est, (; more...) -> smooth(m; estimation=est, theta=theta[k, :], merge(kw2_, Dict{Symbol,Any}(more))...), dynare_rng(m); uncertainty=unc)
                end : smooth(m; estimation=est, theta=theta[k, :], kw2_...)
            end
        catch e
            e isa InterruptException && rethrow()
            e isa EstimationError && occursin("'endo_steady_state' undefined", e.msg) && rethrow()
            throw(EstimationError("posterior smoother: unable to smooth at draw $k ($(sprint(showerror, e)))"))
        end
        if res === nothing                                      # the OccBin smoother failed: the draw is left out
            ok[k] = false
            return
        end
        stores[k] = _draw_series(est, res, srt)
        occ && res.occbin.smoother.inversion_filter && fill!(stores[k].init_state, NaN)         # it has no smoothed initial state
        occ && (regs[k] = _draw_regimes(res.occbin.smoother, length(m.occbin_constraints), rep))
        fcov && store!(covs.V, k, Array{Float64,3}(res.Variance))
        unc && (store!(covs.U, k, Array{Float64,3}(res.State_uncertainty)); store!(covs.U0, k, Matrix{Float64}(res.Init_State_uncertainty)))
    end
    _mt("draws done")
    kept = findall(ok)                                          # (the numbers of the draws in `covs`)
    if !all(ok)
        any(ok) || throw(EstimationError("the OccBin smoother failed at every draw"))
        stores, regs, theta = stores[ok], regs[ok], theta[ok, :]
        nd = count(ok)
    end
    T = size(stores[1].smooth, 1)
    # (draws, T, n) from the (T, n) pieces, filled in place (no cat / permutedims / index copies of the whole stack)
    function stack(f, cols=nothing)
        c = cols === nothing ? (1:size(getfield(stores[1], f), 2)) : cols
        out = Array{Float64}(undef, nd, T, length(c))
        _stack_draws!(out, Matrix{Float64}[getfield(s, f) for s in stores], c)
    end
    # (draws, 1, n) from n-vectors
    function stack1(f, cols=nothing)
        c = cols === nothing ? (1:length(getfield(stores[1], f))) : cols
        out = Array{Float64}(undef, nd, 1, length(c))
        for (d, s) in enumerate(stores)
            a = getfield(s, f)
            for (jj, j) in enumerate(c)
                out[d, 1, jj] = a[j]
            end
        end
        out
    end
    rd = RepeatedDraws(theta; replicate=rep)                  # the B sub-draws (or prior draws) behind every density
    SD(nms, x) = series_distribution(nms, x, conf; density=dens_on, gridpoints=gp, repeats=rd)
    kw2 = Dict{Symbol,Any}(:var_names => names, :mh_conf_sig => conf, :n_draws => nd, :params => theta, :filter_step_ahead => fsa)
    if smo
        _mt("before SD")
        kw2[:smoothed_variables] = SD(names, stack(:smooth, sel))
        _mt("after smoothed_variables")
        kw2[:smoothed_shocks] = SD(m.exo_names, stack(:innov))
        kw2[:trend_coeff] = SD(names, stack1(:trend_coeff, sel))
        kw2[:init_state] = SD(names, stack1(:init_state, sel))
        kw2[:constant] = SD(names, stack(:constant, sel))
        kw2[:trend] = SD(names, stack(:trend, sel))
        kw2[:updated_variables] = SD(names, stack(:update, sel))
        if !isempty(est.groups.vn)               # estimated measurement-error standard deviations
            kw2[:smoothed_measurement_errors] = SD(["SE_EOBS_$v" for v in est.varobs], stack(:error))
        end
    end
    _mt("after smo SDs")
    fa = nothing
    if fv
        # (draws, steps in the user's order, n, T + max)
        pick = [findfirst(==(k), srt) for k in fsa]
        j1 = first_step_bug ? pick[1] : findfirst(==(1), srt)                  # the one-step-ahead forecast (pm3: the first listed)
        fa_one = Array{Float64}(undef, nd, size(stores[1].filter_step_ahead, 2), size(stores[1].filter_step_ahead, 3))
        for (d, s) in enumerate(stores)
            fa_one[d, :, :] = view(s.filter_step_ahead, j1, :, :)
        end
        fa = Array{Float64}(undef, nd, length(fsa), size(stores[1].filter_step_ahead, 2), size(stores[1].filter_step_ahead, 3))
        for (d, s) in enumerate(stores), (j, q) in enumerate(pick)
            fa[d, j, :, :] = view(s.filter_step_ahead, q, :, :)
        end
        mx = maximum(fsa)
        kw2[:filtered_variables] = SD(names, permutedims(fa_one[:, sel, 2:1+T], (1, 3, 2)))
        means = zeros(length(fsa), length(names), T + mx)
        variances = zeros(length(fsa), length(names), T + mx)
        kd = Dict{Int,SeriesDistribution}()
        for (j, k) in enumerate(fsa)
            sd = SD(names, permutedims(fa[:, j, sel, k+1:T+k], (1, 3, 2)))
            kd[k] = sd
            means[j, :, k+1:T+k] = permutedims(sd.mean)
            variances[j, :, k+1:T+k] = permutedims(sd.var)
        end
        kw2[:filtered_k_step_ahead] = kd
        kw2[:filtered_k_step_ahead_mean] = means
        # pm3.m line 324 copies Mean_filter_step_ahead into FilteredVariablesKStepAheadVariances (Var_filter_step_ahead is computed but unused)
        kw2[:filtered_k_step_ahead_variances] = dynare_bug("pm3-k-step-ahead-variances", rep) ? copy(means) : variances
    end
    _mt("after fv")
    if keep_draws
        d = Dict{String,Any}(string(f) => (f in (:trend_coeff, :init_state) ? stack1(f) : stack(f)) for f in (:smooth, :update, :innov, :constant, :trend, :trend_coeff, :init_state))
        stores[1].error === nothing || (d["error"] = stack(:error))
        fa === nothing || (d["filter_step_ahead"] = fa)
        kw2[:draws] = d
    end
    kw2[:loglinear] = _est_flag(get(est.options, "loglinear", false))
    fcov && (kw2[:filter_covariance] = covariance_bands(covs.V, kept, conf))
    if unc
        kw2[:state_uncertainty] = covariance_bands(covs.U, kept, conf)
        kw2[:init_state_uncertainty] = covariance_bands(covs.U0, kept, conf)
    end
    occ && smo && (kw2[:occbin_regimes] = occbin_regime_bands(regs, length(m.occbin_constraints), conf))
    PosteriorSmootherStatistics(; kw2...)
end

function _store_series!(S::MStruct, sd::SeriesDistribution; vector_density::Bool=true)
    for f in ("Mean", "Median", "Var", "deciles", "HPDinf", "HPDsup", "density")
        f == "density" && sd.density === nothing && continue
        haskey(S, f) || (S[f] = MStruct())
    end
    for (i, nm) in enumerate(sd.names)
        S["Mean"][nm] = _col(sd.mean[:, i]); S["Median"][nm] = _col(sd.median[:, i]); S["Var"][nm] = _col(sd.var[:, i])
        S["deciles"][nm] = Matrix{Float64}(sd.deciles[:, :, i])
        S["HPDinf"][nm] = _col(sd.hpd_inf[:, i]); S["HPDsup"][nm] = _col(sd.hpd_sup[:, i])
        if sd.density isa LazyDensities
            d = sd.density.v[i]
            S["density"][nm] = size(d, 3) == 1 ? materialize(d)[:, :, 1] : d             # (MATLAB has no trailing dimension of one: TrendCoeff, Init_State)
        elseif sd.density !== nothing
            d = convert(Array{Float64,3}, sd.density[:, :, :, i])
            S["density"][nm] = size(d, 3) == 1 ? d[:, :, 1] : d
        end
    end
    S
end

"`oo_.SmoothedVariables`, `UpdatedVariables`, `SmoothedShocks`, `SmoothedMeasurementErrors`, `Constant`, `FilteredVariables`, `Filtered_Variables_<k>_step_ahead`, `FilteredVariablesKStepAhead(Variances)` and `oo_.Smoother.{Trend, TrendCoeff, Init_State}`."
# pm3.m writes oo_.(name3).Mean.(name) & co. field by field: what the struct already holds (the frequentist smoother's per-variable
# series, the statistics of other variables from an earlier call) stays
_struct_or_new(S::MStruct, key) = (v = get(S, key, nothing); v isa MStruct ? v : MStruct())
function store_smoother_statistics!(oo::MStruct, r::PosteriorSmootherStatistics)
    for (key, sd) in (("SmoothedVariables", r.smoothed_variables), ("UpdatedVariables", r.updated_variables),
                      ("SmoothedShocks", r.smoothed_shocks), ("SmoothedMeasurementErrors", r.smoothed_measurement_errors),
                      ("Constant", r.constant), ("FilteredVariables", r.filtered_variables))
        sd === nothing || (oo[key] = _store_series!(_struct_or_new(oo, key), sd))
    end
    for k in sort(collect(keys(r.filtered_k_step_ahead)))
        key = "Filtered_Variables_$(k)_step_ahead"
        oo[key] = _store_series!(_struct_or_new(oo, key), r.filtered_k_step_ahead[k])
    end
    if any(x -> x !== nothing, (r.trend, r.trend_coeff, r.init_state))
        Sm = get(oo, "Smoother", nothing)
        Sm isa MStruct || (Sm = MStruct(); oo["Smoother"] = Sm)
        Sm["loglinear"] = r.loglinear          # prior_posterior_statistics.m (read by smoother2histval)
        for (key, sd) in (("Trend", r.trend), ("TrendCoeff", r.trend_coeff), ("Init_State", r.init_state))
            sd === nothing || (Sm[key] = _store_series!(_struct_or_new(Sm, key), sd))
        end
    end
    if r.filtered_k_step_ahead_mean !== nothing
        oo["FilteredVariablesKStepAhead"] = r.filtered_k_step_ahead_mean
        oo["FilteredVariablesKStepAheadVariances"] = r.filtered_k_step_ahead_variances
    end
    bands(b) = MStruct(["Mean" => b.mean, "Median" => b.median, "var" => b.variance, "post_deciles" => b.deciles, "HPDinf" => b.hpd_inf, "HPDsup" => b.hpd_sup])
    r.filter_covariance === nothing || (oo["FilterCovariance"] = bands(r.filter_covariance))
    if r.state_uncertainty !== nothing
        Sm = _struct_or_new(oo, "Smoother")
        oo["Smoother"] = Sm
        Sm["State_uncertainty"] = bands(r.state_uncertainty)
        Sm["Init_State_uncertainty"] = bands(r.init_state_uncertainty)
    end
    r.occbin_regimes === nothing || _store_occbin_regimes!(oo, r.occbin_regimes)
    oo
end
