# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# Dynare's piecewise-linear particle filter for OccBin models ("ppf": options_.occbin.filter.particle.status), port of pydyn/occbin_ppf.py, which follows Dynare 7.2's
# matlab/+occbin/+ppf/{engine, state_importance_sampling, conditional_data_density, draw_particles, compute_weights, state_priordens, joint_density, mcmc_draws,
# marginal_density, simulated_density, graphs}.m, matlab/+occbin/pkf_conditional_density.m, matlab/distributions/qmc_scrambled.m and the OccBin branch of
# matlab/kalman/likelihood/missing_observations_kalman_filter.m (Copyright (C) 2025-2026 Dynare Team, GPL-3.0-or-later).
#
# The piecewise Kalman filter (PKF) runs over the sample as always. In every period the particle filter then replaces its likelihood term: it draws the state of the
# period before (from the PKF's smoothed distribution or from its own particles), updates every particle with the regime found for it, and weights the particles. The
# PKF's recursion never uses them. When all particles stay in the PKF's regime, the PKF's distribution is taken again.
#
# Random numbers are Octave's in both modes: Dynare sets both seeds to 0 at the start of every likelihood evaluation, so the likelihood is a fixed function of the
# parameters. The draws depend on the signs of singular vectors, so both modes take Octave's singular value decomposition. docs/OCCBIN_PPF.md describes the method, the
# options, Dynare's faults (corrected unless `replicate_dynare_bugs`) and when to use JDyn's own `obc_filter = 'particle'` instead.

"Dynare's particle filter stops here with an error: a stop of the run, not a rejected parameter vector."
struct OccbinParticleError <: Exception
    msg::String
end
Base.showerror(io::IO, e::OccbinParticleError) = print(io, "OccbinParticleError: ", e.msg)
_ppf_stop(msg) = throw(OccbinParticleError(msg))

const _PPF_ENKF = "options_.occbin.filter.particle.ensemble_kalman_filter = true is refused: Dynare 7.2 stops in this branch (its state structure lacks the field graph_info). " *
                  "JDyn's own ensemble Kalman filter for models with occasionally binding constraints is options_.occbin.obc_filter = 'enkf';"
"A guard that Dynare does not have: its loops have no limit."
const _PPF_MAX_ROUNDS = 20000
"Tests only: a function (U, s) -> U that gives the singular vectors the signs of a recorded Octave run (rounding decides them where a state variable has no variance)."
const _PPF_SIGNS = Ref{Any}(nothing)

_ppf_requested(o) = Bool(o["filter.particle.status"]) || Bool(o["filter.init_periods_using_particles"])

"The settings `options_.occbin.filter.particle.*`."
struct _PPFOptions
    N::Int; empirical::Bool; threshold::Float64
    pkf_init::Bool; crit::Float64; override::Float64; burnin::Int
    diagnostics::Bool; draw_graphs::Bool; graph_periods::Vector{Int}; extra_draws::Bool
end
function _PPFOptions(o::Dict{String,Any})
    g(k) = o["filter.particle." * k]
    Bool(g("ensemble_kalman_filter")) && _ppf_stop(_PPF_ENKF)
    per = g("diagnostics.graph_periods")
    diagnostics = Bool(g("diagnostics.status"))
    N = Int(g("number_of_particles"))
    N >= 1 || _ppf_stop("options_.occbin.filter.particle.number_of_particles must be a positive integer")
    _PPFOptions(N, Bool(g("draw_states_from_empirical_density")), Float64(g("use_pkf_updated_state_threshold")), Bool(g("state_importance_sampling.pkf_init")),
                Float64(g("state_importance_sampling.logpost_crit_threshold")), Float64(g("state_importance_sampling.slice_override_iteration")),
                Int(g("state_importance_sampling.slice_burnin")), diagnostics, diagnostics && !Bool(g("diagnostics.nograph")),
                per === nothing ? Int[] : Int[Int(x) for x in (per isa Number ? [per] : vec(collect(per)))], diagnostics || Bool(g("empirical_data_density.status")))
end

# ====================================================================== arithmetic
_ppmt(A, B; ta=false, tb=false) = octave_exact() ? omtimes(Matrix{Float64}(A), Matrix{Float64}(B); ta=ta, tb=tb) : (ta ? A' : A) * (tb ? B' : B)
"`[U, X] = svd (P)`"
function _psvd(P::AbstractMatrix{Float64})
    all(isfinite, P) || _ppf_stop("svd: cannot take SVD of matrix containing Inf or NaN values")
    U, s, _ = osvd_full(P)
    _PPF_SIGNS[] === nothing ? (U, s) : (_PPF_SIGNS[](U, s)::Matrix{Float64}, s)
end
_psvdsym(V) = _psvd(0.5 .* (V .+ V'))
_pexp(x::Float64) = octave_exact() ? _mexp(x) : exp(x)
_plog(x::Float64) = x < 0 ? NaN : octave_exact() ? _mlog(x) : log(x)
"Octave's `sum`: from left to right (Julia's is pairwise)."
_psum(x) = octave_exact() ? foldl(+, x; init=0.0) : sum(x; init=0.0)
"`log (det (S))` of a diagonal matrix (the product can underflow to 0, as Dynare's)."
_plogdet(s::AbstractVector{Float64}) = isempty(s) ? 0.0 : _plog(prod(s))
"`mean (X, 2)`"
_pmean(X::AbstractMatrix{Float64}) = Float64[_psum(view(X, i, :)) / size(X, 2) for i in axes(X, 1)]
"`cov (X')` of Octave 8.4 (variables in rows)."
function _pcov(X::AbstractMatrix{Float64})
    m, n = size(X)
    if n == 1                                                    # cov of one row: the row is taken as one variable
        m == 1 && return zeros(1, 1)
        x = X[:, 1] .- _psum(X[:, 1]) / m
        return fill(_psum(x .* x) / (m - 1), 1, 1)
    end
    x = X .- _pmean(X)
    _ppmt(x, x; tb=true) ./ (n - 1)
end
_pchi2inv(p::Float64, n::Int) = octave_exact() ? _o_gaminv(p, n / 2, 2.0) : 2 * SpecialFunctions.gamma_inc_inv(n / 2, p, 1 - p)

const _PPF_NORMALS = Dict{Tuple{Int,Int},Matrix{Float64}}()
const _PPF_NORMALS_LOCK = ReentrantLock()
"`norminv (qmc_sequence (dim, int64 (1), 0, n)')` (n x dim); kept."
function _sobol_normals(dim::Int, n::Int)
    lock(_PPF_NORMALS_LOCK) do
        length(_PPF_NORMALS) > 64 && empty!(_PPF_NORMALS)
        get!(() -> Matrix{Float64}(_o_norminv.(permutedims(qmc_sequence(dim, 1, 0, n)[1]), 0.0, 1.0)), _PPF_NORMALS, (dim, n))
    end
end
"`norminv (qmc_scrambled (dim, n, scramble))` (n x dim); `scramble`: permute rows and columns."
function _qmc_normals(dim::Int, n::Int, scramble::Bool, rng::OctaveRNG)
    dim < 1 && _ppf_stop("qmc_sequence:: First input (dimension) has to be a positive integer! (the particle filter found no state uncertainty)")
    x = _sobol_normals(dim, n)
    scramble || return x
    rows = randperm(rng, n)
    cols = randperm(rng, dim)
    x[rows, cols]
end
"`B * sqrt (S) * q' + mean`"
_pdraw(U, s, q, mean) = _ppmt(_ppmt(U, Matrix(Diagonal(sqrt.(s)))), q; tb=true) .+ mean

# ====================================================================== distributions of the state
"One component of a mixture: kept and null directions of its covariance matrix, and the kept variances."
struct _PPFPart
    UR::Matrix{Float64}; UN::Matrix{Float64}; s::Vector{Float64}; ld::Float64
end
"The factorised components of a mixture (draw_particles.m, PriorStateInfo of state_importance_sampling.m)."
struct _PPFMixture
    mean::Matrix{Float64}; variance::Vector{Matrix{Float64}}; proba::Vector{Float64}
    tol::Float64
    parts::Vector{_PPFPart}
end
function _PPFMixture(mean, variance, proba, tol)
    parts = map(variance) do V
        U, s = _psvdsym(V)
        on = s .> tol
        _PPFPart(U[:, on], U[:, .!on], s[on], _plogdet(s[on]))
    end
    _PPFMixture(mean, variance, proba, tol, parts)
end
"Dynare's StateVector: the draws, and the mixture (Mean, Variance, proba) that they stand for."
struct _PPFStates
    draws::Matrix{Float64}; mean::Matrix{Float64}; variance::Vector{Matrix{Float64}}; proba::Vector{Float64}
    rank::Int; use_pkf::Bool; harmonic::Bool
end

"`vv' * iS * vv` of the columns of Y for component r (zero without a kept direction), and whether they lie outside its null space. `square_first`: the order of the products."
function _quadratic(f::_PPFMixture, r::Int, Y::AbstractMatrix{Float64}, square_first::Bool)
    p = f.parts[r]
    D = Y .- view(f.mean, :, r:r)
    N = size(Y, 2)
    q, outside = zeros(N), falses(N)
    if !isempty(p.s)
        vv = _ppmt(p.UR, D; ta=true)
        @inbounds for k in 1:N, j in eachindex(p.s)
            q[k] += square_first ? (1.0 / p.s[j]) * vv[j, k]^2 : vv[j, k] * (1.0 / p.s[j]) * vv[j, k]
        end
    end
    if size(p.UN, 2) > 0
        W = _ppmt(p.UN, D; ta=true)
        @inbounds for k in 1:N, j in axes(W, 1); outside[k] |= W[j, k]^2 > 3 * f.tol; end
    end
    q, outside
end
_logp0(f::_PPFMixture, r) = length(f.parts) > 1 ? _plog(f.proba[r]) : 0.0
"Minus two times the log density of a mixture from those of its components (rows)."
_mix(L::Matrix{Float64}) = Float64[(mn = minimum(view(L, :, k)); -2 * _plog(_psum(Float64[_pexp(-(l - mn) / 2.0) for l in view(L, :, k)])) + mn) for k in axes(L, 2)]
"The log densities (minus two times) of the columns of Y; `post`: draw_particles.m's own version, else state_priordens.m's."
function _minus2log(f::_PPFMixture, Y::AbstractMatrix{Float64}, post::Bool)
    nr = length(f.parts)
    L = zeros(nr, size(Y, 2))
    for r in 1:nr
        p = f.parts[r]
        q, outside = _quadratic(f, r, Y, post)
        L[r, :] = isempty(p.s) ? fill(0.0 - _logp0(f, r), length(q)) : p.ld .+ q .+ length(p.s) * LOG2PI .- _logp0(f, r)
        if post
            any(outside) && (L[r, outside] .= maximum(view(L, r, :)) + 100)
        else
            L[r, outside] .+= 100
        end
    end
    nr > 1 ? _mix(L) : L[1, :]
end

"draw_particles.m: `(yhat (mm x N), lpost, lprior)`; `prior = nothing`: the draws only."
function _draw_particles(base::Matrix{Float64}, f::_PPFMixture, prior::Union{Nothing,_PPFMixture}, N::Int, rng)
    nr = length(f.parts)
    Y = Matrix{Float64}[]
    for r in 1:nr
        p = f.parts[r]
        k = length(p.s)
        k > size(base, 2) && (base = _qmc_normals(k, N, false, rng))
        nd = nr == 1 ? N : r == 1 ? N - sum(Int[Int(_mround(q * N)) for q in f.proba[2:end]]) : Int(_mround(f.proba[r] * N))
        push!(Y, k > 0 ? _pdraw(p.UR, p.s, base[1:nd, 1:k], f.mean[:, r]) : repeat(f.mean[:, r:r], 1, nd))
    end
    y = nr == 1 ? Y[1] : reduce(hcat, Y)
    prior === nothing && return y, Float64[], Float64[]
    y, _minus2log(f, y, true), _minus2log(prior, y, false)
end

"compute_weights.m: the weights of all particles and the effective sample; `lnw` belongs to the particles `ok`."
function _ppf_weights(lnw0::Vector{Float64}, scale::Float64, ok::AbstractVector{Bool})
    lnw = lnw0 .* scale
    mx = -Inf
    for x in lnw; isnan(x) || (mx = max(mx, x)); end
    n = length(lnw)
    w0 = Float64[1.0 / n * _pexp(x - mx) for x in lnw]
    w = zeros(length(ok))
    w[ok] = w0 ./ _psum(w0)
    w, 1.0 / _psum(w .^ 2)
end
_ppf_resample(w::Vector{Float64}, rng) = kitagawa_indices!(Vector{Int}(undef, length(w)), Vector{Float64}(undef, length(w)), w, rand(rng))

# ====================================================================== the update of the particles
"The updated particles: minus two times the log density of the data, success, number of the regime, updated state and shocks."
struct _PPFSample
    lik::Vector{Float64}; ok::Vector{Bool}; gid::Vector{Int}; y11::Matrix{Float64}; eta::Matrix{Float64}
end
"The run over the sample: the random numbers, the regimes met (numbered) and what is kept for each period."
mutable struct _PPFRun
    ctx::_PKFContext
    opt::_PPFOptions
    rng::OctaveRNG
    ids::Dict{OccRegime,Int}
    regimes::Vector{OccRegime}
    history::Vector{NamedTuple}
    figures::Dict{Tuple{Symbol,Int},NamedTuple}
    kalman_tol::Float64
    cycled::Vector{Bool}                             # periods in which a particle's update cycled
    replicate::Bool                                  # replicate_dynare_bugs
    shock_rules::Dict{Int,Matrix{Float64}}           # regime's number: the responses of the filter states to the shocks (`_ppf_draw_states`)
end
_ppf_number!(run::_PPFRun, r::OccRegime) = get!(() -> (push!(run.regimes, r); length(run.regimes)), run.ids, r)

"One period: the PKF's likelihood term and distributions, and what the update of a particle needs (conditional_data_density.m)."
mutable struct _PPFPeriod
    run::_PPFRun
    t::Int
    step::_Step                                       # of a known state: no covariance, no data of the period before
    pair::Vector{OccRegime}                           # the PKF's regimes of this period and the next: the start of a particle's search
    regimes0::Tuple{OccRegime,OccRegime}              # predicted by the period before (kalman_update_engine.m)
    likpkf::Float64
    a::Vector{Float64}; P::Matrix{Float64}            # the state of the period before
    Py::Matrix{Float64}                               # the updated covariance matrix
    alphahat::Matrix{Float64}; V1::Matrix{Float64}    # smoothed states of both periods, uncertainty of the first
    a1y::Vector{Float64}; P1y::Matrix{Float64}        # the prediction of this period
    tol::Float64
    pkf_id::Int; base_id::Int
    graphs::Bool
    lik::Float64; gid::Int; code::Int                 # of the last particle; its state and shocks:
    y1::Vector{Float64}; eta::Vector{Float64}
end

"""
Update the particle whose state in the period before is `y` (deviations, filter states). The search starts at the PKF's regime; where it fails,
kalman_update_engine.m looks for a regime. The results are in `p`; returns whether there is one.
"""
function _ppf_particle!(p::_PPFPeriod, y::AbstractVector{Float64})::Bool
    ctx, s = p.run.ctx, p.step
    copyto!(s.a_prev, y); copyto!(s.a_upd, y); copyto!(s.a1_1, y)
    if ctx.fast !== nothing && !Bool(ctx.o["likelihood.IF_likelihood"])
        hit = try
            _search_fast!(ctx, s, p.pair, true)
        catch e
            e isa _FastGiveUp || rethrow()
            nothing
        end
        if hit !== nothing && hit.done && hit.code == 0
            out = hit.out::_OccFastOut
            fr = _frule(ctx, out.node[1])
            # a search that cycled: `out.s0` and `hit.eta` are those of the run before the last update (filter.periodic_solution_state)
            last = hit.cycled && ctx.last_update
            eta = last ? ctx.work.eta : hit.eta
            x = p.y1
            bad = false
            @inbounds for i in 1:ctx.mm
                z = fr.C[i]
                if last
                    for j in 1:length(ctx.sr); z += fr.Ts[i, j] * ctx.work.alpha1[j]; end
                else
                    for (j, c) in enumerate(ctx.sj); z += fr.Ts[i, j] * out.s0[c]; end
                end
                for e in 1:ctx.nexo; z += fr.R[i, e] * eta[e]; end
                x[i] = z; bad |= isnan(z)
            end
            if !bad && !isnan(hit.lik)
                p.lik, p.code, p.gid = hit.lik, 0, _ppf_number!(p.run, hit.regs[1])
                copyto!(p.eta, ctx.work.eta)
                hit.cycled && (p.run.cycled[p.t] = true)
                return true
            end
        end
    end
    res = _algo(ctx, s; regimes0=p.pair, guess_regime=true)
    if res.error_flag != 0
        s.P1_t = s.RR2 * ctx.Qs[ctx.q2] * s.RR2'
        res = _engine(ctx, p.t, s, p.regimes0)
    end
    p.code = res.error_flag
    res.error_flag == 0 || (p.lik = NaN; return false)
    res.cycled && (p.run.cycled[p.t] = true)
    p.lik, p.gid = res.lik, _ppf_number!(p.run, res.regimes[1])
    copyto!(p.y1, view(res.a::Matrix{Float64}, :, 1)); copyto!(p.eta, res.etahat::Vector{Float64})
    true
end
function _ppf_update(p::_PPFPeriod, yhat::Matrix{Float64})
    N, mm, nx = size(yhat, 2), size(yhat, 1), p.run.ctx.nexo
    u = _PPFSample(fill(NaN, N), fill(false, N), zeros(Int, N), zeros(mm, N), zeros(nx, N))
    for k in 1:N
        _ppf_particle!(p, view(yhat, :, k)) || continue
        u.lik[k], u.ok[k], u.gid[k] = p.lik, true, p.gid
        u.y11[:, k] = p.y1; u.eta[:, k] = p.eta
    end
    u
end

# -------------------------------------------------------------- the PKF's updated distribution
"StateVectorsPKF, and the kept directions of the updated covariance matrix with their variances."
function _pkf_draws(p::_PPFPeriod, scramble::Bool)
    U, s = _psvdsym(p.Py)
    on = s .> 1.0e-12
    m, N = p.alphahat[:, 2], p.run.opt.N
    if any(on)
        q = _qmc_normals(count(on), N, scramble, p.run.rng)
        return _pdraw(U[:, on], s[on], q, m), U[:, on], s[on]
    end
    _qmc_normals(length(m), N, scramble, p.run.rng)              # drawn all the same
    repeat(m, 1, N), U[:, on], s[on]
end
function _ppf_chi2(p::_PPFPeriod, X, U, s)
    vv = _ppmt(U, X .- p.alphahat[:, 2:2]; ta=true)
    Float64[_psum(Float64[vv[j, k] * (1.0 / s[j]) * vv[j, k] for j in eachindex(s)]) for k in axes(X, 2)]
end
"`any (is_pkf_regime)` and the share of the drawn particles in the PKF's regime reaches the threshold."
function _pkf_share(p::_PPFPeriod, u::_PPFSample, indx)
    on = u.ok .& (u.gid .== p.pkf_id)
    any(on) && count(i -> on[i], indx) / p.run.opt.N >= p.run.opt.threshold
end
_ppf_regimes(p::_PPFPeriod, u, indx) = (d = Dict{OccRegime,Int}(); for i in indx; g = u.gid[i]; g > 0 && (r = p.run.regimes[g]; d[r] = get(d, r, 0) + 1); end; d)
_ppf_qqplot!(p::_PPFPeriod, chi2, ns) = p.graphs && (N = p.run.opt.N; p.run.figures[(:state, p.t)] = (x=Float64[_pchi2inv(0.5 * 1 / N + j / N, ns) for j in 0:N-1], y=sort(chi2),
                                                                                                             data=Tuple{Float64,Float64}[]); nothing)

"""
The updated states `X = u.y11[:, indx]` of the particles that are kept. Dynare takes the mean of each given its state of the period before and the data (`ppf-updated-state-is-a-mean`):
the uncertainty about the period's shocks that the data leave is lost. Here a draw from that normal distribution, whose covariance matrix is that of the particle's regime.
"""
function _ppf_draw_states(p::_PPFPeriod, u::_PPFSample, indx::Vector{Int}, X::Matrix{Float64})
    run, ctx, di = p.run, p.run.ctx, p.step.di2
    Z, H, Q = ctx.Z[di, :], ctx.H[di, di], ctx.Qs[ctx.q2]
    gids = u.gid[indx]
    factors = map(sort!(unique(gids))) do g
        R = get!(() -> _rule(ctx, _regime_rule(ctx.ob, run.regimes[g], ctx.sim))[2], run.shock_rules, g)
        V = R * Q * R'
        scale = maximum(abs, V; init=0.0)
        if !isempty(di) && scale > 0
            VZ = V * Z'                                          # (without measurement error an observed variable at its bound has no variance: the pseudo-inverse)
            V = V .- VZ * pinv(Symmetric(Z * VZ .+ H); rtol=1.0e-12) * VZ'
        end
        U, s = _psvdsym(V)
        # the symmetric square root: rounding decides the signs of the singular vectors, and with them the draws would change
        g => (U .* sqrt.(ifelse.(s .> 1.0e-12 * scale, s, 0.0))') * U'
    end
    all(f -> all(iszero, f[2]), factors) && return X             # the data and the state of the period before determine the state
    dynare_bug("ppf-updated-state-is-a-mean", run.replicate) && return X
    z = randn(run.rng, size(X, 1), size(X, 2))
    Y = copy(X)
    for (g, B) in factors
        on = findall(==(g), gids)
        Y[:, on] .+= B * z[:, on]
    end
    Y
end

# -------------------------------------------------------------- pkf_conditional_density.m
function _ppf_conditional(p::_PPFPeriod, S0::_PPFStates)
    run, N = p.run, p.run.opt.N
    u = _ppf_update(p, S0.draws)
    any(u.ok) || _ppf_stop("the particle filter found no particle that can be updated in period $(p.t)")
    lik = u.lik[u.ok]
    w, ess = _ppf_weights(-lik ./ 2, 1.0, u.ok)
    indx = _ppf_resample(w, run.rng)
    X = u.y11[:, indx]                                           # the mean of each particle's state given the data
    PKF, U, s = _pkf_draws(p, true)
    mn = minimum(lik)
    liky = -_plog(_psum(Float64[_pexp(-l / 2 + mn / 2) for l in lik]) / length(lik)) * 2 + mn
    ns = length(s)
    same = if ns == 0
        p.pkf_id == p.base_id
    else
        chi2 = _ppf_chi2(p, X, U, s)
        _ppf_qqplot!(p, chi2, ns)
        maximum(chi2) < _pchi2inv(1 - 1 / N / 2, ns)
    end
    S = if same && _pkf_share(p, u, indx)
        _PPFStates(PKF, p.alphahat[:, 2:2], [p.Py], [1.0], ns, true, false)
    else
        X = _ppf_draw_states(p, u, indx, X)
        V, m = _pcov(X), _pmean(X)
        D = X
        if !run.opt.empirical
            U1, s1 = _psvdsym(V)
            on = s1 .> 1.0e-12
            D = any(on) ? _pdraw(U1[:, on], s1[on], _qmc_normals(count(on), N, true, run.rng), m) : (_qmc_normals(size(X, 1), N, true, run.rng); repeat(m, 1, N))
        end
        _PPFStates(D, reshape(m, :, 1), [V], [1.0], ns, false, false)
    end
    S, liky, (ess=ess, iterations=1, proposal="previous particles", regimes=_ppf_regimes(p, u, indx), failed=N - count(u.ok), slices=0, harmonic_mean=false)
end

# -------------------------------------------------------------- state_importance_sampling.m
"The drawn particles (positions in `indx`) by regime of the period when a mixture can be fitted, else nothing."
function _ppf_cases(p::_PPFPeriod, u::_PPFSample, indx, ns::Int)
    run, N = p.run, p.run.opt.N
    # two constraints: Dynare stops here (DYNARE_STOPS, `ppf-two-constraints-stop`)
    run.ctx.k > 1 && run.replicate && _ppf_stop("the particle filter stops with two constraints, as Dynare 7.2 does (state_importance_sampling.m sorts the particles by " *
        "regime with misplaced arguments). replicate_dynare_bugs = false runs it; so does options_.occbin.filter.particle.state_importance_sampling.pkf_init = false;")
    # none binds, only the first, only the second, both
    case = Int[sum(run.regimes[u.gid[i]][j][1][1] != 0 ? 2^(j - 1) : 0 for j in 1:run.ctx.k) + 1 for i in indx]
    cases = [findall(==(c), case) for c in 1:2^run.ctx.k]
    half = ns * (ns + 1) / 2
    use = [length(c) < min(N - half, 0.9 * N) && length(c) > max(half, 0.1 * N) for c in cases]
    count(use) > 1 && all(c -> use[c] == !isempty(cases[c]), eachindex(cases)) ? cases[use] : nothing
end
function _ppf_importance(p::_PPFPeriod, S0::_PPFStates; slice_override=nothing)
    run = p.run
    opt, N, rng, tol, mm = run.opt, run.opt.N, run.rng, p.tol, run.ctx.mm
    override = max(2.0, slice_override === nothing ? opt.override : Float64(slice_override))
    prior = _PPFMixture(S0.mean, S0.variance, S0.proba, tol)
    several_prior = length(prior.parts) > 1
    ns = maximum(length(q.s) for q in prior.parts)
    known = ns == 0                                              # the state is known exactly: Dynare stops here (DYNARE_STOPS, `ppf-no-state-uncertainty-stops`)
    qmc = known && !run.replicate ? zeros(N, 0) : _qmc_normals(ns, N, false, rng)
    niter = 0
    from_pkf = S0.use_pkf || known
    from_pkf || (niter = 1)
    info = from_pkf ? _PPFMixture(p.alphahat[:, 1:1], [p.V1], [1.0], tol) : _PPFMixture(S0.mean, S0.variance, S0.proba, tol)
    yhat, lpost, lprior = known ? (repeat(p.alphahat[:, 1:1], 1, N), zeros(N), zeros(N)) : _draw_particles(qmc, info, prior, N, rng)
    ESS, scale = 0.0, 1.0
    best, ymode = -Inf, zeros(mm)
    harmonic = false; log_ml = 0.0
    qmc_sample, again = true, false
    slices = redrawn = 0
    local u::_PPFSample, indx::Vector{Int}
    cases = nothing
    while ESS < 0.5 * N || again
        niter += 1
        niter > _PPF_MAX_ROUNDS && _ppf_stop("the particle filter did not reach an effective sample of half the particles in period $(p.t) after $_PPF_MAX_ROUNDS rounds " *
                                             "(Dynare would go on without end)")
        u = _ppf_update(p, yhat)
        all(u.ok) || (redrawn += _ppf_redraw!(p, u, yhat, lpost, lprior, info, prior, ns))
        lik = u.lik
        if qmc_sample
            again = false
            post = .-lik ./ 2 .- lprior ./ 2
            im = 1; mx = -Inf
            for (k, v) in enumerate(post); v > mx && ((im, mx) = (k, v)); end
            post[im] > best && (best = post[im]; ymode = yhat[:, im])
            lnw0 = post .+ lpost ./ 2
            w, ess1 = _ppf_weights(lnw0, 1.0, u.ok)
            ess1 > 0.5 * N && (scale = 1.0)
            several = any(!=(u.gid[1]), u.gid)
            ESS = 0.0
            while ESS < 0.5 * N
                w, ESS = _ppf_weights(lnw0, scale, u.ok)
                if ESS < 0.5 * N || (niter == 1 && several)
                    again = true
                    if niter == 1
                        several && (ESS = 0.0)
                        break
                    end
                    scale == 1.0e-6 && break
                    scale = max(1.0e-6, scale * 0.98)
                end
            end
            if !again && scale < 1
                if ESS > 0.5 * N
                    scale = min(1.0, scale * 1.1)
                    w, ESS = _ppf_weights(lnw0, scale, u.ok)
                end
                while ESS < 0.5 * N
                    scale = scale * 0.98
                    w, ESS = _ppf_weights(lnw0, scale, u.ok)
                end
                again = true
            end
            indx = _ppf_resample(w, rng)
        else
            indx = collect(1:N)
            ESS = Float64(N)
            again = !harmonic
        end
        cases = _ppf_cases(p, u, indx, ns)
        if again
            if niter == 1
                info = _PPFMixture(S0.mean, S0.variance, [1.0], tol)
            else
                qmc_sample = true
                Y = yhat[:, indx]
                if cases !== nothing
                    pr = Float64[length(c) for c in cases] ./ N
                    info = _PPFMixture(hcat((_pmean(Y[:, c]) for c in cases)...), [_pcov(Y[:, c]) for c in cases], pr ./ _psum(pr), tol)
                else
                    info = _PPFMixture(reshape(_pmean(Y), :, 1), [_pcov(Y)], [1.0], tol)
                end
            end
            if several_prior || !isfinite(override) || rem(niter, override) != 0
                yhat, lpost, lprior = _draw_particles(qmc, info, prior, N, rng)
            else
                qmc_sample = false
                slices += 1
                xsim, fsim = _ppf_slice(p, S0, prior, ymode)
                log_ml, flag = _ppf_harmonic_mean(permutedims(xsim), fsim, 2 / N)
                yhat, lpost, lprior = _draw_particles(permutedims(xsim), _PPFMixture(S0.mean, S0.variance, S0.proba, tol), prior, N, rng)
                scale = 1.0
                harmonic = flag == 0
                flag == 0 || (override = Inf)
            end
        end
    end
    # updated state
    PKF, U, s = _pkf_draws(p, false)
    X = u.y11[:, indx]
    lik = u.lik
    liky = if harmonic
        # the harmonic mean is taken over standard normal draws z of the state B z + m: without log(det(B)) Dynare's value is not the density of the data
        ld = prior.parts[1].ld
        -log_ml * 2 - (ld == 0 || dynare_bug("ppf-harmonic-mean-jacobian", run.replicate) ? 0.0 : ld)
    else
        mn = Inf
        for k in 1:N; v = lik[k] + lprior[k] - lpost[k]; isnan(v) || (mn = min(mn, v)); end
        -2 * _plog(_psum(Float64[_pexp(-lik[k] / 2 - lprior[k] / 2 + lpost[k] / 2 + mn / 2) for k in 1:N]) / N) + mn
    end
    nu = length(s)
    chi2 = nu == 0 ? Float64[] : _ppf_chi2(p, X, U, s)
    same = nu == 0 ? !any(>(1.0e-12), _psvd(_pcov(X))[2]) : maximum(chi2) < _pchi2inv(1 - 1 / N / 2, nu)
    S = if (p.pkf_id == p.base_id || (abs(ESS - N) < (1 / N)^2 && niter == 1 && from_pkf) || same) && _pkf_share(p, u, indx)
        _PPFStates(PKF, p.alphahat[:, 2:2], [p.Py], [1.0], nu, true, harmonic)
    else
        X = _ppf_draw_states(p, u, indx, X)
        m, V, pr = if cases !== nothing
            q = Float64[length(c) for c in cases] ./ N
            hcat((_pmean(X[:, c]) for c in cases)...), [_pcov(X[:, c]) for c in cases], q ./ _psum(q)
        else
            reshape(_pmean(X), :, 1), [_pcov(X)], [1.0]
        end
        D = opt.empirical ? X : _draw_particles(qmc, _PPFMixture(m, V, pr, tol), nothing, N, rng)[1]
        _PPFStates(D, m, V, pr, nu, false, harmonic)
    end
    nu > 0 && _ppf_qqplot!(p, chi2, nu)
    S, liky, (ess=ESS, iterations=niter, proposal=niter == 1 && from_pkf ? "PKF" : "prior and resampled draws", regimes=_ppf_regimes(p, u, indx), failed=redrawn, slices=slices,
              harmonic_mean=harmonic)
end

"The `while infox(1)` loop: a particle without a solution is drawn again from the current proposal. In Dynare it keeps the weight terms of the first draw (`ppf-redraw-keeps-weights`)."
function _ppf_redraw!(p::_PPFPeriod, u::_PPFSample, yhat::Matrix{Float64}, lpost::Vector{Float64}, lprior::Vector{Float64}, info::_PPFMixture, prior::_PPFMixture, ns::Int)
    n = 0
    keep = dynare_bug("ppf-redraw-keeps-weights", p.run.replicate)
    for k in findall(!, u.ok)
        done = false
        for _ in 1:_PPF_MAX_ROUNDS
            y, lp, lq = _draw_particles(randn(p.run.rng, 1, ns), info, keep ? nothing : prior, 1, p.run.rng)
            yhat[:, k] = y
            keep || ((lpost[k], lprior[k]) = (lp[1], lq[1]))
            _ppf_particle!(p, view(y, :, 1)) && (done = true; break)
        end
        done || _ppf_stop("the particle filter found no state that can be updated in period $(p.t) after $_PPF_MAX_ROUNDS draws (Dynare would go on without end)")
        u.lik[k], u.ok[k], u.gid[k] = p.lik, true, p.gid
        u.y11[:, k] = p.y1; u.eta[:, k] = p.eta
        n += 1
    end
    n
end

# -------------------------------------------------------------- mcmc_draws.m, joint_density.m
"Slice sampler of the state of the period before, in the units of its standard normal draws: (ns x N, N)."
function _ppf_slice(p::_PPFPeriod, S0::_PPFStates, prior::_PPFMixture, ymode::Vector{Float64})
    part, run = prior.parts[1], p.run
    s, rng = part.s, run.rng
    m = S0.mean[:, 1]
    x = vec(_ppmt(part.UR, reshape(ymode .- m, :, 1); ta=true)) .* sqrt.(1.0 ./ s)
    n = run.opt.N + run.opt.burnin
    lo, hi = _o_norminv(1.0e-10, 0.0, 1.0), _o_norminv(1 - 1.0e-10, 0.0, 1.0)
    ns = length(s)
    W, L, H = fill(0.8 * (hi - lo), ns), fill(lo, ns), fill(hi, ns)
    B = _ppmt(part.UR, Matrix(Diagonal(sqrt.(s))))
    density = _PPFDensity(p, prior, B, m, zeros(length(m)))
    function draw()
        while true
            z = randn(rng, ns)
            all(i -> L[i] <= z[i] <= H[i], 1:ns) && return z
        end
    end
    X, F = Matrix{Float64}(undef, ns, n), Vector{Float64}(undef, n)
    for k in 1:n
        r = slice_iteration(density, x, L, H, W, rng, draw, false, 0.0)
        x = r[1]
        X[:, k] = x; F[k] = r[2]
    end
    X[:, run.opt.burnin+1:end], F[run.opt.burnin+1:end]
end
"joint_density.m of the standard normal draws `z` (the state is B z + mean)."
struct _PPFDensity
    p::_PPFPeriod; prior::_PPFMixture; B::Matrix{Float64}; mean::Vector{Float64}; y::Vector{Float64}
end
function (d::_PPFDensity)(z::AbstractVector{Float64})::Float64
    y = d.y
    if octave_exact()
        y .= vec(_ppmt(d.B, reshape(Vector{Float64}(z), :, 1))) .+ d.mean
    else
        mul!(y, d.B, z); y .+= d.mean
    end
    _ppf_particle!(d.p, y) || return -1.0e8
    -(d.p.lik / 2 + _minus2log1(d.prior, y) / 2)
end
"`_minus2log (f, y, false)` of one state and one component."
function _minus2log1(f::_PPFMixture, y::Vector{Float64})
    (octave_exact() || length(f.parts) > 1) && return _minus2log(f, reshape(y, :, 1), false)[1]
    q, e, outside = f.parts[1], 0.0, false
    @inbounds for j in eachindex(q.s)
        v = 0.0
        for i in eachindex(y); v += q.UR[i, j] * (y[i] - f.mean[i, 1]); end
        e += v * (1.0 / q.s[j]) * v
    end
    @inbounds for j in axes(q.UN, 2)
        v = 0.0
        for i in eachindex(y); v += q.UN[i, j] * (y[i] - f.mean[i, 1]); end
        outside |= v^2 > 3 * f.tol
    end
    (isempty(q.s) ? 0.0 : q.ld + e + length(q.s) * LOG2PI) + (outside ? 100.0 : 0.0)
end

"marginal_density.m of +ppf: Geweke's modified harmonic mean of the draws `x2` (n x npar) with log densities `logpo2`: `(value, crit_flag)`."
function _ppf_harmonic_mean(x2::AbstractMatrix{Float64}, logpo2::Vector{Float64}, tolerance::Float64)
    n, npar = size(x2)
    mode = maximum(logpo2)
    Xt = permutedims(x2)
    mu, S = _pmean(Xt), _pcov(Xt)
    logdet_, iS = if octave_exact()
        ld = try
            2 * _psum(_plog.(diag(ochol(S))))
        catch e
            e isa LinearAlgebra.PosDefException || rethrow()
            NaN
        end
        ld, something(npar <= _OLA_KMAX ? octave_inv_det_rcond(S, true, false)[3] : _inv_or_inf(S), fill(Inf, npar, npar))
    else
        c = cholesky(Symmetric(S); check=false)
        (issuccess(c) ? logdet(c) : NaN), (rank(S) == npar ? inv(S) : fill(Inf, npar, npar))
    end
    D = x2 .- mu'
    DS = _ppmt(D, iS)
    dev0 = Float64[_psum(DS[i, :] .* D[i, :]) for i in 1:n]
    increase, flag = 1.0, 0
    checks, values = Float64[], Float64[]
    while true
        m = zeros(9)
        for k in 1:9
            pr = 0.1 + 0.1 * (k - 1)
            crit, acc = _pchi2inv(pr, npar), 0.0
            for i in 1:n
                dev = dev0[i] / increase
                dev <= crit || continue
                acc += _pexp(-_plog(pr) - (npar * LOG2PI + (npar * _plog(increase) + logdet_) + dev) / 2 - logpo2[i] + mode)
            end
            m[k] = mode - (acc > 0 ? _plog(acc / n) : acc == 0 ? -Inf : NaN)
        end
        push!(checks, abs((m[9] - m[1]) / m[9])); push!(values, _psum(m) / 9)
        (checks[end] > tolerance || isinf(m[1])) || break
        first_ = increase == 1
        increase = 1.2 * increase
        !first_ && increase > 20 && (flag = 1; break)
    end
    im = 1; mn = Inf
    for (i, c) in enumerate(checks); c < mn && ((im, mn) = (i, c)); end
    values[im], flag
end

# -------------------------------------------------------------- engine.m
_rng_mark(r::OctaveRNG) = copy(r)
function _rng_rewind!(r::OctaveRNG, m::OctaveRNG)
    copyto!(r.u.mt, m.u.mt); r.u.pos = m.u.pos; copyto!(r.n.mt, m.n.mt); r.n.pos = m.n.pos
    nothing
end
"One call of `occbin.ppf.engine`: the states for the next period, minus two times the log density of the data, and what is reported."
function _ppf_engine(p::_PPFPeriod, S0_::Union{Nothing,_PPFStates})
    run = p.run
    opt, N, rng = run.opt, run.opt.N, run.rng
    S0 = if S0_ === nothing
        U, s = _psvdsym(p.P)
        on = s .> 1.0e-12
        D = any(on) ? _pdraw(U[:, on], s[on], _qmc_normals(count(on), N, true, rng), p.a) : repeat(p.a, 1, N)
        _PPFStates(D, reshape(p.a, :, 1), [p.P], [1.0], count(on), true, false)
    else
        S0_
    end
    shocks = zeros(0, 0)
    if opt.extra_draws                                           # simulated_density.m and empirical_data_density: only the random numbers and the figure remain
        U, s = _psvd(run.ctx.Qs[run.ctx.q2])
        on = sqrt.(abs.(s)) .> 1.0e-10
        shocks = _pdraw(U[:, on], s[on], _qmc_normals(count(on), N, true, rng), zeros(size(U, 1)))
    end
    p.graphs = opt.draw_graphs && (isempty(opt.graph_periods) || p.t in opt.graph_periods)
    start = _rng_mark(rng)
    if opt.pkf_init && (S0.use_pkf || !opt.empirical)
        S, liky, info = _ppf_importance(p, S0)
        if abs(liky - p.likpkf) > opt.crit
            liky1 = liky
            new = nothing
            if !S.harmonic
                _rng_rewind!(rng, start)
                tmp = _ppf_importance(p, S0; slice_override=1)
                if abs(tmp[2] - p.likpkf) < opt.crit || isinf(liky)
                    new = tmp
                else
                    _rng_rewind!(rng, start)
                    liky1 = _ppf_conditional(p, S0)[2]
                end
            else
                _rng_rewind!(rng, start)
                liky1 = _ppf_conditional(p, S0)[2]
            end
            if abs(liky1 - p.likpkf) < opt.crit && new === nothing
                tol0 = p.tol
                for factor in (10, 100, 0.1)
                    p.tol = tol0 * factor
                    _rng_rewind!(rng, start)
                    tmp = _ppf_importance(p, S0)
                    abs(tmp[2] - p.likpkf) < opt.crit && (new = tmp; break)
                end
                p.tol = tol0
            end
            new === nothing || ((S, liky, info) = new)
        end
    else
        S, liky, info = _ppf_conditional(p, S0)
    end
    if opt.extra_draws
        isempty(opt.graph_periods) && S0.use_pkf && S.use_pkf && (p.graphs = false)
        p.graphs && _ppf_predictive!(p, S0, shocks)
    end
    S, liky, info
end

"The figure of graphs.m that Dynare draws under Octave: the simulated observations against the PKF's predictive density."
function _ppf_predictive!(p::_PPFPeriod, S0::_PPFStates, shocks::Matrix{Float64})
    ctx, di = p.run.ctx, p.step.di2
    Z, ob = ctx.Z[di, :], ctx.ob
    Y = Vector{Float64}[]
    for k in 1:p.run.opt.N
        init = zeros(ctx.n); init[ctx.r] = S0.draws[:, k]
        flag, out = _occ_solve(ob, reshape(shocks[:, k], 1, :), init, ctx.sim)
        flag == 0 && push!(Y, Z * (out.piecewise[1, ctx.r] .- ob.ys[ctx.r]))
    end
    isempty(Y) && return
    z = reduce(hcat, Y)
    n = size(z, 2)
    U, s = _psvdsym(Z * p.P1y * Z' .+ ctx.H[di, di])
    on = s .> 1.0e-12
    any(on) || return
    Uz, sz = _psvd(_pcov(z))
    oz = sz .> 1.0e-12
    q(B, w, v) = vec(sum((B' * v) .^ 2 .* w; dims=1))
    UP, iS, UZ, iSZ = U[:, on], 1.0 ./ s[on], Uz[:, oz], 1.0 ./ sz[oz]
    m, y = Z * p.a1y, p.step.y2[di]
    chi2 = q(UP, iS, z .- m)
    cy, cz = q(UP, iS, reshape(y .- m, :, 1))[1], q(UZ, iSZ, reshape(y .- vec(sum(z; dims=2)) ./ n, :, 1))[1]
    i1, i2 = argmin(q(UP, iS, z .- y)), argmin(q(UZ, iSZ, z .- y))
    p.run.figures[(:predictive, p.t)] = (x=Float64[_pchi2inv(0.5 * 1 / n + j / n, count(on)) for j in 0:n-1], y=sort(chi2),
                                         data=Tuple{Float64,Float64}[(cy, cz), (cy, chi2[i1]), (cy, chi2[i2])])
    nothing
end

# ====================================================================== the loop over the periods
"""
    OccbinParticles

What Dynare's OccBin particle filter did (`PKFResult.particles`): `history`, one entry for each period in which it ran (`period`, `pkf` and `ppf`: the two likelihood terms, as
minus the log density, `use_pkf`, `ess`, `iterations`, `proposal`, `regimes` of the drawn particles, `failed`, `slices`, `harmonic_mean`), `use_pkf` (one entry a period: the
Kalman filter's distribution was kept), `states` (the last particles) and `figures` (the numbers of the QQ plots).
"""
struct OccbinParticles
    history::Vector{NamedTuple}
    use_pkf::Vector{Bool}
    states::Union{Nothing,_PPFStates}
    figures::Dict{Tuple{Symbol,Int},NamedTuple}
end
Base.show(io::IO, p::OccbinParticles) = print(io, "OccbinParticles(", length(p.history), " periods, ", count(p.use_pkf), " of them with the Kalman filter's distribution)")

"The PKF's `alphahaty` and `V(:,:,1)` of period t (occbin_kalman_update0 with the final regime's rule), the prediction of the period, and the state of the period before."
function _ppf_smoothed(ctx::_PKFContext, res::PKFResult, t::Int, Y, data_index)
    pp, mm = size(ctx.Z, 1), ctx.mm
    T, R, C = res.TT[t], res.RR[t], res.CC[t]
    s = t == 1 ? _Step(ctx, res.ainit, res.ainit, res.Pinit, res.Pinit, Int[], data_index[1], Y[:, 1], T, R, C, zeros(pp), zeros(pp), zeros(mm, pp), false) :
        _Step(ctx, res.a0[:, t-1], res.a1[:, t-1], res.P0[t-1], res.P1[t-1], data_index[t-1], data_index[t], Y[:, t], T, R, C, res.v[:, t-1], zeros(pp), zeros(mm, pp), false)
    isempty(s.L1) && _step_previous!(s)
    up = _update_multi(s, T, R, C)
    N2 = zeros(mm, mm)
    if !isempty(s.di2)
        Z2 = ctx.Z[s.di2, :]
        F = Z2 * up.P1_2 * Z2' .+ ctx.H[s.di2, s.di2]
        N2 = Z2' * (ctx.rescale ? (sg = sqrt.(diag(F)); inv(F ./ (sg * sg')) ./ (sg * sg')) : inv(F)) * Z2
    end
    N1 = s.L1' * (T' * N2 * T) * s.L1
    isempty(s.di1) || (Z1 = ctx.Z[s.di1, :]; N1 = Z1' * s.iF1 * Z1 + N1)
    s.a_prev, s.P_prev, up.alphahat, s.P1_1 - s.P1_1 * N1 * s.P1_1, up.a1[:, 2], up.P1_2
end

"""
    occbin_particle_filter(ctx, Y, a, P; data_index, presample, base_value, ...) -> PKFResult

missing_observations_kalman_filter.m with `options_.occbin.filter.particle.status` or `.init_periods_using_particles`: the piecewise Kalman filter's result with the particle
filter's likelihood terms, and `particles` (`OccbinParticles`).
"""
function occbin_particle_filter(ctx::_PKFContext, Y::AbstractMatrix, a::AbstractVector, P::AbstractMatrix; data_index=nothing, presample::Integer=0, base_value=nothing,
                                lik_init::Integer=1, Harvey_scale_factor::Real=10.0, riccati_tol::Real=1e-6, no_more_missing::Integer=1, regimes_init=nothing, replicate::Bool=_model_replicate_bugs(ctx.ob.model),
                                start=nothing)
    o = ctx.o
    opt = _PPFOptions(o)
    pp, last = size(Y)
    di = data_index === nothing ? _all_index(Y) : data_index
    fpou = Int(o["likelihood.first_period_occbin_update"])
    replicate && 1 < fpou <= last && !("ppf-first-period-update" in CORRECTED_BUGS) && _ppf_stop(                                     # DYNARE_STOPS, `ppf-first-period-update`
        "Dynare's particle filter needs options_.occbin.likelihood.first_period_occbin_update = 1 (with a later period Dynare stops: 'StateVector' undefined)")
    trace = Vector{Any}(nothing, last)
    keep(t, step, res) = (trace[t] = (res.regimes, res.T[2], res.R[2], res.C[2]); nothing)
    res = _pkf_forward(ctx, Y, a, P; data_index=di, presample=Int(presample), check_inf=false, regimes_init=regimes_init, after_update=keep, replicate=replicate, lik_init=lik_init, Harvey_scale_factor=Harvey_scale_factor, start=start)
    isempty(res.ainit) && ((a00, P00) = start === nothing ? (a, P) : start; res.ainit = Vector{Float64}(a00); res.Pinit = Matrix{Float64}(tril(P00) + tril(P00, -1)'))        # the filter failed in a later period
    failed = res.error_code == 0 ? last + 1 : res.error_period
    raw = res.error_code == 0 ? 2.0 .* res.lik : copy(res.lik)
    run = _PPFRun(ctx, opt, OctaveRNG(0), Dict{OccRegime,Int}(), OccRegime[], NamedTuple[], Dict{Tuple{Symbol,Int},NamedTuple}(), ctx.kalman_tol, fill(false, last),
                  replicate, Dict{Int,Matrix{Float64}}())
    lik = copy(raw)
    likUB = base_value === nothing ? nothing : _max_data_density(ctx, start === nothing ? P : start[2], di, fpou, lik_init, Harvey_scale_factor, riccati_tol, no_more_missing; replicate)
    status, init = Bool(o["filter.particle.status"]), Bool(o["filter.init_periods_using_particles"])
    first_binding, use_updated = Int(o["likelihood.first_period_binding_regime_allowed"]), Bool(o["likelihood.use_updated_regime"])
    use_pkf = fill(false, last)
    S = nothing
    base, mm = ctx.base, ctx.mm
    result(L, l, code, t, rejected) = PKFResult(LIK=L, lik=l, a0=res.a0, a1=res.a1, P0=res.P0, P1=res.P1, regimes=res.regimes[1:min(last, end)], error_code=code, error_period=t, TT=res.TT,
        RR=res.RR, CC=res.CC, v=res.v, ainit=res.ainit, Pinit=res.Pinit, aK=res.aK, occbin=ctx.ob, rejected_at=rejected, particles=OccbinParticles(run.history, use_pkf, S, run.figures),
        periodic_periods=any(run.cycled) ? sort!(union(res.periodic_periods, findall(run.cycled))) : res.periodic_periods)
    for t in 1:last
        t == failed && return result(Inf, 0.5 .* lik, res.error_code, t, 0)
        if t >= fpou
            regy = trace[t][1]
            likx = t < first_binding && regy[1] != base ? Inf : raw[t]
            if status || init
                _set_period!(ctx, t)
                # the first period, and the one after the periods without OccBin's update (first_period_occbin_update): the regime where nothing binds
                reg0, rule = t == 1 || trace[t-1] === nothing ? ((base, base), (ctx.T0, ctx.R0, zeros(mm))) : ((trace[t-1][1][2], trace[t-1][1][3]), (trace[t-1][2], trace[t-1][3], trace[t-1][4]))
                a_, P_, alphahat, V1, a1y, P1y = _ppf_smoothed(ctx, res, t, Y, di)
                step = _Step(ctx, zeros(mm), zeros(mm), zeros(mm, mm), zeros(mm, mm), Int[], di[t], Y[:, t], rule..., zeros(pp), zeros(pp), zeros(mm, pp), false)
                step.P1_t = zeros(mm, mm)
                p = _PPFPeriod(run, t, step, OccRegime[regy[1], regy[2]], reg0, likx, a_, P_, res.P0[t], alphahat, V1, a1y, P1y, run.kalman_tol,
                               _ppf_number!(run, regy[1]), _ppf_number!(run, base), false, 0.0, 0, 0, zeros(mm), zeros(ctx.nexo))
                S, likx, info = _ppf_engine(p, S)
                use_pkf[t] = S.use_pkf
                push!(run.history, merge((period=t, pkf=0.5 * raw[t], ppf=0.5 * likx, use_pkf=S.use_pkf), info))
                # with the diagnostics Dynare does not switch the particles off, and stops in the next period (DYNARE_STOPS, `ppf-diagnostics-never-stop`)
                S.rank == 0 && !(opt.extra_draws && replicate) && (status = false)
                S.use_pkf && (init = false)
            end
            isinf(likx) && return result(Inf, 0.5 .* lik, 320, t, 0)
            use_updated && (lik[t] = likx)
        end
        if likUB !== nothing
            likUB[t] = lik[t]
            bound = _seqsum_half(likUB, presample)
            -bound < base_value && return result(bound, 0.5 .* likUB, 0, 0, t)
        end
    end
    l = 0.5 .* lik
    result(octave_exact() ? _seqsum_half(lik, presample) : sum(l[presample+1:end]), l, 0, 0, 0)
end
