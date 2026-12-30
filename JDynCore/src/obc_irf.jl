# DynareOBC's averaged and median impulse responses and its simulated moments, behind the OccBin interface (the port of
# pydyn/obc_irf.py; DynareOBC: Core/OBCSimulation/FastIRFs.m, SlowIRFs.m, ExpectedReturn.m, Core/Display/DispMoments.m).
#
# `irf_occbin(ob; obc_irf = ...)`:
#   "occbin" (default)  Dynare's definition (occbin.jl; nothing here is used)
#   "fast"    DynareOBC's default: the expected path after the shock from the mean state, the news shocks solved once
#             (by cubature if `obc_cubature`)
#   "mean"    DynareOBC's SlowIRFs: mean over replications of (simulation with the shock - without), same future shocks,
#             from the state reached after a burn-in
#   "median"  DynareOBC's MedianIRFs: the same with the median

const OBC_IRF_METHODS = (:occbin, :fast, :mean, :median)
const OBC_IRF_AR = 5                                   # autocorrelation lags of the moments (DynareOBC)
const _OBC_IRF_FIELDS = ("obc_irf", "obc_irf_replications", "obc_irf_drop", "obc_irf_shock_scale", "obc_irf_around_zero",
                         "obc_irf_seed", "obc_irf_periods")
const _OBC_MOMENT_FIELDS = ("obc_moments", "obc_moments_drop", "obc_moments_periods")

# ---------------------------------------------------------------------------------------------------- options
"The `obc_irf*` and `obc_moments*` lines of a flat `options_.occbin` dictionary, validated."
function _obc_dobc_options(flat::AbstractDict)
    out = Dict{Symbol,Any}()
    for k in (_OBC_IRF_FIELDS..., _OBC_MOMENT_FIELDS...)
        haskey(flat, k) || continue
        v = flat[k]
        s = Symbol(k)
        out[s] = if k == "obc_irf"
            _obc_symbol_option(v, k, OBC_IRF_METHODS)
        elseif k == "obc_moments" || k == "obc_irf_around_zero"
            _obc_flag(v)
        elseif k == "obc_irf_shock_scale"
            _obc_float_option(v, k; lo=-Inf)
        elseif k == "obc_irf_replications" || k == "obc_irf_periods"
            _obc_int_option(v, k; min=1)
        else
            _obc_int_option(v, k; min=0)
        end
    end
    out
end

function _obc_dobc_native(m::Model)
    o = get(m.matlab_options, "occbin", nothing)
    o isa MStruct ? _obc_dobc_options(_flat_options(o)) : Dict{Symbol,Any}()
end

"IRF settings: explicit arguments, else the mod file's `options_.occbin.obc_irf*` (`native`), else DynareOBC's defaults."
function _obc_irf_settings(native::AbstractDict; obc_irf=nothing, replications=nothing, drop=nothing, shock_scale=nothing,
                           around_zero=nothing, seed=nothing)
    pick(v, key, default) = v === nothing ? get(native, key, default) : v
    (method=_obc_symbol_option(pick(obc_irf, :obc_irf, :occbin), "obc_irf", OBC_IRF_METHODS),
     replications=_obc_int_option(pick(replications, :obc_irf_replications, 50), "obc_irf_replications"; min=1),
     drop=_obc_int_option(pick(drop, :obc_irf_drop, 100), "obc_irf_drop"; min=0),
     shock_scale=_obc_float_option(pick(shock_scale, :obc_irf_shock_scale, 1.0), "obc_irf_shock_scale"; lo=-Inf),
     around_zero=_obc_flag(pick(around_zero, :obc_irf_around_zero, false)),
     seed=_obc_int_option(pick(seed, :obc_irf_seed, 0), "obc_irf_seed"; min=0))
end

# ------------------------------------------------------------------------------------------------------ engine
# Many independent simulations (or expected paths) of the news-shock method side by side, on the maps of `ObcHO` /
# `ObcHORegime`. The state of a column is (y1, y2, y3, o, prev), n x R in declaration order: the pruned components,
# the cumulative effect of past news shocks and last period's total (deviations from the point of approximation).
struct ObcEngine{H}
    h::H
    V::Matrix{Float64}            # unconditional variance of the first-order states (order >= 2)
    m2s::Vector{Float64}          # DynareOBC's Mean_z: mean of the second-order states
    mean::Vector{Float64}         # ... and of every variable (zero at order 1)
    counts::Vector{Int}           # cubature points of the solves so far: relevant, dropped, classes a, b, c
end

struct ObcEngineState
    y1::Matrix{Float64}
    y2::Matrix{Float64}
    y3::Matrix{Float64}
    o::Matrix{Float64}
    prev::Matrix{Float64}
end

function ObcEngine(h)
    n, ns = h.n, h.ns
    V, m2s, mn = zeros(ns, ns), zeros(ns), zeros(n)
    if h.order >= 2
        F = h.ghxs
        if ns > 0
            maximum(abs, eigvals(F)) >= 1 - 1e-8 &&
                throw(ArgumentError("obc_irf / obc_moments at order 2 or 3 need a stationary model: the mean of the pruned state " *
                                    "(DynareOBC's starting point) does not exist with a unit root"))
            V = _obc_lyapunov(F, h.SigS)
            m2s = (I - F) \ (0.5 .* (h.ghxx[h.sv, :] * vec(V)) .+ h.c2[h.sv])
        end
        mn = h.ghx * m2s .+ 0.5 .* (h.ghxx * vec(V)) .+ h.c2
    end
    ObcEngine(h, V, m2s, mn, zeros(Int, 5))
end

_engine_cubature(h) = h.cubature && size(h.R, 2) > 0

"DynareOBC's initial state of `R` columns: the mean of the pruned state, no past news shocks."
function _engine_mean_state(e::ObcEngine, R::Int)
    n = e.h.n
    ObcEngineState(zeros(n, R), repeat(e.mean, 1, R), zeros(n, R), zeros(n, R), repeat(e.mean, 1, R))
end

function _engine_count!(e::ObcEngine, relevant, dropped, cls)
    e.counts[1] += relevant
    e.counts[2] += dropped
    for k in 1:3
        e.counts[2+k] += cls[k]
    end
end

# the vector z of the maps for column r (realised components)
function _engine_z!(z, h, y1, y2, y3, o_pre, r)
    n, sv = h.n, h.sv
    if h.order == 3
        _o3_z!(z, h.o3, view(y1, :, r) .+ view(y2, :, r) .+ view(y3, :, r), y1[sv, r], y2[sv, r], view(o_pre, :, r))
        return z
    end
    @inbounds for i in 1:n
        z[i] = y1[i, r] + y2[i, r]
    end
    p = n
    if h.order == 2
        ns = h.ns
        @inbounds for a in 1:ns, b in 1:ns
            z[n+(a-1)*ns+b] = y1[sv[a], r] * y1[sv[b], r]
        end
        p += ns^2
    end
    @inbounds for i in 1:n
        z[p+i] = o_pre[i, r]
    end
    z
end

_engine_nz(h) = h.order == 3 ? _o3_nz(h.o3, h.n, h.ns) : (h.order == 2 ? 2 * h.n + h.ns^2 : 2 * h.n)

# News shocks (nws, R) of the R columns of z (the maps' argument), previous totals and shocks.
function _engine_solve(e::ObcEngine{ObcHO}, Z::Matrix{Float64}, prev::AbstractMatrix, U::AbstractMatrix)
    h = e.h
    n, ns, R = h.n, h.ns, size(Z, 2)
    Q = repeat(h.qc, 1, R)
    if h.order == 3
        mul!(Q, h.G3, Z, 1.0, 1.0)
    else
        # z = (y1 + y2, kron(x1, x1), o): Q1 == Q2, so the map of the total is the map of each component
        mul!(Q, h.Q1, view(Z, 1:n, :), 1.0, 1.0)
        h.order == 2 && mul!(Q, h.Qw, view(Z, n+1:n+ns^2, :), 1.0, 1.0)
        mul!(Q, h.Qo, view(Z, size(Z, 1)-n+1:size(Z, 1), :), 1.0, 1.0)
    end
    first = h.rows[1, :]
    Q[first, :] .+= h.aC * prev .+ h.aJ * U
    w = zeros(h.nT, R)
    if _engine_cubature(h)
        for r in 1:R
            w[:, r] = ho_news_shocks(h, Q[:, r], 0)
            _engine_count!(e, h.cub.relevant_last, h.cub.dropped_last, h.cub.dropped_cls)
        end
    else
        _engine_lcp!(w, h, Q)
    end
    w
end

# the LCPs of the columns of Q: those sharing a binding set in one solve; the rest one by one, up to the integer programme
function _engine_lcp!(w::Matrix{Float64}, h::ObcHO, Q::Matrix{Float64})
    T, N, tol = h.nT, h.NR, h.tol
    need = [r for r in 1:size(Q, 2) if !all(>=(-1e-8 * max(1.0, maximum(abs, view(Q, :, r)))), view(Q, :, r))]
    isempty(need) && return w
    st = h.cub
    left = need
    if T <= 128
        m = length(need)
        Qn = Q[:, need]
        Y, ok = zeros(T, m), zeros(Bool, m)
        okv = Vector{Bool}(ok)
        _cub_group!(st, h.sys.M, st.Mscale, view(Qn, 1:T, :), T, tol, Y, okv)
        left = Int[]
        for (j, r) in enumerate(need)
            good = okv[j]
            if good && N > T && minimum(view(Qn, T+1:N, j) .+ h.Mb * view(Y, :, j)) < -tol * _lcp_scale(view(Qn, :, j))
                good = false
            end
            if good
                w[:, r] = view(Y, :, j)
                h.stats[:lcp] += 1
            else
                push!(left, r)
            end
        end
    end
    for r in left
        w[:, r] = _ho_lcp(h, Q[:, r], 0)                  # the integer programme, or the error
    end
    w
end

function _engine_solve(e::ObcEngine{ObcHORegime}, Z::Matrix{Float64}, prev::AbstractMatrix, U::AbstractMatrix)
    h = e.h
    N, T, nk, nws, R = h.N, h.T, h.nk, h.nws, size(Z, 2)
    w = zeros(nws, R)
    if _engine_cubature(h)
        for r in 1:R
            a, Ycv, A = _hor_inputs(h, view(Z, :, r), prev[:, r], U[:, r])
            w[:, r] = _hor_period(h, a, Ycv, A, 0)[1]
            _engine_count!(e, h.relevant_last, h.dropped_last, h.dropped_cls)
        end
        return w
    end
    # without cubature: the maps applied to all columns at once, then OccBin's guess-and-verify on the columns together
    nb, n = h.nb, h.n
    v = h.Gall * Z
    v .+= h.c0all
    pa, pY = zeros(nws, R), zeros(nk * N, R)
    lag = view(h.rg.alt_rows, :, 1:n) * prev .+ view(h.rg.alt_rows, :, 3n+1:3n+h.nx) * U
    @inbounds for r in 1:R
        for b in 1:nb
            for t in 1:T
                pa[(b-1)*T+t, r] = v[(b-1)*N+t, r] + h.rg.alt_rows[b, end]
            end
            pa[(b-1)*T+1, r] += lag[b, r]
        end
        for t in 1:N, j in 1:nk
            pY[(t-1)*nk+j, r] = v[(nb+j-1)*N+t, r]
        end
    end
    rel, vbs = _hor_relevant(h, pY)
    isempty(rel) && return w
    W, ok = _hor_gv_many(h, pa[:, rel], pY[:, rel], vbs)
    for (j, r) in enumerate(rel)
        if ok[j]
            w[:, r] = view(W, :, j)
        else                                               # the complete search, or the error
            a, Ycv, A = _hor_inputs(h, view(Z, :, r), prev[:, r], U[:, r])
            w[:, r] = _hor_period(h, a, Ycv, A, 0)[1]
        end
    end
    w
end

function _engine_news(e::ObcEngine, Z, prev, U)
    try
        _engine_solve(e, Z, prev, U)
    catch err
        err isa ObcError || rethrow()
        throw(ho_annotate_horizon(e.h, err, nothing, nothing, nothing))
    end
end

_engine_V0(h::ObcHO) = h.V0
_engine_V0(h::ObcHORegime) = h.rg.V0

"One period of R simulations with shocks `U` (n_exo, R): (new state, total (n, R), without the bounds (n, R))."
function _engine_step(e::ObcEngine, s::ObcEngineState, U::AbstractMatrix)
    h = e.h
    n, ns, sv, R = h.n, h.ns, h.sv, size(U, 2)
    x1, x2 = s.y1[sv, :], s.y2[sv, :]
    y3 = zeros(n, R)
    if h.order == 3
        col = zeros(n)
        for r in 1:R
            _o3_step!(col, h.o3, h.ghx, h.ghxx, h.ghxu, x1[:, r], x2[:, r], s.y3[sv, r], view(U, :, r))
            y3[:, r] = col
        end
    end
    y2 = zeros(n, R)
    if h.order >= 2
        nx = size(U, 1)
        kxx, kuu, kxu = zeros(ns^2, R), zeros(nx^2, R), zeros(ns * nx, R)
        for r in 1:R
            _kron_to!(view(kxx, :, r), view(x1, :, r), view(x1, :, r))
            _kron_to!(view(kuu, :, r), view(U, :, r), view(U, :, r))
            _kron_to!(view(kxu, :, r), view(x1, :, r), view(U, :, r))
        end
        mul!(y2, h.ghx, x2)
        mul!(y2, h.ghxx, kxx, 0.5, 1.0)
        mul!(y2, h.ghuu, kuu, 0.5, 1.0)
        mul!(y2, h.ghxu, kxu, 1.0, 1.0)
        y2 .+= h.cst2
    end
    y1 = h.ghx * x1
    mul!(y1, h.ghu, U, 1.0, 1.0)
    o_pre = h.ob.P * s.o
    Z = Matrix{Float64}(undef, _engine_nz(h), R)
    for r in 1:R
        _engine_z!(view(Z, :, r), h, y1, y2, y3, o_pre, r)
    end
    w = _engine_news(e, Z, s.prev, U)
    o = o_pre
    mul!(o, _engine_V0(h), w, 1.0, 1.0)
    base = y1 .+ y2 .+ y3
    total = base .+ o
    ObcEngineState(y1, y2, y3, o, total), total, base
end

"`shocks` (n_exo, R, periods) from `state`: (final state, total and without the bounds, both (n, R, periods), in deviations)."
function _engine_simulate(e::ObcEngine, shocks::AbstractArray{Float64,3}, state::ObcEngineState)
    n, R, P = e.h.n, size(shocks, 2), size(shocks, 3)
    total, base = zeros(n, R, P), zeros(n, R, P)
    for t in 1:P
        try
            state, tot, bas = _engine_step(e, state, shocks[:, :, t])
            total[:, :, t] = tot
            base[:, :, t] = bas
        catch err
            err isa ObcError || rethrow()
            throw(ObcError(err.status, t, err.msg * " (period $t of the simulation)", err.detail))
        end
    end
    state, total, base
end

# ------------------------------------------------------------------------------------------- fast IRFs
"Effect (periods, n) of the news shocks `w` on every variable."
_engine_news_path(h::ObcHO, w::AbstractVector, periods::Int) =
    _obc_path_full(h.sys, w, zeros(h.n), zeros(h.ob.n_exo), periods)[1:periods, :]
_engine_news_path(h::ObcHORegime, w::AbstractVector, periods::Int) =
    _wedge_path(h.ob.P, h.rg.G, h.rg.FE, zeros(h.n), w, h.T, max(periods, h.T) - 1)[1:periods, :]

# (E y3, E x2 x1', E x1 x1 x1) in the period of the shock `u` (ADDED to the random one), from the ergodic distribution of the state
function _engine_expected_third(e::ObcEngine, u::AbstractVector, y2::AbstractVector)
    h, V, m2s = e.h, e.V, e.m2s
    t, ns, nx, S, sv = h.o3, h.ns, length(u), h.Sigma, h.sv
    Ix, Is = Matrix{Float64}(I, nx, nx), Matrix{Float64}(I, ns, ns)
    uu = kron(u, u)
    y3 = h.ghxu * kron(m2s, u) .+ t.ghuuu * kron(uu, u) ./ 6 .+
         0.5 .* (t.ghuuu * kron(vec(S), u) .+ t.ghxxu * kron(vec(V), u) .+ t.ghuss * u)
    a = h.ghus * u                                                                  # E x1
    Z = y2[sv] * a'
    Z .+= (h.ghxu[sv, :] * kron(Is, reshape(u, nx, 1))) * (V * h.ghxs')
    Z .+= (h.ghuu[sv, :] * kron(reshape(u, nx, 1), Ix)) * (S * h.ghus')
    T = [a[i] * a[j] * a[k] + a[i] * V[j, k] + a[j] * V[i, k] + a[k] * V[i, j] for i in 1:ns, j in 1:ns, k in 1:ns]
    y3, Z, T
end

# T'[i,j,k] = sum F[i,a] F[j,b] F[k,c] T[a,b,c]
function _mode_products(T::Array{Float64,3}, F::Matrix{Float64})
    ns = size(F, 1)
    X = reshape(F * reshape(T, ns, ns^2), ns, ns, ns)
    Y = similar(X)
    for k in 1:ns
        @views mul!(Y[:, :, k], X[:, :, k], F')
    end
    reshape(reshape(Y, ns^2, ns) * F', ns, ns, ns)
end

"""
DynareOBC's `ExpectedReturn(Shock)`: for each column of `U` (n_exo, K), the path of the total deviation without the bounds
(periods, n, K) from the mean state with the shock in the first period, and the news shocks (nws, K) that solve the bounds
problem along it.
"""
function _engine_expected(e::ObcEngine, U::Matrix{Float64}, periods::Int)
    h = e.h
    n, ns, sv, K, nx = h.n, h.ns, h.sv, size(U, 2), size(U, 1)
    y1 = h.ghu * U
    y2 = repeat(e.mean, 1, K)
    y3 = zeros(n, K)
    W = [zeros(ns, ns) for _ in 1:K]
    Zm = [zeros(ns, ns) for _ in 1:K]
    Tm = [zeros(ns, ns, ns) for _ in 1:K]
    if h.order >= 2
        for k in 1:K
            u = U[:, k]
            y2[:, k] .+= 0.5 .* (h.ghuu * kron(u, u))
            a = h.ghus * u
            W[k] = e.V .+ a * a'
        end
    end
    if h.order == 3
        for k in 1:K
            y3[:, k], Zm[k], Tm[k] = _engine_expected_third(e, U[:, k], y2[:, k])
        end
    end
    o_pre = zeros(n, K)
    Z = Matrix{Float64}(undef, _engine_nz(h), K)
    for k in 1:K
        if h.order == 3
            _o3_z_moments!(view(Z, :, k), h.o3, y1[:, k] .+ y2[:, k] .+ y3[:, k], y1[sv, k], W[k], Zm[k], Tm[k], view(o_pre, :, k))
        else
            _engine_z!(view(Z, :, k), h, y1, y2, y3, o_pre, k)
            if h.order == 2
                for a in 1:ns, b in 1:ns
                    Z[n+(a-1)*ns+b, k] = W[k][a, b]
                end
            end
        end
    end
    w = _engine_news(e, Z, repeat(e.mean, 1, K), U)
    path = zeros(periods, n, K)
    F, SigS, c2 = h.ghxs, h.SigS, h.c2
    for k in 1:K
        m1, m2, m3 = y1[:, k], y2[:, k], y3[:, k]
        Wk, Zk, Tk = W[k], Zm[k], Tm[k]
        for t in 1:periods
            if t > 1
                if h.order == 3
                    t3 = h.o3
                    s1 = m1[sv]
                    Fs = F * s1
                    m3 = h.ghx * m3[sv] .+ h.ghxx * vec(Zk) .+ t3.ghxxx * vec(Tk) ./ 6 .+ t3.M1 * s1
                    # state i: ghxx on x_a x_b and x_c -> (i, c); ghxu on s1_a and u_e -> (i, e)
                    Xc = (0.5 .* (h.ghxx[sv, :] * reshape(Tk, ns^2, ns))) * F'
                    B = h.ghxu[sv, :] * kron(reshape(s1, ns, 1), Matrix{Float64}(I, nx, nx))
                    Zk = F * Zk * F' .+ Xc .+ B * h.Sigma * h.ghus' .+ c2[sv] * Fs'
                    Tk = _mode_products(Tk, F)
                    for kk in 1:ns, j in 1:ns, i in 1:ns
                        Tk[i, j, kk] += Fs[i] * SigS[j, kk] + Fs[j] * SigS[i, kk] + Fs[kk] * SigS[i, j]
                    end
                end
                if h.order >= 2
                    m2 = h.ghx * m2[sv] .+ 0.5 .* (h.ghxx * vec(Wk)) .+ c2
                    Wk = F * Wk * F' .+ SigS
                end
                m1 = h.ghx * m1[sv]
            end
            @views path[t, :, k] .= m1 .+ m2 .+ m3
        end
    end
    path, w
end

"The whole-run rule of the cubature drops on all the solves of one computation."
function _engine_check_drops(e::ObcEngine)
    rel, dropped, a, b, c = e.counts
    rel == 0 && return
    h = e.h
    st = h isa ObcHO ? h.cub : h
    lim = cubature_run_limit(rel, st.tolerance, st.undecided_tolerance, st.undecided_min_points)
    b + c > lim && throw(ObcError(:not_converged, 0, "$(b + c) of the $rel relevant cubature points of this computation had to be dropped " *
                                  "(horizon too short: $b, undecided: $c), above the limit of $(round(lim; digits=1)) " *
                                  "(obc_cubature_undecided_tolerance = $(st.undecided_tolerance)); see $CUBATURE_FAILURES_PAGE"))
    dropped > 0 && @warn "cubature: $dropped of $rel relevant points dropped (proven without a solution: $a, horizon too short: $b, undecided: $c)"
    nothing
end

# ---------------------------------------------------------------------------------------------- building
# the `_SimulateOptions` of the obc_* keywords, with the refusals of the DynareOBC IRFs
function _engine_options(ob::Occbin, kw)
    o = _SimulateOptions()
    for (k, v) in pairs(kw)
        (hasfield(_SimulateOptions, k) && (startswith(String(k), "obc_") || k in (:check_ahead_periods, :maxit))) ||
            throw(ArgumentError("obc_irf='fast', 'mean' or 'median' does not take $k: these are options of OccBin's own solver"))
        setfield!(o, k, convert(fieldtype(_SimulateOptions, k), v))
    end
    method, selection = _obc_canonical(_obc_method(o.obc_method), _obc_selection(o.obc_selection))
    method == :news || throw(ArgumentError("obc_irf='fast', 'mean' and 'median' are DynareOBC's definitions and need obc_method='news' " *
                                           "(got obc_method=$(o.obc_method))"))
    selection == :occbin || throw(ArgumentError("obc_selection=$selection is not implemented for obc_irf='fast', 'mean' or 'median'"))
    formulation = _obc_formulation(o.obc_formulation)
    formulation in (:auto, :lcp, :regime) ||
        throw(ArgumentError("obc_irf='fast', 'mean' and 'median' take obc_formulation 'auto', 'lcp' or 'regime' (got $formulation)"))
    o, formulation
end

"""
    obc_irf_engine(ob; obc_kw...) -> ObcEngine

The solver behind `irf_occbin(ob; obc_irf = "fast" | "mean" | "median")` for the given `obc_*` keywords (the same cached
`ObcHO` / `ObcHORegime` as `simulate`). Call it, and use the result, inside `_with_milp_limit`.
"""
function obc_irf_engine(ob::Occbin; kw...)
    o, formulation = _engine_options(ob, kw)
    form, note = _resolve_formulation(ob, formulation)
    isempty(note) || info_once(ob.model, note)
    order = _obc_order(o.obc_order)
    linearisation, pruning = _obc_linearisation(o.obc_linearisation), _obc_pruning(o.obc_pruning)
    ro = _cub_rule_options(o.obc_cubature_failure_tolerance, o.obc_cubature_undecided_tolerance, o.obc_cubature_undecided_period_tolerance,
                           o.obc_cubature_undecided_min_points, o.obc_cubature_undecided_run_start)
    ro.tolerance > 0 && !o.obc_cubature && throw(ArgumentError("obc_cubature_failure_tolerance > 0 needs obc_cubature = true"))
    ca = o.obc_check_ahead !== nothing ? _obc_int_option(o.obc_check_ahead, "obc_check_ahead"; min=0) :
         (o.check_ahead_periods != 200 ? o.check_ahead_periods : 40)
    h = _ho_cached_solver(ob; formulation=form, horizon=_obc_horizon(o.obc_horizon), check=Int(min(ca, o.max_check_ahead_periods)),
                          order=order, cubature=o.obc_cubature,
                          periods_of_uncertainty=_obc_int_option(o.obc_periods_of_uncertainty, "obc_periods_of_uncertainty"),
                          qmc_level=_obc_int_option(o.obc_qmc_level, "obc_qmc_level"; min=0), regions=_obc_regions(o.obc_cubature_regions),
                          tol=o.obc_tol, m_diagnostic=_obc_mdiag(o.obc_m_diagnostic),
                          milp_time_limit=o.obc_cubature_milp_time_limit === nothing ? nothing :
                              _obc_float_option(o.obc_cubature_milp_time_limit, "obc_cubature_milp_time_limit"; lo=0.0),
                          failure_tolerance=ro.tolerance, undecided_tolerance=ro.undecided_tolerance,
                          undecided_min_points=ro.undecided_min_points,
                          undecided_period_tolerance=o.obc_cubature_undecided_period_tolerance === nothing ? nothing : ro.undecided_period_tolerance,
                          undecided_run_start=ro.undecided_run_start, linearisation=linearisation, pruning=pruning)
    ObcEngine(h)
end

# run `f` with the integer-programme limit of `obc_milp_time_limit` (as `simulate`)
function _with_milp_limit(f, x)
    lim = _obc_time_limit(x)
    lim === nothing && return f()
    old = REGIME_MILP_TIME_LIMIT[]
    REGIME_MILP_TIME_LIMIT[] = lim
    try
        return f()
    finally
        REGIME_MILP_TIME_LIMIT[] = old
    end
end

# ---------------------------------------------------------------------------------------------------- IRFs
_obc_mean(v) = sum(v) / length(v)
_obc_colstd(a) = [(x = view(a, :, j); mu = _obc_mean(x); sqrt(sum(abs2, x .- mu) / (length(x) - 1))) for j in axes(a, 2)]

# DynareOBC's covariance root (MATLAB spsqrtm)
function _obc_sym_root(S::AbstractMatrix)
    d, V = eigen(Symmetric(Matrix(S)))
    (V .* sqrt.(max.(d, 0.0))') * V'
end

"Draws (n_exo, R, periods) as DynareOBC: symmetric square root of the covariance of the shocks with positive variance."
function _obc_draw_shocks(Sigma::AbstractMatrix, R::Int, periods::Int, rng)
    pos = findall(!=(0), diag(Sigma))
    out = zeros(size(Sigma, 1), R, periods)
    L = _obc_sym_root(Sigma[pos, pos])
    for r in 1:R, t in 1:periods
        out[pos, r, t] = L * randn(rng, length(pos))
    end
    out
end

"""
DynareOBC's fast, mean or median IRFs: `Dict((shock, sign) => (piecewise, linear))` of `(periods, n_endo)` deviations from the
centre, and `Dict((shock, sign) => offset)`, the centre in levels (zeros with `obc_irf_around_zero`). `shocks`: the draws
`(replications, drop + periods, n_exo)` of `mean` / `median`.
"""
function _obc_averaged_irfs(ob::Occbin, s, names::Vector{String}, signs::Vector{String}, periods::Int, shocks, kw)
    m = ob.model
    idx = [_exo_index(m, nm) for nm in names]
    periods >= 1 || throw(ArgumentError("periods must be at least 1"))
    milp = get(kw, :obc_milp_time_limit, nothing)
    _with_milp_limit(milp) do
        eng = obc_irf_engine(ob; kw...)
        h, n = eng.h, ob.n
        h isa ObcHORegime && (h.root_milp_time_limit = REGIME_MILP_TIME_LIMIT[])
        foreach(k -> h.stats[k] = 0, keys(h.stats))
        cs = _obc_sym_root(Matrix(m.Sigma_e) + 1e-14 * I)                          # DynareOBC: ShockScale sqrtm(Sigma_e + 1e-14 I)(:, i)
        keys_ = [(nm, sign) for sign in signs for nm in names]
        K = length(keys_)
        E = zeros(ob.n_exo, K)
        for (i, (sign, j)) in enumerate((sign, j) for sign in signs for j in idx)
            E[:, i] = (occursin("pos", sign) ? s.shock_scale : -s.shock_scale) .* view(cs, :, j)
        end
        out = Dict{Tuple{String,String},NamedTuple{(:piecewise, :linear),Tuple{Matrix{Float64},Matrix{Float64}}}}()
        if s.method == :fast
            shocks === nothing || throw(ArgumentError("obc_irf='fast' draws no shocks: obc_irf_shocks applies to 'mean' and 'median' only"))
            path, w = _engine_expected(eng, E, periods)
            base_news = zeros(periods, n)
            if _engine_cubature(h)                        # DynareOBC corrects for the base path with cubature only
                _, w0 = _engine_expected(eng, zeros(ob.n_exo, 1), 1)
                base_news = _engine_news_path(h, w0[:, 1], periods)
            end
            offset = h.ys .+ eng.mean
            for (i, key) in enumerate(keys_)
                nobound = path[:, :, i] .- eng.mean'
                out[key] = (piecewise=nobound .+ _engine_news_path(h, w[:, i], periods) .- base_news, linear=nobound)
            end
        else
            drop = s.drop
            local S::Array{Float64,3}
            if shocks === nothing
                Rn = s.replications
                # one replication: no future shocks (DynareOBC)
                S = Rn > 1 ? _obc_draw_shocks(m.Sigma_e, Rn, drop + periods, Xoshiro(s.seed)) : zeros(ob.n_exo, 1, drop + periods)
            else
                (ndims(shocks) == 3 && size(shocks, 2) == drop + periods && size(shocks, 3) == ob.n_exo) ||
                    throw(ArgumentError("obc_irf_shocks must have shape (replications, obc_irf_drop + periods = $(drop + periods), " *
                                        "$(ob.n_exo)); got $(size(shocks))"))
                S = permutedims(Float64.(shocks), (3, 1, 2))
                Rn = size(shocks, 1)
            end
            state = _engine_mean_state(eng, Rn)
            drop > 0 && (state = _engine_simulate(eng, S[:, :, 1:drop], state)[1])
            later = S[:, :, drop+1:end]
            _, total0, base0 = _engine_simulate(eng, later, state)
            hit = repeat(later, 1, K, 1)                                             # all shocks side by side
            for i in 1:K, r in 1:Rn
                @views hit[:, (i-1)*Rn+r, 1] .+= E[:, i]
            end
            tiled = ObcEngineState(repeat(state.y1, 1, K), repeat(state.y2, 1, K), repeat(state.y3, 1, K),
                                   repeat(state.o, 1, K), repeat(state.prev, 1, K))
            _, total1, base1 = _engine_simulate(eng, hit, tiled)
            stat = s.method == :median ? _obc_median : _obc_mean
            offset = h.ys .+ [stat(vec(total0[v, :, :])) for v in 1:n]
            over(a, b, sl) = [stat([a[v, sl[r], t] - b[v, r, t] for r in 1:Rn]) for t in 1:periods, v in 1:n]
            for (i, key) in enumerate(keys_)
                sl = (i-1)*Rn+1:i*Rn
                out[key] = (piecewise=over(total1, total0, sl), linear=over(base1, base0, sl))
            end
        end
        _engine_check_drops(eng)
        s.around_zero && (offset = zeros(n))
        out, Dict(key => copy(offset) for key in keys_)
    end
end

# ---------------------------------------------------------------------------------------------------- moments
"""
    obc_simulated_moments(y; drop=100) -> NamedTuple

DynareOBC's `DispMoments` (Dynare 4.5's `disp_moments`) of a simulation `y` (periods, variables) in levels: the first `drop`
periods are discarded; non-finite values are ignored in the means. `mean`, `var` (covariance matrix, divisor T), `std`,
`variance`, `skewness`, `kurtosis` (EXCESS kurtosis), `corr`, `autocorr` (5 matrices; entry i is corr(y_t, y_{t-i}) with the
sample standard deviations of the two overlapping subsamples), `nobs`.
"""
function obc_simulated_moments(y::AbstractMatrix; drop=100)
    drop = _obc_int_option(drop, "obc_moments_drop"; min=0)
    Y = Matrix{Float64}(y)[min(drop, size(y, 1))+1:end, :]
    T, nv = size(Y)
    ar = OBC_IRF_AR
    T < ar + 2 && throw(ArgumentError("obc_moments: $T periods remain after obc_moments_drop = $drop; at least $(ar + 2) are needed"))
    nm(x) = (s = 0.0; k = 0; for v in x
                 isfinite(v) && (s += v; k += 1)
             end; s / k)
    mu = [nm(view(Y, :, j)) for j in 1:nv]
    d = Y .- mu'
    s2 = [nm(view(d, :, j) .^ 2) for j in 1:nv]
    sd = sqrt.(s2)
    cov_ = [nm(view(d, :, i) .* view(d, :, j)) for i in 1:nv, j in 1:nv]
    ac = map(1:ar) do i
        a, b = d[ar+1:end, :], d[ar-i+1:T-i, :]
        (a' * b) ./ ((T - ar) .* (_obc_colstd(a) * _obc_colstd(b)'))
    end
    (mean=mu, var=cov_, std=sd, variance=s2, skewness=[nm(view(d, :, j) .^ 3) / s2[j]^1.5 for j in 1:nv],
     kurtosis=[nm(view(d, :, j) .^ 4) / (s2[j] * s2[j]) - 3 for j in 1:nv], corr=cov_ ./ (sd * sd'), autocorr=ac, nobs=T)
end

# share of the periods after `drop` in which each constraint is in its alternative regime (the current period of each solution)
_obc_binding_share(history, k::Int, drop::Int) =
    [count(per -> !isempty(per[j][1]) && per[j][1][1] != 0, history[drop+1:end]) / (length(history) - drop) for j in 1:k]

# `simulate(...; obc_moments = true)`: check the request before simulating, then attach the moments
function _simulate_with_moments(ob::Occbin, shocks_in::AbstractMatrix, o::_SimulateOptions)
    drop = _obc_int_option(o.obc_moments_drop, "obc_moments_drop"; min=0)
    S = size(shocks_in, 1)
    o.periods > S && throw(ArgumentError("obc_moments needs shocks in every simulated period: $S rows of shocks for $(o.periods) periods " *
                                         "(the periods after the last shock follow a perfect-foresight path, which has no moments)"))
    S - drop < OBC_IRF_AR + 2 && throw(ArgumentError("obc_moments: $S periods of shocks leave too few after obc_moments_drop = $drop"))
    res = _simulate_time_limited(ob, shocks_in, o)
    mom = merge(obc_simulated_moments(res.piecewise; drop=drop), (binding_share=_obc_binding_share(res.regime_history, ob.k, drop), drop=drop))
    OccbinResult(res.piecewise, res.linear, res.shocks, res.regime_history, res.ys, res.iterations, res.exo_pos, res.periodic,
                 res.diagnostics, res.endo_names, res.exo_names, res.ss, res.news, mom)
end

# ------------------------------------------------------------------------------------------- occbin_solver
"""
DynareOBC's simulated moments and averaged IRFs after `occbin_solver`, when the mod file asks for them
(`options_.occbin.obc_moments` / `obc_irf`): `oo_.occbin.moments` and `oo_.occbin.irfs` (with `irfs_without_bounds` and
`irfs_offsets`). Nothing that `stoch_simul` stores is touched.
"""
function _obc_occbin_solver_extras!(occ::MStruct, ob::Occbin, res::OccbinResult, opts::AbstractDict)
    m = ob.model
    moments, method = get(opts, :obc_moments, false), get(opts, :obc_irf, :occbin)
    unused = sort([String(k) for k in keys(opts) if (startswith(String(k), "obc_moments_") && !moments) ||
                                                    (startswith(String(k), "obc_irf_") && method == :occbin)])
    isempty(unused) || throw(ModelError("occbin_solver: options_.occbin.$(unused[1]) has no effect without " *
                                        "options_.occbin.$(startswith(unused[1], "obc_moments") ? "obc_moments" : "obc_irf")"))
    if moments
        mres = res
        nper = get(opts, :obc_moments_periods, 0)
        if nper > 0                                        # a separate stochastic simulation, as stoch_simul(periods=)
            S = _obc_draw_shocks(m.Sigma_e, 1, nper, Xoshiro(get(opts, :obc_irf_seed, 0)))
            kw = merge(Dict{Symbol,Any}(pairs(mod_options(ob))),
                       Dict{Symbol,Any}(:periods => nper, :obc_moments => true, :obc_moments_drop => get(opts, :obc_moments_drop, 100),
                                        :exo_pos => collect(1:ob.n_exo)))
            mres = simulate(ob, permutedims(S[:, 1, :]); kw...)
        end
        mo = mres.moments
        mo === nothing && throw(ModelError("occbin_solver: obc_moments: no moments were computed"))
        st = MStruct()
        st.mean, st.std, st.variance = _col(mo.mean), _col(mo.std), _col(mo.variance)
        st.skewness, st.kurtosis, st.binding_share = _col(mo.skewness), _col(mo.kurtosis), _col(mo.binding_share)
        st.var, st.corr = mo.var, mo.corr
        st.autocorr = Cell(Any[a for a in mo.autocorr], (1, length(mo.autocorr)))
        st.nobs, st.drop = Float64(mo.nobs), Float64(mo.drop)
        occ.moments = st
    end
    if method != :occbin
        sim = _obc_mod_options(m)
        irfs, offsets = _obc_averaged_irfs(ob, _obc_irf_settings(opts), String.(m.exo_names), ["pos"],
                                           get(opts, :obc_irf_periods, 40), nothing, sim)
        a, b, c = MStruct(), MStruct(), MStruct()
        for exo in m.exo_names
            r, off = irfs[(String(exo), "pos")], offsets[(String(exo), "pos")]
            for (j, v) in enumerate(m.endo_names)
                key = string(v, "_", exo)
                a[key] = permutedims(r.piecewise[:, j])
                b[key] = permutedims(r.linear[:, j])
                c[key] = off[j]
            end
        end
        occ.irfs, occ.irfs_without_bounds, occ.irfs_offsets = a, b, c
    end
    occ
end
