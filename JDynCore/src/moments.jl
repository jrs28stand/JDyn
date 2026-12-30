# Moments of a solved model at first order, with Dynare's definitions and defaults (port of the
# first-order parts of pydyn/moments.py, after Dynare's th_autocovariances.m, lyapunov_symm.m,
# compute_variance_decomposition.m, conditional_variance_decomposition.m and disp_moments.m).
#
# Conventions (as Dynare): shocks with a non-diagonal Sigma_e are orthogonalised with the lower Cholesky
# factor in declaration order; gamma_y[1] is the variance matrix, gamma_y[1+i] the autocorrelation of
# order i (entry (a, b) is corr(y_a,t, y_b,t-i)), gamma_y[ar+2] the variance decomposition (fractions).

"""
    lyapunov_symm(a, b; qz_criterium) -> (x, u)

Solve `x = a x a' + b` as Dynare's `lyapunov_symm.m` (Schur method). Eigenvalues of `a` with modulus above
`2 - qz_criterium` are projected out; `u` holds the Schur vectors of the removed roots.
"""
function lyapunov_symm(a::AbstractMatrix, b::AbstractMatrix; qz_criterium=QZ_CRITERIUM, complex_threshold=1e-15)
    n0 = size(a, 1)
    n0 == 0 && return zeros(0, 0), zeros(0, 0)
    n0 == 1 && return b ./ (1.0 .- a .* a), zeros(1, 0)
    if octave_exact() && eltype(a) == Float64 && eltype(b) == Float64
        return lyapunov_symm_octave_xu(Matrix{Float64}(a), Matrix{Float64}(b); qz_criterium=qz_criterium, lyapunov_complex_threshold=complex_threshold)
    end
    thr = 2.0 - qz_criterium
    F = schur(Matrix{Float64}(a))
    sel = abs.(F.values) .> thr
    ordschur!(F, sel)
    k = count(sel)
    n = n0 - k
    U = F.Z
    u = U[:, 1:k]
    n == 0 && return zeros(n0, n0), u
    T = F.T[k+1:end, k+1:end]
    U2 = U[:, k+1:end]
    B = U2' * b * U2
    U2 * _lyap_schur(T, B, complex_threshold) * U2', u
end

"""
The columns `i` and `i-1` of the solution of `_lyap_schur` for a complex pair of eigenvalues: `X - T_i X S' = C` with the 2 x 2 block `S`. With `S' w = l w` the column `X w` solves a
shifted Hessenberg system, and its conjugate belongs to the other eigenvalue. False (nothing done) where the two eigenvectors are nearly parallel.
"""
function _lyap_pair!(x::Matrix{Float64}, y::Vector{ComplexF64}, T::Matrix{Float64}, B::Matrix{Float64}, c::Vector{Float64}, c1::Vector{Float64}, i::Int)
    a, b, d, e = T[i, i], T[i, i-1], T[i-1, i], T[i-1, i-1]                              # S = [a b; d e]
    disc = ((a - e) / 2)^2 + b * d
    disc < 0 || return false
    im_ = sqrt(-disc)
    l = complex((a + e) / 2, im_)
    # S' w = l w: a w1 + d w2 = l w1; scaled so that the larger element is one
    w1, w2 = abs(d) >= abs(b) ? (complex(d), l - a) : (l - e, complex(b))
    s = max(abs(w1), abs(w2)); w1 /= s; w2 /= s
    det_ = w1 * conj(w2) - conj(w1) * w2                                                 # of [w conj(w)]: small where they are nearly parallel
    abs(det_) > 1e-3 && abs(l) > 1e-8 || return false
    z = view(y, 1:i)
    @inbounds for r in 1:i; z[r] = -((B[r, i] + c[r]) * w1 + (B[r, i-1] + c1[r]) * w2) / l; end
    ldiv!(UpperHessenberg(view(T, 1:i, 1:i)), z; shift=-1 / l)                           # (T - I/l) z = -C w / l
    @inbounds for r in 1:i                                                               # X = [z conj(z)] inv([w conj(w)])
        x[r, i] = real((z[r] * conj(w2) - conj(z[r]) * w2) / det_)
        x[r, i-1] = real((conj(z[r]) * w1 - z[r] * conj(w1)) / det_)
    end
    true
end

"""
x = T x T' + B for a quasi-triangular T (lyapunov_symm.m, `method 1`), column by column from the last. The system of a real eigenvalue l is
(I - l T_i) z = b: a shifted Hessenberg matrix, solved by rotations in order i^2, where Dynare factorises a full matrix (a user's proposal of
30 December 2026). A complex pair: `_lyap_pair!`. The right-hand sides are three products on views, without copies.
"""
function _lyap_schur(T::Matrix{Float64}, B::Matrix{Float64}, complex_threshold)
    n = size(T, 1)
    x = zeros(n, n)
    g, h, c, c1, y = zeros(n), zeros(n), zeros(n), zeros(n), zeros(ComplexF64, n)
    # out[1:i] = T[1:i,:] * (x[:,i+1:n] * T[row,i+1:n]) + sum of w * T[1:i,i+1:n] * x[i+1:n,col]
    function rhs!(out, i, row, terms...)
        t = i+1:n
        @views mul!(g, x[:, t], T[row, t])
        @views mul!(out[1:i], T[1:i, :], g)
        for (w, col) in terms
            @views mul!(out[1:i], T[1:i, t], x[t, col], w, 1.0)
        end
        out
    end
    i = n
    while i >= 1
        if i == 1 || abs(T[i, i-1]) < complex_threshold
            i == n ? fill!(c, 0.0) : rhs!(c, i, i, (T[i, i], i))
            l = T[i, i]
            @views z = h[1:i]
            @views z .= B[1:i, i] .+ c[1:i]
            if i == 1
                z[1] /= 1.0 - l * l
            elseif l != 0
                z ./= -l
                @views ldiv!(UpperHessenberg(T[1:i, 1:i]), z; shift=-1 / l)          # (T - I/l) z = -b/l
            end
            @views x[1:i, i] .= z
            @views x[i, 1:i-1] .= x[1:i-1, i]
            i -= 1
        else
            if i == n
                fill!(c, 0.0); fill!(c1, 0.0)
            else
                rhs!(c, i, i, (T[i, i], i), (T[i, i-1], i - 1))
                rhs!(c1, i, i - 1, (T[i-1, i-1], i - 1), (T[i-1, i], i))
            end
            if _lyap_pair!(x, y, T, B, c, c1, i)
                @views x[i, 1:i-1] .= x[1:i-1, i]
                @views x[i-1, 1:i-2] .= x[1:i-2, i-1]
                i -= 2
                continue
            end
            q = zeros(2i, 2i)                                    # a block close to two equal real eigenvalues: the full system
            Ti = T[1:i, 1:i]
            @views q[1:i, 1:i] .= .-Ti .* T[i, i]
            @views q[1:i, i+1:2i] .= .-Ti .* T[i, i-1]
            @views q[i+1:2i, 1:i] .= .-Ti .* T[i-1, i]
            @views q[i+1:2i, i+1:2i] .= .-Ti .* T[i-1, i-1]
            for r in 1:2i; q[r, r] += 1.0; end
            z = q \ vcat(B[1:i, i] .+ @view(c[1:i]), B[1:i, i-1] .+ @view(c1[1:i]))
            @views x[1:i, i] .= z[1:i]
            @views x[1:i, i-1] .= z[i+1:2i]
            @views x[i, 1:i-1] .= x[1:i-1, i]
            @views x[i-1, 1:i-2] .= x[1:i-2, i-1]
            i -= 2
        end
    end
    x
end

"""
chol(S), the upper factor. Octave's (the reference LAPACK, `ochol`) decides on a matrix that is singular up to rounding (`corr e, u = 1`): it may
pass where OpenBLAS's stops.
"""
function _octave_chol_u(S::AbstractMatrix)
    octave_exact() && return ochol(Matrix{Float64}(S))
    F = cholesky(Symmetric(Matrix{Float64}(S)); check=false)
    issuccess(F) ? Matrix(F.U) : ochol(Matrix{Float64}(S))
end

"""
Lower Cholesky factor that ignores zero-variance shocks (get_lower_cholesky_covariance.m). `chol(S, 'lower')` reads the LOWER triangle, which
differs from the upper one in the last bit when S was built as sd*corr*sd (set_shocks_param.m); in Octave mode it is the reference dpotrf 'L'.
"""
function get_lower_cholesky_covariance(S::AbstractMatrix; add_tiny=1e-14)
    nz = findall(!=(0), sqrt.(diag(S)))
    out = zeros(size(S))
    sub = Matrix{Float64}(S[nz, nz])
    L = _chol_lower(sub)
    L === nothing && (L = _chol_lower(sub + add_tiny * I))
    L === nothing && throw(PosDefException(1))
    out[nz, nz] .= L
    out
end

# nothing when the matrix is not positive definite
function _chol_lower(A::Matrix{Float64})
    if octave_exact() && ref_available()
        L, info = _rpotrf(A, 'L')
        return info == 0 ? Matrix(LowerTriangular(L)) : nothing
    end
    C = cholesky(Symmetric(A, :L); check=false)
    issuccess(C) ? Matrix(C.L) : nothing
end

# ------------------------------------------------------------------------------------ filters
"""
Dynare's sample_hp_filter.m: returns (trend, cycle) for a (T, n) array. The pentadiagonal system is sparse, as in Dynare (series of millions of
observations are ordinary input); in Octave mode it is solved by the banded Cholesky factorisation that Octave's `D\\y` chooses, otherwise by the
same factorisation (as L D L') written out for five diagonals.
"""
function hp_filter(y::AbstractMatrix, lamb=1600.0)
    T = size(y, 1); s = Float64(lamb)
    if T < 5                                                     # the end corrections overlap: written out as sample_hp_filter.m assigns them
        D = zeros(T, T)
        for t in 1:T, (k, v) in ((-2, s), (-1, -4s), (0, 1 + 6s), (1, -4s), (2, s)); 1 <= t + k <= T && (D[t, t+k] = v); end
        T >= 2 || throw(ArgumentError("sample_hp_filter: the series has $T observation"))
        D[1, 1] = 1 + s; D[T, T] = D[1, 1]
        D[1, 2] = -2s; D[2, 1] = D[1, 2]; D[T-1, T] = D[1, 2]; D[T, T-1] = D[1, 2]
        D[2, 2] = 1 + 5s; D[T-1, T-1] = D[2, 2]
        trend = D \ y
        return trend, y - trend
    end
    d0 = fill(1 + 6s, T); d0[1] = d0[T] = 1 + s; d0[2] = d0[T-1] = 1 + 5s
    d1 = fill(-4s, T - 1); d1[1] = d1[T-1] = -2s
    if octave_exact() && eltype(y) == Float64
        trend = T >= 100 && 0 < s < Inf ? _penta_band_solve(d0, d1, s, Matrix{Float64}(y)) : nothing
        trend === nothing && (trend = osparse_mldivide(spdiagm(-2 => fill(s, T - 2), -1 => d1, 0 => d0, 1 => d1, 2 => fill(s, T - 2)), y))
    else
        trend = _penta_solve!(d0, d1, s, Matrix{Float64}(y))
    end
    trend isa AbstractMatrix || (trend = reshape(trend, T, :))
    trend, y - trend
end

"""
Solves A x = y in place for the symmetric positive definite A with diagonal `d`, first off-diagonal `e` and a constant second off-diagonal `s`:
A = L D L', L with ones on its diagonal. `d` and `e` are overwritten by D and L's first off-diagonal.
"""
function _penta_solve!(d::Vector{Float64}, e::Vector{Float64}, s::Float64, y::Matrix{Float64})
    T = length(d)
    @inbounds for i in 1:T                                       # L[i+2, i] = s / d[i]
        i > 1 && (d[i] -= e[i-1]^2 * d[i-1])
        i > 2 && (d[i] -= s * (s / d[i-2]))
        i < T && (e[i] = (e[i] - (i > 1 ? e[i-1] * s : 0.0)) / d[i])
    end
    @inbounds for j in axes(y, 2)
        for i in 2:T
            y[i, j] -= e[i-1] * y[i-1, j] + (i > 2 ? s / d[i-2] * y[i-2, j] : 0.0)
        end
        for i in T:-1:1
            y[i, j] /= d[i]
            i < T && (y[i, j] -= e[i] * y[i+1, j])
            i < T - 1 && (y[i, j] -= s / d[i] * y[i+2, j])
        end
    end
    y
end

"Dynare's one_sided_hp_filter.m (Kalman filter of the local linear trend), default initialisation, or the initial states `x0` (2 x n)."
function one_sided_hp_filter(y::AbstractMatrix, lamb=1600.0, x0=nothing)
    T, n = size(y)
    Y = Matrix{Float64}(y)
    # F = [2 -1; 1 0], H = [1 0], Q = [1/lambda 0; 0 0], R = 1; the gains are the same for every series
    k1, k2 = zeros(T), zeros(T)
    q = 1 / Float64(lamb)
    p11, p21, p12, p22 = 1e5, 0.0, 0.0, 1e5
    @inbounds for j in 1:T
        S = p11 + 1.0
        a = (2.0 * p11 + -1.0 * p21) / S
        b = p11 / S
        k1[j], k2[j] = a, b
        t11, t21, t12, t22 = 2.0 - a, 1.0 - b, -1.0, 0.0                            # Tm = F - K*H
        m11, m21 = t11 * p11 + t12 * p21, t21 * p11 + t22 * p21                      # Tm*P
        m12, m22 = t11 * p12 + t12 * p22, t21 * p12 + t22 * p22
        p11 = (m11 * t11 + m12 * t12) + q + a * a                                   # (Tm*P)*Tm' + Q + R*(K*K')
        p21 = (m21 * t11 + m22 * t12) + b * a
        p12 = (m11 * t21 + m12 * t22) + a * b
        p22 = (m21 * t21 + m22 * t22) + b * b
    end
    trend = zeros(T, n)
    @inbounds for k in 1:n
        x1, x2 = x0 === nothing ? (2 * Y[1, k] - Y[2, k], 3 * Y[1, k] - 2 * Y[2, k]) : (x0[1, k], x0[2, k])
        for j in 1:T
            e = Y[j, k] - x1
            x1, x2 = (2.0 * x1 + -1.0 * x2) + k1[j] * e, x1 + k2[j] * e
            trend[j, k] = x2
        end
    end
    trend, Y - trend
end

"Baxter-King filter as dseries' baxter_king_filter: returns the T - 2K filtered rows."
function baxter_king_filter(y::AbstractMatrix, high=6, low=32, K=12)
    hf, lf = 2pi / high, 2pi / low
    w = zeros(K + 1)
    s = 0.0
    for j in 1:K
        w[j+1] = (_gsin(j * hf) - _gsin(j * lf)) / (j * pi)
        s += w[j+1]
    end
    w[1] = (hf - lf) / pi
    target = low > 1000 ? 1.0 : 0.0
    w .+= (target - (w[1] + 2 * s)) / (2K + 1)
    w = vcat(reverse(w[2:end]), w)
    T = size(y, 1)
    Y = Matrix{Float64}(y)
    out = zeros(max(T - 2K, 0), size(Y, 2))
    # weights'*data(t-K:t+K,:): the products are added in the order of the weights, as dgemv does
    @inbounds for c in axes(Y, 2), k in 1:2K+1
        v = w[k]
        for t in axes(out, 1); out[t, c] += v * Y[t+k-1, c]; end
    end
    out
end

"""
Square root of variances: a negative variance (a root inside the QZ criterion but outside the unit circle makes the
Lyapunov solution indefinite; MATLAB would continue with complex numbers) gives NaN and one warning.
"""
function _sqrt_nan(v::AbstractVector)
    any(<(0), v) && @warn "negative variance in the theoretical moments (a root of the model lies outside the unit circle but inside qz_criterium): standard deviations and correlations of those variables are NaN"
    [x >= 0 || isnan(x) ? sqrt(x) : NaN for x in v]
end

# ------------------------------------------------------------------------------------ options
const _MOM_DEFAULTS = Dict{String,Any}("order" => 1, "ar" => 5, "hp_filter" => 0, "one_sided_hp_filter" => 0,
    "bandpass" => false, "passband" => (6, 32), "bandpass_K" => 12, "filtered_theoretical_moments_grid" => 512,
    "nodecomposition" => false, "nocorr" => false, "pruning" => false, "periods" => 0, "drop" => 100,
    "conditional_variance_decomposition" => Int[], "contemporaneous_correlation" => false,
    "qz_criterium" => QZ_CRITERIUM, "schur_vec_tol" => 1e-11, "lyapunov_complex_threshold" => 1e-15,
    "lyapunov_doubling_tol" => 1e-16,
    "add_tiny_number_to_cholesky" => 1e-14)
const _MOM_FROM_MOD = Dict("bandpass.indicator" => "bandpass", "bandpass.passband" => "passband", "bandpass.K" => "bandpass_K")

"Dynare defaults, then the stoch_simul options of the .mod file, then `overrides`."
function _mom_options(m, overrides)
    o = copy(_MOM_DEFAULTS)
    if m !== nothing
        o["qz_criterium"] = qz_criterium(m)          # also from check / estimation / options_.qz_criterium
        for (k, v) in get(m.options, "stoch_simul", Dict{String,Any}())
            k = get(_MOM_FROM_MOD, k, k)
            haskey(o, k) && (o[k] = v)
        end
    end
    for (k, v) in overrides
        k = string(k)
        if k == "bandpass_filter"
            if v !== nothing && v !== false
                o["bandpass"] = true
                v !== true && (o["passband"] = Tuple(v))
            end
            continue
        end
        k == "steps" && (k = "conditional_variance_decomposition")
        haskey(o, k) || check_names((k,), keys(o), "moments")
        v === nothing || (o[k] = v)
    end
    cv = o["conditional_variance_decomposition"]
    o["conditional_variance_decomposition"] = cv isa Real ? [Int(cv)] : Int.(vec(collect(cv)))
    o["passband"] = Tuple(Float64.(collect(o["passband"])))
    o["hp_filter"] = Float64(o["hp_filter"])
    o["one_sided_hp_filter"] = Float64(o["one_sided_hp_filter"])
    o["ar"] = Int(o["ar"])
    o["order"] = Int(o["order"])
    o["bandpass"] = o["bandpass"] == true || o["bandpass"] == 1
    # filters that options_ accumulated: the theoretical moments use the band-pass one (th_autocovariances.m), the simulated ones stop
    any(k -> string(k) in ("hp_filter", "one_sided_hp_filter", "bandpass", "bandpass_filter"), keys(overrides)) &&
        count([o["hp_filter"] != 0, o["one_sided_hp_filter"] != 0, o["bandpass"]]) > 1 &&
        throw(ArgumentError("can only use one of HP, one-sided HP, and bandpass filters"))
    o
end
_filter_name(o) = o["hp_filter"] != 0 ? "hp" : o["one_sided_hp_filter"] != 0 ? "one-sided hp" : o["bandpass"] ? "bandpass" : ""

function _default_var_list(m)
    # the results are those of the last stoch_simul statement (its own variable list, or all variables)
    for st in Iterators.reverse(executed(m))
        if get(st, "statementName", "") == "stoch_simul"
            isempty(get_or(st, "symbol_list", [])) || return String.(st["symbol_list"])
            break
        end
    end
    orig_endo_names(m)
end
function _var_indices(m, var_list)
    var_list === nothing && (var_list = _default_var_list(m))
    idx = Int[]
    for v in var_list
        haskey(m.ie, v) || throw(ArgumentError("The following symbols are not endogenous variables: $v"))
        m.ie[v] in idx && (@warn "$v is specified twice in the variable list and is considered only once"; continue)
        push!(idx, m.ie[v])
    end
    idx
end

"Decision-rule arrays in Dynare's layout (rows in DR order)."
struct Rules
    ys::Vector{Float64}
    ghx::Matrix{Float64}
    ghu::Matrix{Float64}
    order_var::Vector{Int}
    state_var::Vector{Int}
    n::Int
    nspred::Int
    nexo::Int
    nstatic::Int
    inv_order_var::Vector{Int}
    index_states::Vector{Int}
    has2::Bool                       # second-order terms present
    ghxx::Matrix{Float64}
    ghxu::Matrix{Float64}
    ghuu::Matrix{Float64}
    ghs2::Vector{Float64}
end
function Rules(m, dr)
    dr = _as_dr(dr)
    ghx_ = Matrix{Float64}(dr["ghx"]); ghu_ = Matrix{Float64}(dr["ghu"])
    ov = Int.(dr["order_var"])
    _, _, cnt = dr_ordering(m.lead_lag_incidence)
    cnt.npred + cnt.nboth == size(ghx_, 2) || throw(ArgumentError("decision rule does not match the model"))
    inv = zeros(Int, length(ov)); inv[ov] .= 1:length(ov)
    has2 = all(k -> haskey(dr, k), ("ghxx", "ghxu", "ghuu", "ghs2"))
    z = zeros(0, 0)
    Rules(Float64.(dr["ys"]), ghx_, ghu_, ov, haskey(dr, "state_var") ? Int.(dr["state_var"]) : ov[cnt.nstatic+1:cnt.nstatic+size(ghx_, 2)], length(ov), size(ghx_, 2), size(ghu_, 2),
          cnt.nstatic, inv, collect(cnt.nstatic+1:cnt.nstatic+size(ghx_, 2)), has2,
          has2 ? Matrix{Float64}(dr["ghxx"]) : z, has2 ? Matrix{Float64}(dr["ghxu"]) : z,
          has2 ? Matrix{Float64}(dr["ghuu"]) : z, has2 ? vec(Float64.(dr["ghs2"])) : Float64[])
end

function _measurement_errors(m)
    H = Float64[get(m.measurement_errors, v, 0.0) for v in m.varobs]
    vid = Int[m.ie[v] for v in m.varobs]
    H, vid
end

"Moments of a variable list, named as Dynare's oo_ fields where there is one."
Base.@kwdef mutable struct Moments
    kind::String                               # "theoretical" or "simulated"
    order::Int
    filter::String
    filter_param::Any
    var_names::Vector{String}
    var_index::Vector{Int}
    exo_names::Vector{String}
    stationary::Vector{Bool}
    ar::Int
    mean::Vector{Float64} = Float64[]
    std::Vector{Float64} = Float64[]
    variance::Vector{Float64} = Float64[]
    var::Matrix{Float64} = zeros(0, 0)
    corr::Union{Nothing,Matrix{Float64}} = nothing
    autocorr::Vector{Matrix{Float64}} = Matrix{Float64}[]
    gamma_y::Vector{Any} = Any[]
    skewness::Union{Nothing,Vector{Float64}} = nothing
    kurtosis::Union{Nothing,Vector{Float64}} = nothing
    variance_decomposition::Union{Nothing,Matrix{Float64}} = nothing        # percent, (nvar, nexo)
    variance_decomposition_me::Union{Nothing,Matrix{Float64}} = nothing     # percent, (nobs, nexo + 1)
    conditional_steps::Vector{Int} = Int[]
    conditional_variance_decomposition::Union{Nothing,Array{Float64,3}} = nothing
    conditional_variance_decomposition_me::Union{Nothing,Array{Float64,3}} = nothing
    me_var_names::Vector{String} = String[]
    pruning::Bool = false                                                   # pruned state space moments (order 2)
    mean_correction::Union{Nothing,Vector{Float64}} = nothing               # order 2 without pruning: mean minus steady state
end

function _intersect_stable(a, b)
    c = Int[]; ia = Int[]; ib = Int[]; seen = Set{Int}()
    for (i, v) in enumerate(a)
        v in seen && continue
        push!(seen, v)
        j = findfirst(==(v), b)
        if j !== nothing
            push!(c, v); push!(ia, i); push!(ib, j)
        end
    end
    c, ia, ib
end

function _compute_variance_decomposition(R::Rules, Sigma, o, A, aa, ghu_s, stationary, idx_stat, nvars, var_stationary)
    R.nexo == 1 && return ones(size(R.ghu, 1), 1)         # compute_variance_decomposition.m: ones(size(ghu,1),1), all endo_nbr rows, not only the requested ones
    cs = get_lower_cholesky_covariance(Sigma; add_tiny=o["add_tiny_number_to_cholesky"])
    b1 = _om(ghu_s, cs)
    b2 = _om(R.ghu[idx_stat, :], cs)
    out = fill(NaN, nvars, R.nexo)
    total = zeros(length(stationary))
    for i in 1:R.nexo
        Vx, _ = lyapunov_symm(A, _om(b1[:, i:i], permutedims(b1[:, i:i])); qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])
        vx2 = diag(_om3t(aa, Vx, aa) + _om(b2[:, i:i], permutedims(b2[:, i:i])))
        out[stationary, i] .= vx2
        total .+= vx2
    end
    rel = abs.(total .- var_stationary) ./ var_stationary
    if any(isfinite, rel) && maximum(filter(isfinite, rel)) > 1e-4 && maximum(abs.(total .- var_stationary)) > 1e-7
        @warn "Aggregate variance and sum of variances by shocks differ by more than 0.01 %"
    end
    out[stationary, :] ./= total
    out
end

"""
    conditional_variance_decomposition(m, dr, steps; var_list, Sigma_e, H, varobs_id) -> (cvd, cvd_me)

`cvd` has size (nvar, nsteps, nexo) in fractions; `cvd_me` adds the measurement error (last) for observed
variables, or is `nothing`.
"""
function conditional_variance_decomposition(m, dr, steps; var_list=nothing, Sigma_e=nothing, H=nothing, varobs_id=nothing,
                                            replicate::Bool=m isa Model && _model_replicate_bugs(m))
    R = dr isa Rules ? dr : Rules(m, dr)
    ivar = (var_list !== nothing && !isempty(var_list) && var_list[1] isa Integer) ? Int.(var_list) : _var_indices(m, var_list)
    Sigma = Sigma_e === nothing ? m.Sigma_e : Sigma_e
    steps = Int.(vec(collect(steps)))
    any(<=(0), steps) && throw(ArgumentError("Conditional variance decomposition: All periods must be strictly positive"))
    # conditional_variance_decomposition.m goes through the horizons once: a step that is not above the one before it is never reached (0/0)
    once = any(i -> steps[i+1] <= steps[i], 1:length(steps)-1) && dynare_bug("cvd-unsorted-periods", replicate)
    n, nexo = R.n, R.nexo
    trans = zeros(n, n)
    trans[:, R.index_states] .= R.ghx
    # Dynare goes by M_.sigma_e_is_diagonal, which can be out of date (`stale-sigma-e-diagonal`)
    diagonal = isdiag(Sigma) || (m isa Model && sigma_e_flag(m) && dynare_bug("stale-sigma-e-diagonal", _model_replicate_bugs(m)))
    B = diagonal ? R.ghu .* sqrt.(diag(Sigma))' : octave_exact() ? omtimes(Matrix{Float64}(R.ghu), _octave_chol_u(Sigma); tb=true) :
        R.ghu * _octave_chol_u(Sigma)'
    cv = zeros(n, length(steps), nexo)
    # default mode: the variance after h periods is the sum of the squared responses, so the response vector is enough (no n x n products)
    fast = !once && !octave_exact()
    x, y, w = zeros(fast ? n : 0), zeros(fast ? n : 0), zeros(fast ? n : 0)
    xs = zeros(fast ? length(R.index_states) : 0)
    for i in 1:nexo
        if fast
            copyto!(x, view(B, :, i)); fill!(w, 0.0)
            for h in 1:maximum(steps)
                if h > 1
                    for (k, j) in enumerate(R.index_states); xs[k] = x[j]; end
                    mul!(y, R.ghx, xs); x, y = y, x
                end
                w .+= abs2.(x)
                for k in eachindex(steps)
                    steps[k] == h && (cv[R.order_var, k, i] .= w)
                end
            end
            continue
        end
        BB = B[:, i] * B[:, i]'
        V = zeros(n, n)
        j = 1
        for h in 1:maximum(steps)
            V = trans * V * trans' + BB
            if once
                if j <= length(steps) && h == steps[j]
                    cv[R.order_var, j, i] .= diag(V)
                    j += 1
                end
            else
                for k in eachindex(steps)
                    steps[k] == h && (cv[R.order_var, k, i] .= diag(V))
                end
            end
        end
    end
    cv = cv[ivar, :, :]
    tot = dropdims(sum(cv; dims=3); dims=3)
    cvd = cv ./ tot
    cvd_me = nothing
    if H === nothing || varobs_id === nothing
        Hd, vid = _measurement_errors(m)
        H = H === nothing ? Hd : H
        varobs_id = varobs_id === nothing ? vid : varobs_id
    end
    if any(!=(0), H)
        obs_pos, isub, iobs = _intersect_stable(ivar, varobs_id)
        cvd_me = zeros(length(obs_pos), length(steps), nexo + 1)
        for i in 1:nexo
            cvd_me[:, :, i] .= cv[isub, :, i] ./ (tot[isub, :] .+ H[iobs])
        end
        cvd_me[:, :, nexo+1] .= 1.0 .- dropdims(sum(cvd_me[:, :, 1:nexo]; dims=3); dims=3)
    end
    cvd, cvd_me
end

# Octave evaluates a*b*c' left to right with dgemm (transpose flag for c'); Julia's generic products differ in the last bit
# (traced on AIM/fs2000_b1L1L: th_autocovariances' v = aa*V*aa' + bb*Sigma*bb' and compute_variance_decomposition's vx2).
_om(a, b) = (octave_exact() && eltype(a) == Float64 && eltype(b) == Float64 && !isempty(a) && !isempty(b)) ? omtimes(Matrix{Float64}(a), b isa AbstractVector ? Vector{Float64}(b) : Matrix{Float64}(b)) : a * b
_om3t(a, b, c) = (octave_exact() && eltype(a) == Float64 && eltype(b) == Float64 && eltype(c) == Float64 && !isempty(a) && !isempty(b) && !isempty(c)) ?
    omtimes(omtimes(Matrix{Float64}(a), Matrix{Float64}(b)), Matrix{Float64}(c); tb=true) : a * b * c'

"Octave's `A \\ b` with a full matrix: the minimum-norm least-squares solution when A is singular to working precision."
function _mldivide_minnorm(A::Matrix{Float64}, b)
    octave_exact() && return vec(omldivide(A, reshape(Vector{Float64}(b), :, 1)))
    F = lu(A; check=false)
    (issuccess(F) && LinearAlgebra.LAPACK.gecon!('1', copy(F.factors), opnorm(A, 1)) > eps()) ? F \ b : pinv(A) * b
end

"Octave's `b / A` with a full matrix (see `_mldivide_minnorm`); the ordinary quotient when A is regular."
function _mrdivide_minnorm(b::AbstractMatrix, A::Matrix{Float64})
    isempty(A) && return b / A
    F = lu(A; check=false)
    (issuccess(F) && LinearAlgebra.LAPACK.gecon!('1', copy(F.factors), opnorm(A, 1)) > eps()) ? b / A :
        all(isfinite, A) ? b * pinv(A) : fill(NaN, size(b, 1), size(A, 1))
end

"th_autocovariances.m at first order. Returns (gamma, stationary positions)."
function _th_autocovariances(R::Rules, Sigma, ivar, o)
    nar = o["ar"]
    filtered = o["hp_filter"] != 0 || o["bandpass"]
    local_order = o["order"]
    local_order >= 3 && throw(ArgumentError("Theoretical moments not implemented above 2nd order"))
    local_order > 1 && filtered && throw(ArgumentError("Theoretical filtered moments not implemented above 1st order"))
    nvar = length(ivar)
    ns = R.nspred
    ghx_, ghu_ = R.ghx, R.ghu
    inv = R.inv_order_var
    ghu_s = ghu_[R.index_states, :]
    A = ghx_[R.index_states, :]
    gamma = Vector{Any}(nothing, nar + 2)
    stationary = collect(1:nvar)
    idx_stat = inv[ivar]
    Vx = nothing
    if !filtered
        Vx, u = lyapunov_symm(A, _om3t(ghu_s, Sigma, ghu_s); qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])
        if size(u, 2) > 0
            x = abs.(ghx_ * u)
            stationary = findall(vec(all(x[inv[ivar], :] .< o["schur_vec_tol"]; dims=2)))
            idx_stat = inv[ivar[stationary]]
        end
    end
    mean_corr = nothing
    if local_order == 2
        R.has2 || throw(ArgumentError("second-order decision rules (ghxx, ghxu, ghuu, ghs2) are needed"))
        sig = vec(Sigma)
        mean_corr = fill(NaN, nvar)
        if ns > 0
            ist = R.index_states
            Ex = (R.ghs2[ist] .+ R.ghxx[ist, :] * vec(Vx) .+ R.ghuu[ist, :] * sig) ./ 2.0
            Ex = _mldivide_minnorm(Matrix{Float64}(I, ns, ns) - ghx_[ist, :], Ex)      # singular with a unit root among the states
            mean_corr[stationary] .= ghx_[idx_stat, :] * Ex .+ (R.ghs2[idx_stat] .+ R.ghxx[idx_stat, :] * vec(Vx) .+
                                                                R.ghuu[idx_stat, :] * sig) ./ 2.0
        else
            mean_corr[stationary] .= (R.ghs2[idx_stat] .+ R.ghuu[idx_stat, :] * sig) ./ 2.0
        end
    end
    aa = ghx_[idx_stat, :]
    bb = ghu_[idx_stat, :]
    if !filtered
        v = fill(NaN, nvar, nvar)
        v[stationary, stationary] .= _om3t(aa, Vx, aa) + _om3t(bb, Sigma, bb)
        v[abs.(v) .< 1e-12] .= 0.0
        gamma[1] = v
        if nar > 0
            vxy = _om3t(A, Vx, aa) + _om3t(ghu_s, Sigma, bb)
            sy = _sqrt_nan(diag(v))[stationary]
            sy = sy * sy'
            for i in 1:nar
                g = fill(NaN, nvar, nvar)
                g[stationary, stationary] .= _om(aa, vxy) ./ sy
                gamma[i+1] = g
                vxy = _om(A, vxy)
            end
        end
        if !(o["nodecomposition"] == true) && R.nexo > 0 && !isempty(stationary)
            gamma[nar+2] = _compute_variance_decomposition(R, Sigma, o, A, aa, ghu_s, stationary, idx_stat, nvar,
                                                           diag(v[stationary, stationary]))
        end
    else
        ngrid = Int(o["filtered_theoretical_moments_grid"])
        freqs = (0:ngrid-1) .* (2pi / ngrid)
        tneg = exp.(-im .* freqs)
        if o["bandpass"]
            gain = zeros(ngrid)
            low, high = o["passband"][2], max(2, o["passband"][1])
            gain[(freqs .>= 2pi / low) .& (freqs .<= 2pi / high)] .= 1.0
            gain[(freqs .<= -2pi / low + 2pi) .& (freqs .>= -2pi / high + 2pi)] .= 1.0
        else
            lam = o["hp_filter"]
            gain = 4lam .* (1 .- cos.(freqs)) .^ 2 ./ (1 .+ 4lam .* (1 .- cos.(freqs)) .^ 2)
        end
        ga = findall(!=(0), gain)
        IA = Matrix{Float64}(I, ns, ns); IE = Matrix{Float64}(I, R.nexo, R.nexo)
        function filtered_acov(Sig, b1, b2)
            f_hp = zeros(ComplexF64, ngrid, nvar, nvar)
            for g in ga
                X = ns > 0 ? (IA - A .* tneg[g]) \ b1 : zeros(ComplexF64, 0, R.nexo)
                top = vcat(X, IE)
                f_om = top * Sig * top' / (2pi)
                W = hcat(aa .* tneg[g], b2 === nothing ? bb : b2)
                f_hp[g, :, :] .= gain[g]^2 .* (W * f_om * W')
            end
            # th_autocovariances.m: real(ifft(mathp_col))*(2*pi), the inverse FFT of every column along the frequency grid. FFTW's backward
            # transform (the library Octave's ifft calls; FFTW_ESTIMATE, Octave's default planner) divided by the length, as liboctave scales it
            Fm = reshape(f_hp, ngrid, nvar * nvar)
            # (Octave mode: the system's library, which Octave uses, column by column: `_ss_bfft`, src/semi_gibbs.jl)
            S = octave_exact() ? reduce(hcat, [_ss_bfft(Fm[:, j]) for j in axes(Fm, 2)]; init=zeros(ComplexF64, ngrid, 0)) :
                FFTW.plan_bfft(Fm, 1; flags=FFTW.ESTIMATE) * Fm
            reshape(real.(S) ./ ngrid .* (2 * pi), ngrid, nvar, nvar)
        end
        imv = filtered_acov(Sigma, ghu_s, nothing)
        gamma[1] = imv[1, :, :]
        if nar > 0
            sy = _sqrt_nan(diag(gamma[1])); sy = sy * sy'
            for i in 1:nar
                gamma[i+1] = imv[i+1, :, :] ./ sy
            end
        end
        if !(o["nodecomposition"] == true) && R.nexo > 0
            if R.nexo == 1
                gamma[nar+2] = ones(nvar, 1)
            else
                cs = get_lower_cholesky_covariance(Sigma; add_tiny=o["add_tiny_number_to_cholesky"])
                vv = diag(filtered_acov(cs * cs', ghu_s, ghu_[idx_stat, :])[1, :, :])
                vd = zeros(nvar, R.nexo)
                for i in 1:R.nexo
                    ii = filtered_acov(cs[:, i] * cs[:, i]', ghu_s, ghu_[idx_stat, :])
                    vd[:, i] .= abs.(diag(ii[1, :, :])) ./ vv
                end
                gamma[nar+2] = vd
            end
        end
    end
    mean_corr === nothing || push!(gamma, mean_corr)          # gamma[nar+3], as Dynare's Gamma_y{nar+3}
    gamma, stationary
end

"Doubling algorithm of Dynare's disclyap_fast MEX file: (x, errorflag)."
function disclyap_fast(g, v; tol=1e-16, max_iter=2000)
    # Octave mode: the MEX file's own operations with the reference BLAS (src/octave_mode.jl)
    octave_exact() && size(g, 1) > 0 && return disclyap_fast_octave(Matrix{Float64}(g), Matrix{Float64}(v), tol; max_iter=Int(max_iter))
    P0, A0 = Matrix{Float64}(v), Matrix{Float64}(g)
    isempty(P0) && return _disclyap_fast_alloc(P0, A0, tol, max_iter)
    # preallocated buffers, swapped each sweep; the same products as `P1 = P0 + A0 * P0 * A0'` (Julia's three-factor `*` of square
    # matrices of one size: (A0 * P0) * A0') and `A1 = A0 * A0`, and the same elementwise sum
    P1, A1, AP, APA = similar(P0), similar(A0), similar(P0), similar(P0)
    matd, it = 1.0, 1
    while matd > tol && it < max_iter
        mul!(AP, A0, P0)
        mul!(APA, AP, A0')
        P1 .= P0 .+ APA
        mul!(A1, A0, A0)
        matd = _maxabsdiff(P1, P0)
        P0, P1 = P1, P0
        A0, A1 = A1, A0
        it += 1
    end
    (it == max_iter || isnan(matd)) && return fill(NaN, size(P0)), true
    (P0 + P0') ./ 2, false
end

# maximum(abs, P1 - P0) without the temporary: max is exact and NaN-propagating as `maximum` is
function _maxabsdiff(P1::Matrix{Float64}, P0::Matrix{Float64})
    m = abs(P1[1] - P0[1])
    @inbounds for i in 2:length(P1)
        m = max(m, abs(P1[i] - P0[i]))
    end
    m
end
function _disclyap_fast_alloc(P0, A0, tol, max_iter)       # empty matrices: the original form
    matd, it = 1.0, 1
    while matd > tol && it < max_iter
        P1 = P0 + A0 * P0 * A0'
        A1 = A0 * A0
        matd = maximum(abs, P1 - P0)
        P0, A0 = P1, A1
        it += 1
    end
    (it == max_iter || isnan(matd)) && return fill(NaN, size(P0)), true
    (P0 + P0') ./ 2, false
end

"K with K kron(a, b) = kron(b, a) for a, b in R^n."
function _commutation(n)
    K = zeros(n * n, n * n)
    for i in 0:n-1, j in 0:n-1
        K[j*n+i+1, i*n+j+1] = 1.0
    end
    K
end

"Tests set it to compare the tensor equations with the state space of the m-file in the default mode."
const _PM_BIG = Ref(false)

"""
Order-2 pruned-state-space moments (Dynare's pruned_state_space_system.m with order 2; port of pydyn's
`_pruned_order2`). Returns `(E_y, Var_y, Corr_y, Corr_yi)` for the variables `ivar`; with a `Dict` as `sysout` it also receives the
state space (`:A, :B, :c, :C, :D, :d, :Varinov`) and `:Var_yi` (a vector over the lags). Without it the default mode takes the tensor equations
of pruned_moments.jl, which give the same numbers up to rounding; Octave mode keeps Dynare's steps.
"""
function _pruned_order2(R::Rules, Sigma, ivar, o; sysout::Union{Nothing,AbstractDict}=nothing)
    nar = o["ar"]
    R.has2 || throw(ArgumentError("second-order decision rules (ghxx, ghxu, ghuu, ghs2) are needed"))
    sysout === nothing && !octave_exact() && !_PM_BIG[] && return _pm_pruned(R, nothing, Sigma, ivar, o, false)
    x, u = R.nspred, R.nexo
    indx = R.index_states
    indy = R.inv_order_var[ivar]
    Yss = R.ys[R.order_var]
    hx, gx = R.ghx[indx, :], R.ghx[indy, :]
    hu, gu = R.ghu[indx, :], R.ghu[indy, :]
    hxx, gxx = R.ghxx[indx, :], R.ghxx[indy, :]
    hxu, gxu = R.ghxu[indx, :], R.ghxu[indy, :]
    huu, guu = R.ghuu[indx, :], R.ghuu[indy, :]
    hss, gss = R.ghs2[indx], R.ghs2[indy]
    E_uu = Matrix{Float64}(Sigma)
    Var_z1, Schur_u = lyapunov_symm(hx, hu * E_uu * hu'; qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])
    size(Schur_u, 2) > 0 && error("pruned_state_space_system: the pruned state space currently does not support unit roots at higher order.")
    E_xfxf = Var_z1
    vS = vec(E_uu)
    hx_hx, hx_hu, hu_hu = kron(hx, hx), kron(hx, hu), kron(hu, hu)
    I_xx = Matrix{Float64}(I, x * x, x * x)
    K_xx = _commutation(x)
    invIx_hx = inv(Matrix{Float64}(I, x, x) - hx)
    # fourth moments of the Gaussian shocks (Isserlis); rows/columns indexed like kron(u, u)
    V22 = zeros(u * u, u * u)
    for i in 1:u, j in 1:u, k in 1:u, l in 1:u
        V22[(i-1)*u+j, (k-1)*u+l] = E_uu[i, j] * E_uu[k, l] + E_uu[i, k] * E_uu[j, l] + E_uu[i, l] * E_uu[j, k]
    end
    V22 .-= vS * vS'
    E_xfxf_uu = kron(E_xfxf, E_uu')
    nz = 2x + x * x
    ni = u + u * u + x * u
    id1, id2, id3 = 1:x, x+1:2x, 2x+1:nz
    j1, j2, j3 = 1:u, u+1:u+u*u, u+u*u+1:ni
    A = zeros(nz, nz)
    A[id1, id1] = hx
    A[id2, id2] = hx
    A[id2, id3] = 0.5 .* hxx
    A[id3, id3] = hx_hx
    B = zeros(nz, ni)
    B[id1, j1] = hu
    B[id2, j2] = 0.5 .* huu
    B[id2, j3] = hxu
    B[id3, j2] = hu_hu
    B[id3, j3] = (I_xx + K_xx) * hx_hu
    c2 = 0.5 .* hss .+ 0.5 .* (huu * vS)
    C = zeros(length(indy), nz)
    C[:, id1] = gx
    C[:, id2] = gx
    C[:, id3] = 0.5 .* gxx
    D = zeros(length(indy), ni)
    D[:, j1] = gu
    D[:, j2] = 0.5 .* guu
    D[:, j3] = gxu
    d = 0.5 .* gss .+ 0.5 .* (guu * vS)
    Varinov = zeros(ni, ni)
    Varinov[j1, j1] = E_uu
    Varinov[j2, j2] = V22
    Varinov[j3, j3] = E_xfxf_uu
    E_xs = invIx_hx * (0.5 .* (hxx * vec(E_xfxf)) .+ c2)
    Om_z = B * Varinov * B'
    Var_z, err = disclyap_fast(A, Om_z; tol=o["lyapunov_doubling_tol"])
    if err
        println("PRUNED_STATE_SPACE_SYSTEM: error flag in disclyap_fast at order=2, use lyapunov_symm")
        Var_z, _ = lyapunov_symm(A, Om_z; qz_criterium=1.0, complex_threshold=o["lyapunov_complex_threshold"])
    end
    Var_z[id1, id2] .= 0; Var_z[id1, id3] .= 0; Var_z[id2, id1] .= 0; Var_z[id3, id1] .= 0
    Var_y = C * Var_z * C' + D * Varinov * D'
    Var_y[abs.(Var_y) .< 1e-12] .= 0.0
    sd = _sqrt_nan(diag(Var_y))
    sy = sd * sd'
    Corr_y = Var_y ./ sy
    tmp = A * Var_z * C' + B * Varinov * D'
    Ai = Matrix{Float64}(I, nz, nz)
    Corr_yi = Matrix{Float64}[]
    Var_yi = Matrix{Float64}[]
    for _ in 1:nar
        push!(Var_yi, C * Ai * tmp)
        push!(Corr_yi, (C * Ai * tmp) ./ sy)
        Ai = Ai * A
    end
    E_z = vcat(zeros(x), E_xs, vec(E_xfxf))
    E_y = Yss[indy] .+ C * E_z .+ d
    if sysout !== nothing
        cc = zeros(nz); cc[id2] = c2; cc[id3] = hu_hu * vS
        merge!(sysout, Dict{Symbol,Any}(:A => A, :B => B, :c => cc, :C => C, :D => D, :d => d, :Varinov => Varinov, :Var_yi => Var_yi))
    end
    E_y, Var_y, Corr_y, Corr_yi
end

function _me_vd(vd_percent, var, isub, iobs, Hd, nexo)
    v = diag(var)[isub]
    out = vd_percent[isub, :] .* (v ./ (v .+ Hd[iobs]))
    hcat(out, 100.0 .- sum(out; dims=2))
end

"""
    theoretical_moments(m, dr=nothing; var_list=nothing, Sigma_e=nothing, H=nothing, options...) -> Moments

Theoretical moments (order 1; order 2 plain or pruned) as Dynare's `disp_th_moments` computes them, with the options of the
`.mod` file's `stoch_simul` (`ar`, `hp_filter`, `bandpass_filter`, `nodecomposition`, `nocorr`,
`conditional_variance_decomposition`, ...) unless overridden by keywords.
"""
function theoretical_moments(m::Model, dr=nothing; var_list=nothing, Sigma_e=nothing, H=nothing, options...)
    o = _mom_options(m, Dict(string(k) => v for (k, v) in options))
    o["one_sided_hp_filter"] != 0 && throw(ArgumentError("disp_th_moments:: theoretical moments incompatible with one-sided HP filter. Use simulated moments instead"))
    order = o["order"]
    order > 3 && throw(ArgumentError("Theoretical moments are implemented up to third order (pruned)"))
    order == 3 && o["pruning"] != true &&
        throw(ArgumentError("Dynare has no theoretical moments at third order without pruning; use pruning (pruned state space) or simulated moments (periods > 0)"))
    if order >= 2 && (m.max_deriv_order < 2 || _hessian_eq_zero_dynare(m))
        @warn "using order = 1 because Hessian is equal to zero"
        order = o["order"] = 1
    end
    dr === nothing && (dr = solve_dr(m, order))
    R = Rules(m, dr)
    Sigma = Sigma_e === nothing ? m.Sigma_e : Sigma_e
    ivar = _var_indices(m, var_list)
    nvar = length(ivar)
    nar = o["ar"]
    steps = o["conditional_variance_decomposition"]
    Hd, vid = _measurement_errors(m)
    H === nothing || (Hd = Float64.(H))
    me_present, obs_pos, isub, iobs = false, Int[], Int[], Int[]
    if any(!=(0), Hd)
        obs_pos, isub, iobs = _intersect_stable(ivar, vid)
        me_present = !isempty(obs_pos)
    end
    pruned = order >= 2 && o["pruning"] == true
    pruned && (o["hp_filter"] != 0 || o["bandpass"]) &&
        throw(ArgumentError("disp_th_moments:: theoretical moments incompatible with filtering. Use simulated moments instead"))
    res = Moments(kind=pruned ? "pruned" : "theoretical", order=order, pruning=pruned, filter=_filter_name(o),
                  filter_param=o["hp_filter"] != 0 ? o["hp_filter"] : o["bandpass"] ? o["passband"] : nothing,
                  var_names=[m.endo_names[i] for i in ivar], var_index=ivar, exo_names=copy(m.exo_names),
                  stationary=trues(nvar), ar=nar)
    if pruned
        E_y, Var_y, Corr_y, Corr_yi = order == 3 ? Base.invokelatest(_pruned_order3, R, dr, Sigma, ivar, o; replicate=_model_replicate_bugs(m)) : _pruned_order2(R, Sigma, ivar, o)   # order 3 is compiled when used (a static call infers it on every first order-2 call)
        s2 = diag(Var_y)
        sd = _sqrt_nan(s2)
        res.mean, res.var, res.variance, res.std = E_y, Var_y, s2, sd
        res.gamma_y = Any[Var_y, Corr_yi...]
        i1 = findall(x -> abs(x) > 1e-12, s2)
        if !isempty(i1)
            o["nocorr"] == true || (res.corr = Corr_y)
            res.autocorr = Corr_yi
        end
        if order == 2 && !(o["nodecomposition"] == true) && R.nexo > 1       # Dynare computes no variance decomposition at order 3
            ghu_s = R.ghu[R.index_states, :]
            A = R.ghx[R.index_states, :]
            idx = R.inv_order_var[ivar]
            vd = _compute_variance_decomposition(R, Sigma, o, A, R.ghx[idx, :], ghu_s, collect(1:nvar), idx, nvar, s2)
            push!(res.gamma_y, vd)
            res.variance_decomposition = 100 .* vd
            me_present && (res.variance_decomposition_me = _me_vd(res.variance_decomposition, res.var, isub, iobs, Hd, R.nexo))
            if !isempty(steps)
                res.conditional_steps = steps
                res.conditional_variance_decomposition, res.conditional_variance_decomposition_me =
                    conditional_variance_decomposition(m, R, steps; var_list=ivar, Sigma_e=Sigma, H=Hd, varobs_id=vid)
            end
        end
    else
        gamma, stat = _th_autocovariances(R, Sigma, ivar, o)
        res.stationary = [i in stat for i in 1:nvar]
        res.gamma_y = gamma
        mean = R.ys[ivar]
        mean[.!res.stationary] .= NaN
        var = gamma[1]
        s2 = diag(var)
        sd = [x >= 0 ? sqrt(x) : NaN for x in s2]
        if order == 2
            res.mean_correction = gamma[nar+3]
            mean = mean .+ gamma[nar+3]
        end
        res.mean, res.var, res.variance, res.std = mean, var, s2, sd
        if !isempty(stat) && !(o["nodecomposition"] == true)
            res.variance_decomposition = 100 .* gamma[nar+2]
            me_present && (res.variance_decomposition_me = _me_vd(res.variance_decomposition, var, isub, iobs, Hd, R.nexo))
        end
        if !isempty(steps)
            res.conditional_steps = steps
            res.conditional_variance_decomposition, res.conditional_variance_decomposition_me =
                conditional_variance_decomposition(m, R, steps; var_list=ivar, Sigma_e=Sigma, H=Hd, varobs_id=vid)
        end
        i1 = findall(x -> abs(x) > 1e-12, s2)
        if !isempty(i1)
            if !(o["nocorr"] == true) && !isempty(stat)
                corr = fill(NaN, size(var))
                corr[i1, i1] .= var[i1, i1] ./ (sd[i1] * sd[i1]')
                res.corr = corr
            end
            (nar > 0 && !isempty(stat)) && (res.autocorr = [gamma[i+1] for i in 1:nar])
        end
    end
    me_present && (res.me_var_names = [m.endo_names[i] for i in obs_pos])
    res
end

"Decision rules at `order` (1 to 3) as a Dict (`solve_decision_rule`): `first_order` at order 1, Dynare's MATLAB solver at order 2, the k-order library at order 3 (or with k_order_solver)."
solve_dr(m::Model, order::Integer) = order == 1 ? as_dr(first_order(m)) : solve_decision_rule(m, order)

"get_filtered_time_series.m, plus the removal of the band-pass edge rows."
function get_filtered_time_series(y, mean, o)
    count([o["hp_filter"] != 0, o["one_sided_hp_filter"] != 0, o["bandpass"]]) > 1 &&
        throw(ArgumentError("disp_moments:: You cannot use more than one filter at the same time"))
    o["hp_filter"] != 0 && return hp_filter(y, o["hp_filter"])[2]
    o["one_sided_hp_filter"] != 0 && return one_sided_hp_filter(y, o["one_sided_hp_filter"])[2]
    o["bandpass"] && return baxter_king_filter(y, o["passband"][1], o["passband"][2], Int(o["bandpass_K"]))
    y .- mean'
end

"""
    simulated_moments(y; ivar, model, drop, var_names, options...) -> Moments

Moments of a simulated path as Dynare's `disp_moments.m` (`drop` rows discarded first).
"""
function simulated_moments(y::AbstractMatrix; ivar=nothing, model=nothing, drop=nothing, var_names=nothing, shocks=nothing, dr=nothing,
                           rng=nothing, H=nothing, y0=nothing, options...)
    o = _mom_options(model, Dict(string(k) => v for (k, v) in options))
    drop = drop === nothing ? Int(o["drop"]) : drop
    ivar = ivar === nothing ? collect(1:size(y, 2)) : ivar
    names = var_names !== nothing ? collect(var_names) : model !== nothing ? [model.endo_names[i] for i in ivar] : ["v$i" for i in ivar]
    ys = y[drop+1:end, ivar]
    nvar = length(ivar)
    # disp_moments.m: with measurement errors on requested observables, randn(n_ME, periods)' * chol(H(i_ME, i_ME)) is drawn before
    # anything else (it moves the stream for everything drawn afterwards)
    ME = nothing
    if model !== nothing && rng !== nothing
        Hd, vid = _measurement_errors(model)
        Hm = H isa AbstractMatrix ? Matrix{Float64}(H) : nothing          # M_.H with its covariances (correlated measurement errors)
        H === nothing || (Hd = H isa AbstractMatrix ? diag(Hm) : Float64.(H))
        if any(!=(0), Hd)
            obs_pos, isub, iobs = _intersect_stable(ivar, vid)
            # disp_moments.m: `if ~all(M_.H==0)`, a row vector: false as soon as one column of M_.H is zero (`simulated-moments-me-columns`)
            zero_column = any(j -> Hm === nothing ? Hd[j] == 0 : all(iszero, view(Hm, :, j)), eachindex(Hd))
            if !isempty(obs_pos) && !(zero_column && dynare_bug("simulated-moments-me-columns", _model_replicate_bugs(model)))
                iME = findall(!=(0), Hd)
                nper = size(y, 1)
                shock_mat = zeros(nper, length(Hd))
                draws = randn(rng, length(iME), nper)
                HME = Hm === nothing ? Matrix(Diagonal(Hd[iME])) : Hm[iME, iME]
                # randn(n_ME, periods)' * chol(M_.H(i_ME, i_ME)): Octave's chol (dpotrf 'U') and xgemm in Octave mode
                shock_mat[:, iME] .= octave_exact() ? omtimes(draws, ochol(HME); ta=true) : permutedims(draws) * _octave_chol_u(HME)
                ME = (obs_pos=obs_pos, isub=isub, iobs=iobs, shock_mat=shock_mat)
            end
        end
    end
    # disp_moments.m in Octave's operations (both modes, free): mean = column sum (sequential) / n; y.^3 is y.*y.*y and y.^4 C pow
    # (Octave's elem_xpow special-cases exponents 2 and 3); s2.^1.5 pow; y'*y one operand (dsyrk in Octave mode)
    colmean(A) = [_ssum(view(A, :, j)) / size(A, 1) for j in axes(A, 2)]
    mu = colmean(ys)
    yf = get_filtered_time_series(ys, mu, o)
    T = size(yf, 1)
    s2 = colmean(yf .* yf)
    s = sqrt.(s2)
    yty = octave_exact() ? omtimes(Matrix{Float64}(yf), Matrix{Float64}(yf); ta=true, same=true) : yf' * yf
    var = yty / T
    skew = colmean(yf .* yf .* yf) ./ _gpow.(s2, 1.5)
    kurt = colmean(_gpow.(yf, 4.0)) ./ (s2 .* s2) .- 3.0
    zero_ = findall(<(1e-10), abs.(s))
    skew[zero_] .= NaN; kurt[zero_] .= NaN; s[zero_] .= 0; s2[zero_] .= 0
    var[zero_, :] .= 0; var[:, zero_] .= 0
    corr = nothing
    if !(o["nocorr"] == true)
        corr = (yty / T) ./ (s * s')
        corr[zero_, :] .= NaN; corr[:, zero_] .= NaN
    end
    ar = o["ar"]
    ac = Matrix{Float64}[]
    _std1(x) = sqrt.(vec(sum((x .- sum(x; dims=1) ./ size(x, 1)) .^ 2; dims=1)) ./ (size(x, 1) - 1))
    for i in 1:ar
        a1, a0 = yf[ar+1:end, :], yf[ar-i+1:T-i, :]
        c = if octave_exact()                  # y1'*y0 ./ ((n-ar)*std(y1)' * std(y0)) with Octave's sums; the scalar multiplies the column first
            omtimes(Matrix{Float64}(a1), Matrix{Float64}(a0); ta=true) ./ (((T - ar) .* _ostd_columns(a1)) .* _ostd_columns(a0)')
        else
            a1' * a0 ./ ((T - ar) .* (_std1(a1) * _std1(a0)'))
        end
        c[zero_, :] .= NaN; c[:, zero_] .= NaN
        push!(ac, c)
    end
    res = Moments(kind="simulated", order=o["order"], filter=_filter_name(o),
                  filter_param=o["hp_filter"] != 0 ? o["hp_filter"] : o["one_sided_hp_filter"] != 0 ? o["one_sided_hp_filter"] : o["bandpass"] ? o["passband"] : nothing,
                  var_names=names, var_index=ivar, exo_names=model !== nothing ? copy(model.exo_names) : String[],
                  stationary=trues(nvar), ar=ar, mean=mu, std=s, variance=s2, var=var, corr=corr, autocorr=ac,
                  skewness=skew, kurtosis=kurt)
    if !(o["nodecomposition"] == true) && shocks !== nothing && model !== nothing
        res.variance_decomposition = _simulated_vd(model, dr, shocks, ivar, drop, o, s2, zero_; y0=y0)
    end
    if ME !== nothing
        res.me_var_names = [model.endo_names[i] for i in ME.obs_pos]
        res.variance_decomposition === nothing || model.n_exo == 1 || _simulated_vd_me!(res, ME, ys, drop, o, s2, zero_)
    end
    res
end

"The measurement-error part of `disp_moments.m`: oo_.variance_decomposition_ME of simulated moments."
function _simulated_vd_me!(res, ME, ys, drop, o, s2, zero_)
    ydrop = ME.shock_mat[drop+1:end, ME.iobs]
    y_ME = ys[:, ME.isub] .+ ydrop
    # Octave mode: mean/var are sequential sums (Julia's sum(; dims=1) reorders the additions; first_spec: 1.4e-14 in variance_decomposition_ME)
    colmean(x) = octave_exact() ? _ocolmean(Matrix{Float64}(x)) : vec(sum(x; dims=1)) ./ size(x, 1)
    y_ME = get_filtered_time_series(y_ME, colmean(y_ME), o)
    y_me_only = get_filtered_time_series(ydrop, colmean(ydrop), o)
    s2_ME = colmean(y_ME .* y_ME)
    zME = ME.isub[findall(<(1e-10), abs.(sqrt.(s2_ME)))]
    vd = res.variance_decomposition[ME.isub, :] .* (s2[ME.isub] ./ s2_ME)
    n = size(y_me_only, 1)
    var1(x) = octave_exact() ? _ocolvar(Matrix{Float64}(x)) : vec(sum((x .- sum(x; dims=1) ./ n) .^ 2; dims=1)) ./ (n - 1)
    out = hcat(vd, var1(y_me_only) ./ s2_ME .* 100.0)
    zv = zero_
    both = [i for (i, p) in enumerate(ME.isub) if p in zv && p in zME]
    only_var = [i for (i, p) in enumerate(ME.isub) if p in zv && !(p in zME)]
    out[both, :] .= NaN
    out[only_var, 1:end-1] .= 0.0
    out[only_var, end] .= 1.0
    res.variance_decomposition_me = out
end

"Octave's `mean(x)` of the columns of a matrix: the sequential sum over the rows divided by the number of rows."
function _ocolmean(x::AbstractMatrix{Float64})
    n = size(x, 1)
    out = zeros(size(x, 2))
    for c in 1:size(x, 2)
        t = 0.0
        for i in 1:n
            t += x[i, c]
        end
        out[c] = t / n
    end
    out
end

"Octave's `var(x)` of the columns of a matrix: `sumsq(x - mean(x)) / (n - 1)` with sequential sums."
function _ocolvar(x::AbstractMatrix{Float64})
    n = size(x, 1)
    mu = _ocolmean(x)
    out = zeros(size(x, 2))
    for c in 1:size(x, 2)
        t = 0.0
        for i in 1:n
            d = x[i, c] - mu[c]
            t += d * d
        end
        out[c] = t / (n - 1)
    end
    out
end

function _simulated_vd(m, dr, shocks, ivar, drop, o, s2, zero_idx; y0=nothing)
    Sigma = m.Sigma_e
    nexo = size(Sigma, 1)
    nvar = length(ivar)
    nexo == 1 && return 100.0 .* ones(nvar, 1)
    iv = findall(!=(0), diag(Sigma))
    chol_S = _octave_chol_u(Sigma[iv, iv])
    shock_mat = zeros(size(shocks))
    shock_mat[:, iv] .= shocks[:, iv] / chol_S
    out = zeros(nvar, nexo)
    for j in iv
        tmp = zeros(size(shocks))
        tmp[:, j] .= shock_mat[:, j]
        tmp[:, iv] .= tmp[:, iv] * chol_S
        # disp_moments.m: every one-shock simulation starts from the same y0 as the simulation itself (M_.endo_histval, else the steady state)
        # (simult_ returns periods + maximum_lag columns, of which columns 1+drop+1 to the end are used: one period fewer without lags)
        yo = simulate(_as_dr(dr), tmp; order=o["order"], pruning=o["pruning"] == true, y0=y0)[drop+1+(Int(m.info["maximum_lag"]) == 0):end, ivar]
        if octave_exact()
            # Octave's mean and var: sequential column sums (`sum`, `sumsq` loops), not Julia's reordered `sum(; dims=1)`; the first
            # divergence of the variance decomposition of decision_rules/k_order/fs2000k3_m (22 entries up to 1.7e-13)
            yo = get_filtered_time_series(yo, _ocolmean(yo), o)
            out[:, j] .= _ocolvar(yo) ./ s2 .* 100.0
            continue
        end
        yo = get_filtered_time_series(yo, vec(sum(yo; dims=1)) ./ size(yo, 1), o)
        mu = sum(yo; dims=1) ./ size(yo, 1)
        out[:, j] .= vec(sum((yo .- mu) .^ 2; dims=1)) ./ (size(yo, 1) - 1) ./ s2 .* 100.0
    end
    out[zero_idx, :] .= NaN
    out
end

"""
    stoch_simul_moments(m; var_list=nothing, dr=nothing, shocks=nothing, rng=nothing, options...) -> Moments

What `stoch_simul` reports at first order for `var_list`: theoretical moments if `periods == 0` (the default),
otherwise moments of a simulation of `periods` periods (shocks drawn as `randn(periods, n) * chol(Sigma_e)'`
unless `shocks` is given).
"""
# stoch_simul options that do not change the moments (IRFs, display, solver choices checked by first_order)
const _MOM_NEUTRAL = Set(["irf", "irf_shocks", "relative_irf", "irf_in_percent", "analytical_girf", "emas_girf",
    "emas_drop", "emas_tolf", "emas_max_iter", "stderr_multiples", "diagonal_only", "replic", "nomodelsummary", "print",
    "dr_display_tol", "loglinear", "k_order_solver", "partial_information", "aim_solver", "dr_cycle_reduction",
    "dr_logarithmic_reduction", "dr_cycle_reduction_tol", "dr_cycle_reduction_maxiter", "dr_logarithmic_reduction_tol",
    "dr_logarithmic_reduction_maxiter", "qz_zero_threshold", "solve_algo", "logdata"])

function stoch_simul_moments(m::Model; var_list=nothing, dr=nothing, shocks=nothing, rng=nothing, H=nothing, options...)
    warn_unused(m, "stoch_simul", union(Set(keys(_MOM_DEFAULTS)), Set(keys(_MOM_FROM_MOD)), _MOM_NEUTRAL), "stoch_simul_moments")
    o = _mom_options(m, Dict(string(k) => v for (k, v) in options))
    o["periods"] == 0 && return theoretical_moments(m, dr; var_list=var_list, H=H, options...)
    order = o["order"]
    dr === nothing && (dr = solve_dr(m, order))
    ivar = _var_indices(m, var_list)
    periods = Int(o["periods"])
    periods <= o["drop"] && throw(ArgumentError("STOCH_SIMUL error: The horizon of simulation is shorter than the number of observations to be dropped. Either increase periods or decrease drop."))
    Sigma = m.Sigma_e
    if shocks === nothing
        rng = rng === nothing ? dynare_rng(m) : rng
        iv = findall(!=(0), diag(Sigma))
        shocks = zeros(periods, size(Sigma, 1))
        shocks[:, iv] .= randn(rng, periods, length(iv)) * Matrix(cholesky(Symmetric(Sigma[iv, iv])).L)'
    end
    y = simulate(_as_dr(dr), shocks; order=order, pruning=o["pruning"] == true)
    keys_ = Dict(k => v for (k, v) in options if haskey(_MOM_DEFAULTS, string(k)) || string(k) in ("bandpass_filter", "steps"))
    simulated_moments(y; ivar=ivar, shocks=shocks, dr=dr, model=m, rng=rng, H=H, keys_...)
end

"Octave's `std(x)` of each column: `sqrt(sumsq(center(x)) / (n - 1))`, sums from the first row to the last."
function _ostd_columns(x::AbstractMatrix{Float64})
    n = size(x, 1)
    map(axes(x, 2)) do j
        m = 0.0
        for i in 1:n; m += x[i, j]; end
        m = m / n
        t = 0.0
        for i in 1:n; d = x[i, j] - m; t += d * d; end
        sqrt(t / (n - 1))
    end
end
