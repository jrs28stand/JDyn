# The particle filter with a bound on the numbers it needs only (default mode; one constraint, orders 1 and 2, the LCP or the regime formulation with affine conditions):
# docs/OBC_PARTICLE.md, "Speed".
#
# The method, the draws, the tolerances and the order of the guesses are those of obc_pf.jl, which stays as the definition and runs everything that is not covered here; the
# sums are taken in another order. What is saved (some of the ideas are those of pydyn's obc.c, 29 December 2026):
#   - carried are the state variables only (obc_lean.jl); the filtered means of all variables are worked out when somebody reads them;
#   - the series are whitened once and not at every evaluation;
#   - the paths that decide the regimes of a block of particles come from one matrix product, the residuals of the wedge equations only where a guess has a wedge;
#   - derivatives are needed only at points that are kept, and at order 1 they, the covariance and the gradient of the margin belong to the regime;
#   - the margin to the bound is one of the functions of the path (no numerical derivatives);
#   - the factor of a proposal's covariance is a rank-one change of the factor of its regime, and is made only for particles that are drawn from.
# Vectors of the k shocks are filled up with zeros to a multiple of 8 (`KP`), which the compiler knows: loops over k = 10 numbers would run one number at a time.

"The rows of `_OpfModel` as functions of `v` = [state variables of the total; products of the first-order states] and the shocks. `path`: what decides the regimes (functions of affine conditions, LCP: the gaps); `res`: the residuals of the wedge equations."
struct _PfRules
    two::Bool
    lcp::Bool
    k::Int
    kp::Int
    ns::Int
    nd::Int
    nw::Int
    pa::Vector{Int}                      # the products
    pb::Vector{Int}
    dc::Vector{Float64}                  # path: dc + DA v + (DZ + sum_a x1[a] DZs[:, a]) z + DQ (z z)
    DA::Matrix{Float64}
    DZ::Matrix{Float64}
    DZs::Matrix{Float64}
    DQ::Matrix{Float64}
    rc::Vector{Float64}                  # residuals, one column for each
    RA::Matrix{Float64}
    RZ::Matrix{Float64}                  # (kp, nw)
    RZs::Array{Float64,3}                # (kp, ns, nw)
    RQ::Array{Float64,3}                 # (kp, k, nw): twice the quadratic form, symmetric
    first::Vector{Int}                   # the path's rows of the current period
    DQ1::Array{Float64,3}                # (kp, k, rows of `first`)
    side::NTuple{2,Tuple{Int,Float64}}   # not binding, binding: which of `first`, and its sign (LCP, binding: the first wedge itself, 0)
    hc::Vector{Float64}                  # the series (all, then the state variables): hc + HA v + ... + HV wedges
    HA::Matrix{Float64}
    HZ::Matrix{Float64}
    HZs::Array{Float64,3}
    HQ::Matrix{Float64}
    HV::Matrix{Float64}
    rules::_NewsRules
    general::Base.RefValue{Any}          # the `_OpfModel` for points close to a tie, or the function that makes it
end

_pf_pad(k::Int) = 8 * cld(k, 8)
_pf_sym(Q::AbstractVector, k::Int, kp::Int) = (S = zeros(kp, k); for c in 1:k, b in 1:c; q = Q[_opf_pair(b, c)]; S[b, c] += q; S[c, b] += q; end; S)

"""
Second-order terms as quadratic forms `v' T v` of v = [first-order states; z], `T` as the rows of the result: of the variables `vars` after a period, and of the combinations
`red` of products of their new first-order states (the solver's inputs, `_NewsRules`).
"""
function _pf_forms(h, c::_NewsRules, vars::Vector{Int}, B::Matrix{Float64})
    ns, nx, k = h.ns, h.nx, size(B, 2)
    K = ns + k
    T = zeros(length(vars), K * K)
    at(a, b) = (b - 1) * K + a
    xu = [h.ghxu[vars, (a-1)*nx+1:a*nx] * B for a in 1:ns]
    for a in 1:ns
        for b in 1:ns; T[:, at(a, b)] = 0.5 .* view(h.ghxx, vars, (a - 1) * ns + b); end
        for e in 1:k; T[:, at(a, ns + e)] = view(xu[a], :, e); end
    end
    for (i, v) in enumerate(vars)
        Q = B' * reshape(h.ghuu[v, :], nx, nx) * B
        for e in 1:k, d in 1:k; T[i, at(ns + d, ns + e)] = 0.5 * Q[d, e]; end
    end
    F = hcat(h.ghxs, h.ghus * B)                             # the new states from v
    np = length(c.xa)
    m = c.red === nothing ? np : size(c.red, 2)
    P, G, GF = zeros(m, K * K), zeros(ns, ns), zeros(ns, K)
    R = zeros(K, K)
    for r in 1:m
        fill!(G, 0.0)
        c.red === nothing ? (G[c.xa[r], c.xb[r]] = 1.0) : for j in 1:np; G[c.xa[j], c.xb[j]] += c.red[j, r]; end
        mul!(R, F', mul!(GF, G, F))
        for i in 1:K*K; P[r, i] = R[i]; end
    end
    T, P
end

function _PfRules(tr::NewsTransition, rows::Vector{Int}, B::Matrix{Float64})
    h, c = tr.h, tr.rules::_NewsRules
    n, ns, base, two, k = h.n, h.ns, (tr.blocks - 1) * h.n, h.order == 2, size(B, 2)
    kp, lcp, K = _pf_pad(k), h isa ObcHO, ns + k
    vars, gB = c.vars, h.ghu * B
    nv = length(vars)
    seen = vcat(rows .- base, h.sv)
    pa, pb = two ? ([a for b in 1:ns for a in 1:b], [b for b in 1:ns for a in 1:b]) : (Int[], Int[])
    cst = two ? h.cst2 : zeros(n)
    Tv, Tp = two ? _pf_forms(h, c, vars, B) : (zeros(0, 0), zeros(0, 0))
    To = two ? _pf_forms(h, _NO_RULES, seen, B)[1] : zeros(0, 0)
    # rows of coefficients on [vars after the period; products] -> on v's parts: constant, [states; products], z, (state, z), (z z)
    function parts(c0, G, T)
        A = hcat(G[:, 1:nv] * h.ghx[vars, :], zeros(size(G, 1), length(pa)))
        Z, Zs, Q = split(A, T)
        c0 .+ G[:, 1:nv] * cst[vars], A, G[:, 1:nv] * gB[vars, :], Zs, Q
    end
    function split(A, T)
        q = size(A, 1)
        Zs, Q = zeros(q, k, two ? ns : 0), zeros(q, two ? k * (k + 1) ÷ 2 : 0)
        two || return nothing, Zs, Q
        at(a, b) = (b - 1) * K + a
        for (j, (a, b)) in enumerate(zip(pa, pb)); A[:, ns+j] = a == b ? T[:, at(a, a)] : view(T, :, at(a, b)) .+ view(T, :, at(b, a)); end
        for a in 1:ns, e in 1:k; Zs[:, e, a] = view(T, :, at(a, ns + e)) .+ view(T, :, at(ns + e, a)); end
        for e in 1:k, d in 1:e; Q[:, _opf_pair(d, e)] = d == e ? T[:, at(ns + d, ns + d)] : view(T, :, at(ns + d, ns + e)) .+ view(T, :, at(ns + e, ns + d)); end
        nothing, Zs, Q
    end
    form(G) = two ? G[:, 1:nv] * Tv .+ G[:, nv+1:end] * Tp : zeros(0, 0)
    first!(A, Z, at, b) = (A[at, 1:ns] .+= view(c.La, 1:ns, b); Z[at, :] .+= vec(view(c.La, ns+1:ns+h.nx, b)' * B))      # last period's total and the shocks
    dc, DA, DZ, DZs, DQ = parts(c.cd, c.Gd, form(c.Gd))
    nd = length(dc)
    if lcp
        nw = h.nT
        first!(DA, DZ, h.rows[1, 1], 1)
        rc, RAr, RZr, RZsr, RQr = dc[1:nw], DA[1:nw, :], DZ[1:nw, :], DZs[1:nw, :, :], DQ[1:nw, :]
        first_, side = [h.rows[1, 1]], ((1, 1.0), (0, 1.0))
    else
        nw = h.nws
        Gr = permutedims(c.Ga)
        rc, RAr, RZr, RZsr, RQr = parts(c.ca, Gr, form(Gr))
        for b in 1:h.nb; first!(RAr, RZr, (b - 1) * h.T + 1, b); end
        fun = c.fun::_AffineConditions
        first_ = [(f - 1) * h.N + 1 for f in eachindex(fun.f0)]
        side = ((fun.fb[1], fun.sb[1]), fun.fr[1] > 0 ? (fun.fr[1], fun.sr[1]) : (fun.fb[1], -fun.sb[1]))
    end
    RZ, RZs, RQ = zeros(kp, nw), zeros(kp, two ? ns : 0, nw), zeros(kp, k, two ? nw : 0)
    RZ[1:k, :] = permutedims(RZr)
    if two
        for s in 1:nw
            for a in 1:ns, e in 1:k; RZs[e, a, s] = RZsr[s, e, a]; end
            RQ[:, :, s] = _pf_sym(view(RQr, s, :), k, kp)
        end
    end
    DQ1 = zeros(kp, k, two ? length(first_) : 0)
    two && for (i, f) in enumerate(first_); DQ1[:, :, i] = _pf_sym(view(DQ, f, :), k, kp); end
    HA = hcat(h.ghx[seen, :], zeros(length(seen), length(pa)))
    _, HZs, HQ = split(HA, To)
    general = Ref{Any}(() -> _OpfModel(tr, vcat(rows, base .+ h.sv), B))
    _PfRules(two, lcp, k, kp, ns, nd, nw, pa, pb, dc, DA, DZ, reshape(DZs, nd * k, :), DQ, rc, permutedims(RAr), RZ, RZs, RQ, first_, DQ1, side,
             cst[seen], HA, gB[seen, :], HZs, HQ, _engine_V0(h)[seen, :], c, general)
end

"The whitened series of a period: `r(z) = y - HA v - (HZ + sum_a x1[a] HZs[:, a]) z - HQ (z z) - V wedges`, rows filled up to a multiple of 8."
struct _PfObs
    p::Int
    pp::Int
    y::Vector{Float64}
    HA::Matrix{Float64}
    HZ::Matrix{Float64}
    HZs::Matrix{Float64}                 # (pp k, ns)
    HQ::Matrix{Float64}
    HQs::Array{Float64,3}                # (kp, k, p)
    HZt::Matrix{Float64}                 # (kp, p)
    V::Matrix{Float64}
    sets::Vector{Vector{Any}}            # by thread (every thread numbers its own factors) and number of the factor (+ 1): order 1 a `_PfSet`, order 2 the wedges' effect (`_pf_effect!`)
    cleared::Vector{Int}                 # ... as long as the thread has not forgotten its factors
end
"`W` (whitened series x given series `at` of `R`), `y` their whitened values, the constant of the rules not yet taken out."
function _PfObs(R::_PfRules, W::Matrix{Float64}, at::Vector{Int}, y::Vector{Float64}, threads::Int)
    p, k, kp, pp = size(W, 1), R.k, R.kp, _pf_pad(size(W, 1))
    pad(A) = (O = zeros(pp, size(A, 2)); mul!(view(O, 1:p, :), W, A[at, :]); O)
    HZ, HQ = pad(R.HZ), pad(R.HQ)
    HZs = zeros(pp * k, R.two ? R.ns : 0)
    HQs = zeros(kp, k, R.two ? p : 0)
    if R.two
        for a in 1:R.ns; HZs[:, a] = vec(pad(view(R.HZs, :, :, a))); end
        for i in 1:p; HQs[:, :, i] = _pf_sym(view(HQ, i, :), k, kp); end
    end
    HZt = zeros(kp, p)
    HZt[1:k, :] = permutedims(HZ[1:p, :])
    _PfObs(p, pp, vcat(y .- W * R.hc[at], zeros(pp - p)), pad(R.HA), HZ, HZs, HQ, HQs, HZt, pad(R.HV), [Any[] for _ in 1:threads], zeros(Int, threads))
end

"Order 1: what a regime and the series have in common for all particles: the Jacobian (by columns of the series), the wedges' effect per residual, covariance `C`, `Lc` with Lc Lc' = C, the margin's gradient `b` on either side, `Sb` = C b, `s` = sqrt(b' C b), and the sum of the logs of the diagonal of `Lc`."
struct _PfSet
    Jt::Matrix{Float64}
    VF::Matrix{Float64}
    C::Matrix{Float64}
    Lc::Matrix{Float64}
    b::Matrix{Float64}
    Sb::Matrix{Float64}
    s::Vector{Float64}
    ld::Float64
end

"A point of the search."
mutable struct _PfPoint
    z::Vector{Float64}
    r::Vector{Float64}
    phi::Float64
    fl::Bool
    c::Float64
    set::_PfSet                          # order 1
    Jt::Matrix{Float64}                  # order 2: the derivatives and the factor of the precision, A = U U' with U upper triangular
    U::Matrix{Float64}
    di::Vector{Float64}
    b::Vector{Float64}
    e::Union{Nothing,_LeanFactor}
end
const _PF_NOSET = _PfSet(zeros(0, 0), zeros(0, 0), zeros(0, 0), zeros(0, 0), zeros(0, 0), zeros(0, 0), Float64[], 0.0)
_PfPoint(k::Int, kp::Int, p::Int, pp::Int) = _PfPoint(zeros(kp), zeros(pp), Inf, false, 0.0, _PF_NOSET, zeros(kp, p), zeros(kp, k), zeros(kp), zeros(kp), nothing)

"Work space of the search of one thread, and the block of particles whose paths have been worked out."
mutable struct _PfWork
    id::Int
    lean::_LeanWork
    v::Matrix{Float64}                   # (nv, block)
    x1::Matrix{Float64}
    D0::Matrix{Float64}                  # path and series without shocks, and at order 2 their derivatives
    DL::Matrix{Float64}
    R0::Matrix{Float64}
    HL::Matrix{Float64}
    d::Vector{Float64}
    zz::Vector{Float64}
    member::Int                          # residual rows of the particle: `rr`, `RL` where `have` says so
    have::Vector{Int}
    rr::Vector{Float64}
    RL::Matrix{Float64}
    dq::Matrix{Float64}
    pts::Vector{_PfPoint}
    g::Vector{Float64}                   # gradient, step, S b, and the two triangular solutions
    step::Vector{Float64}
    Sb::Vector{Float64}
    u::Vector{Float64}
    w::Vector{Float64}
    tmp::Vector{Float64}
    A::Matrix{Float64}
end
const _PF_BLOCK = 32
function _PfWork(R::_PfRules, lean::_LeanWork, id::Int)
    nv, kp, f = size(R.DA, 2), R.kp, zeros
    two = R.two ? 1 : 0
    _PfWork(id, lean, f(nv, _PF_BLOCK), f(two * R.ns, _PF_BLOCK), f(R.nd, _PF_BLOCK), f(two * R.nd * R.k, _PF_BLOCK), f(0, 0), f(0, 0), f(R.nd), f(R.k * (R.k + 1) ÷ 2), 0,
            zeros(Int, R.nw), f(R.nw), f(kp, two * R.nw), f(kp, 0), _PfPoint[], f(kp), f(kp), f(kp), f(kp), f(kp), f(kp), f(kp, R.k))
end

# ------------------------------------------------------------------------------------------------ short loops
# y[1:n] += A[:, columns] c, four columns at a time; column j of A begins after `at + (j - 1) lda`
@inline function _pf_gemv!(y::Vector{Float64}, n::Int, A::Matrix{Float64}, at::Int, lda::Int, c::Vector{Float64}, nc::Int)
    j = 0
    @inbounds while j + 4 <= nc
        a1, a2, a3, a4 = at + j * lda, at + (j + 1) * lda, at + (j + 2) * lda, at + (j + 3) * lda
        x1, x2, x3, x4 = c[j+1], c[j+2], c[j+3], c[j+4]
        @simd ivdep for i in 1:n
            y[i] = muladd(A[a4+i], x4, muladd(A[a3+i], x3, muladd(A[a2+i], x2, muladd(A[a1+i], x1, y[i]))))
        end
        j += 4
    end
    @inbounds while j < nc
        a1, x1 = at + j * lda, c[j+1]
        @simd ivdep for i in 1:n; y[i] = muladd(A[a1+i], x1, y[i]); end
        j += 1
    end
    nothing
end
@inline function _pf_axpy!(y::Array{Float64}, yo::Int, A::Array{Float64}, ao::Int, x::Float64, ::Val{KP}) where {KP}
    @inbounds @simd ivdep for i in 1:KP; y[yo+i] = muladd(A[ao+i], x, y[yo+i]); end
end
# y[yo+1:yo+KP] += s A x: `nc` columns of A, `lda` apart from `ao` on, x every `inc` numbers from `xo` on; four columns at a time
@inline function _pf_add!(y::Array{Float64}, yo::Int, A::Array{Float64}, ao::Int, lda::Int, x::Array{Float64}, xo::Int, inc::Int, nc::Int, s::Float64, ::Val{KP}) where {KP}
    j = 0
    @inbounds while j + 4 <= nc
        a1 = ao + j * lda; a2 = a1 + lda; a3 = a2 + lda; a4 = a3 + lda
        q = xo + j * inc
        x1, x2, x3, x4 = s * x[q], s * x[q+inc], s * x[q+2inc], s * x[q+3inc]
        @simd ivdep for i in 1:KP
            y[yo+i] = muladd(A[a4+i], x4, muladd(A[a3+i], x3, muladd(A[a2+i], x2, muladd(A[a1+i], x1, y[yo+i]))))
        end
        j += 4
    end
    @inbounds while j < nc
        a1, x1 = ao + j * lda, s * x[xo+j*inc]
        @simd ivdep for i in 1:KP; y[yo+i] = muladd(A[a1+i], x1, y[yo+i]); end
        j += 1
    end
    nothing
end
@inline function _pf_dot(x::Array{Float64}, xo::Int, y::Array{Float64}, yo::Int, ::Val{KP}) where {KP}
    s = 0.0
    @inbounds @simd for i in 1:KP; s += x[xo+i] * y[yo+i]; end
    s
end
# y = A x for the first k columns of a (KP, k) block
@inline function _pf_mul!(y::Vector{Float64}, A::Array{Float64}, ao::Int, x::Vector{Float64}, k::Int, v::Val{KP}) where {KP}
    @inbounds @simd for i in 1:KP; y[i] = 0.0; end
    _pf_add!(y, 0, A, ao, KP, x, 1, 1, k, 1.0, v)
end

"`A = U U'` with U upper triangular (A symmetric, (KP, k), overwritten; only its upper triangle is read); `di` the inverse of the diagonal (NaN where A is not positive definite). Then inv(U)' is the lower triangular factor of inv(A)."
@inline function _pf_factor!(A::Matrix{Float64}, U::Matrix{Float64}, di::Vector{Float64}, k::Int, v::Val{KP}) where {KP}
    @inbounds for j in k:-1:1
        o = (j - 1) * KP
        # the first eight rows are enough for the first eight columns
        j <= 8 ? _pf_add!(A, o, U, j * KP, KP, U, j * KP + j, KP, k - j, -1.0, Val(8)) : _pf_add!(A, o, U, j * KP, KP, U, j * KP + j, KP, k - j, -1.0, v)
        x = A[j, j]
        q = 1 / (x > 0 ? sqrt(x) : NaN)
        di[j] = q
        for i in 1:KP; U[o+i] = ifelse(i <= j, A[o+i] * q, 0.0); end
    end
end
# U y = g (y; g is overwritten)
@inline function _pf_solve1!(y::Vector{Float64}, g::Vector{Float64}, U::Matrix{Float64}, di::Vector{Float64}, k::Int, v::Val{KP}) where {KP}
    @inbounds for j in k:-1:1
        t = g[j] * di[j]
        y[j] = t
        j <= 8 ? _pf_axpy!(g, 0, U, (j - 1) * KP, -t, Val(8)) : _pf_axpy!(g, 0, U, (j - 1) * KP, -t, v)
    end
end
# U' x = y
@inline function _pf_solve2!(x::Vector{Float64}, y::Vector{Float64}, U::Matrix{Float64}, di::Vector{Float64}, k::Int, v::Val{KP}) where {KP}
    @inbounds @simd for i in 1:KP; x[i] = 0.0; end
    @inbounds for j in 1:k
        x[j] = (y[j] - (j <= 8 ? _pf_dot(U, (j - 1) * KP, x, 0, Val(8)) : _pf_dot(U, (j - 1) * KP, x, 0, v))) * di[j]
    end
end
"The lower triangular factor of inv(A) from `_pf_factor!`, at `L[at+1:at+KP*k]`."
@inline function _pf_lower!(L::Array{Float64}, at::Int, U::Matrix{Float64}, di::Vector{Float64}, k::Int, v::Val{KP}) where {KP}
    @inbounds for c in 1:k
        o = at + (c - 1) * KP
        @simd for i in 1:KP; L[o+i] = 0.0; end
        L[o+c] = di[c]
        for i in c+1:k; L[o+i] = -_pf_dot(U, (i - 1) * KP, L, o, v) * di[i]; end
    end
end

# ------------------------------------------------------------------------------------------------ the block of particles
function _pf_block!(w::_PfWork, R::_PfRules, O::_PfObs, S::Matrix{Float64}, X1::Matrix{Float64}, ids::AbstractVector{Int})
    B, ns = length(ids), R.ns
    size(w.R0, 1) == O.pp || (w.R0 = zeros(O.pp, _PF_BLOCK); w.HL = zeros(R.two ? O.pp * R.k : 0, _PF_BLOCK))
    if isempty(w.pts) || size(w.pts[1].Jt, 2) != O.p
        w.pts = [_PfPoint(R.k, R.kp, O.p, O.pp) for _ in 1:4]
    end
    v = w.v
    @inbounds for (b, n) in enumerate(ids)
        for i in 1:ns; v[i, b] = S[n, i]; end
        if R.two
            for i in 1:ns; w.x1[i, b] = X1[n, i]; end
            for j in eachindex(R.pa); v[ns+j, b] = w.x1[R.pa[j], b] * w.x1[R.pb[j], b]; end
        end
        for i in 1:R.nd; w.D0[i, b] = R.dc[i]; end
        for i in 1:O.pp; w.R0[i, b] = O.y[i]; end
    end
    V = view(v, :, 1:B)
    mul!(view(w.D0, :, 1:B), R.DA, V, 1.0, 1.0)
    mul!(view(w.R0, :, 1:B), O.HA, V, -1.0, 1.0)
    if R.two
        @inbounds for b in 1:B
            @simd for i in 1:R.nd*R.k; w.DL[i, b] = R.DZ[i]; end
            @simd for i in 1:O.pp*R.k; w.HL[i, b] = O.HZ[i]; end
        end
        x1 = view(w.x1, :, 1:B)
        mul!(view(w.DL, :, 1:B), R.DZs, x1, 1.0, 1.0)
        mul!(view(w.HL, :, 1:B), O.HZs, x1, 1.0, 1.0)
    end
    nothing
end

# the residuals of the wedge equations at the current point
struct _PfInputs
    w::_PfWork
    R::_PfRules
    b::Int
    z::Vector{Float64}
end
@inline function _pf_row!(w::_PfWork, R::_PfRules, b::Int, s::Int)          # row s of the particle: its value without shocks and, at order 2, its derivatives there
    @inbounds begin
        w.have[s] == w.member && return
        w.have[s] = w.member
        if R.lcp
            w.rr[s] = w.D0[s, b]
        else
            t = R.rc[s]
            @simd for q in axes(R.RA, 1); t += R.RA[q, s] * w.v[q, b]; end
            w.rr[s] = t
        end
        if R.two
            _pf_slopes!(w, R, b, s)
        end
    end
end
@inline function _pf_slopes!(w::_PfWork, R::_PfRules, b::Int, s::Int)
    KP, o = R.kp, (s - 1) * R.kp
    @inbounds @simd for i in 1:KP; w.RL[o+i] = R.RZ[o+i]; end
    KP == 8 ? _pf_add!(w.RL, o, R.RZs, o * R.ns, KP, w.x1, (b - 1) * R.ns + 1, 1, R.ns, 1.0, Val(8)) :
    KP == 16 ? _pf_add!(w.RL, o, R.RZs, o * R.ns, KP, w.x1, (b - 1) * R.ns + 1, 1, R.ns, 1.0, Val(16)) :
               _pf_add!(w.RL, o, R.RZs, o * R.ns, KP, w.x1, (b - 1) * R.ns + 1, 1, R.ns, 1.0, Val(KP))
end
function _lean_residuals!(l::_LeanWork, src::_PfInputs, ix::Vector{Int})
    w, R, z, k = src.w, src.R, src.z, src.R.k
    @inbounds for s in ix
        l.have[s] == l.member && continue
        l.have[s] = l.member
        _pf_row!(w, R, src.b, s)
        t = w.rr[s]
        if R.two
            @simd for c in 1:k; t += w.RL[c, s] * z[c]; end
            for c in 1:k
                u = 0.0
                @simd for i in 1:k; u += R.RQ[i, c, s] * z[i]; end
                t += 0.5 * u * z[c]
            end
        else
            @simd for c in 1:k; t += R.RZ[c, s] * z[c]; end
        end
        l.r[s] = t
    end
end

"Value of the point `E` (its `z` given) for particle `b` of the block: true where the solver finds a solution without its complete search."
function _pf_eval!(E::_PfPoint, w::_PfWork, h, R::_PfRules, O::_PfObs, b::Int)
    k, nd, z, d = R.k, R.nd, E.z, w.d
    @inbounds begin
        E.phi, E.fl, E.c = Inf, false, 0.0
        o = (b - 1) * nd
        @simd ivdep for i in 1:nd; d[i] = w.D0[o+i]; end
        if R.two
            _pf_gemv!(d, nd, w.DL, (b - 1) * nd * k, nd, z, k)
            q = 0
            for c in 1:k, a in 1:c; w.zz[q+=1] = z[a] * z[c]; end
            _pf_gemv!(d, nd, R.DQ, 0, nd, w.zz, q)
        else
            _pf_gemv!(d, nd, R.DZ, 0, nd, z, k)
        end
        l = w.lean
        code = _pf_search!(l, h, R, d, _PfInputs(w, R, b, z))
        code == 2 && (code = _pf_exact!(w, h, R, b, z))
        e = l.e
        code == 1 || return false
        # the series
        pp, r = O.pp, E.r
        o = (b - 1) * pp
        @simd ivdep for i in 1:pp; r[i] = 0.0; end
        if R.two
            _pf_gemv!(r, pp, w.HL, (b - 1) * pp * k, pp, z, k)
            _pf_gemv!(r, pp, O.HQ, 0, pp, w.zz, length(w.zz))
        else
            _pf_gemv!(r, pp, O.HZ, 0, pp, z, k)
        end
        if e !== nothing
            for (q, s) in enumerate(e.ix)
                t, a = l.x[q], (s - 1) * pp
                @simd ivdep for i in 1:pp; r[i] = muladd(O.V[a+i], t, r[i]); end
            end
        end
        phi = 0.0
        @simd ivdep for i in 1:pp; r[i] = w.R0[o+i] - r[i]; end
        @simd for i in 1:pp; phi += r[i] * r[i]; end
        @simd for i in 1:R.kp; phi += z[i] * z[i]; end
        phi *= 0.5
        isfinite(phi) || return false
        E.phi, E.e = phi, e
        # the side of the bound in the current period and the margin to the other one
        path = d
        if e !== nothing
            path, x, m, T = l.g, l.x, length(e.ix), R.lcp ? R.nw : h.T
            big, fl = 1.0, false
            for q in 1:m; big = max(big, abs(x[q])); end
            for q in 1:m; (e.ix[q] - 1) % T == 0 && (R.lcp ? x[q] : abs(x[q])) > 1e-9 * big && (fl = true); end
            E.fl = fl
        end
        f, sign_ = R.side[E.fl ? 2 : 1]
        E.c = f == 0 ? l.x[1] : sign_ * path[R.first[f]]
    end
    true
end
_pf_search!(l::_LeanWork, h::ObcHORegime, R::_PfRules, d, src) = _lean_search!(l, h, R.rules, d, src)
_pf_search!(l::_LeanWork, h::ObcHO, R::_PfRules, d, src) = _lean_lcp!(l, h, d)

"A point with a value of a condition close to a tie: the conditions as they are written (`_hor_solve!`)."
function _pf_exact!(w::_PfWork, h::ObcHORegime, R::_PfRules, b::Int, z::Vector{Float64})
    R.general[] isa Function && (R.general[] = R.general[]())
    m, l, k = R.general[]::_OpfModel{ObcHORegime}, w.lean, R.k
    all_ = collect(1:R.nw)
    l.member += 1
    _lean_residuals!(l, _PfInputs(w, R, b, z), all_)
    # the condition variables: rows of the general model, whose `A` has the coefficients of y1 and of last period's total
    P, n, ns = m.p + m.nw, h.n, h.ns
    rows = P+1:m.p+m.np
    y = m.c[rows]
    blocks = h.order == 2 ? 4 : 3
    place = Dict((a, b) => j for (j, (a, b)) in enumerate(zip(R.pa, R.pb)))
    for j in eachindex(m.ia)
        if m.ib[j] == 0
            q, v = divrem(m.ia[j] - 1, n)
            i = findfirst(==(v + 1), h.sv)
            (q == 0 || q == blocks - 1) && i !== nothing && (y .+= view(m.A, rows, j) .* w.v[i, b])
        else
            q = (findfirst(==(m.ia[j]), h.sv), findfirst(==(m.ib[j]), h.sv))
            y .+= view(m.A, rows, j) .* w.v[ns+place[q], b]
        end
    end
    for c in 1:k
        y .+= view(m.FL0, rows, c) .* z[c]
        if R.two
            for a in 1:ns; y .+= view(m.FLs, rows .+ (c - 1) * m.nr, a) .* (w.x1[a, b] * z[c]); end
            for a in 1:c; y .+= view(m.F2, rows, _opf_pair(a, c)) .* (z[a] * z[c]); end
        end
    end
    W, good = zeros(R.nw, 1), Vector{Bool}(undef, 1)
    _hor_solve!(W, good, h, reshape(l.r[all_], :, 1), reshape(y, :, 1))
    l.e = nothing
    good[1] || return 0
    e = _lean_solution!(l, h, R.rules, view(W, :, 1), w.d)
    e === nothing && any(!iszero, W) && return 0
    l.e = e
    1
end
_pf_exact!(w::_PfWork, h::ObcHO, R::_PfRules, b::Int, z::Vector{Float64}) = 0

"The derivatives at the point `E` that was evaluated last (order 1: those of its regime)."
function _pf_complete!(E::_PfPoint, w::_PfWork, R::_PfRules, O::_PfObs, b::Int, v::Val{KP}, margin::Bool=true) where {KP}
    if !R.two
        E.set = _pf_set!(w, R, O, E.e, v)
        return nothing
    end
    k, z, e, Jt, VF = R.k, E.z, E.e, E.Jt, E.Jt
    m = e === nothing ? 0 : length(e.ix)
    size(w.dq, 2) < m && (w.dq = zeros(KP, max(m, 16)))
    dq, tmp = w.dq, w.tmp
    @inbounds begin
        for q in 1:m
            s = e.ix[q]
            _pf_row!(w, R, b, s)
            _pf_mul!(tmp, R.RQ, (s - 1) * KP * k, z, k, v)
            @simd ivdep for i in 1:KP; dq[i, q] = w.RL[i, s] + tmp[i]; end
        end
        m == 0 || (VF = _pf_effect!(w, O, e::_LeanFactor))
        for a in 1:O.p
            c0 = (a - 1) * KP
            for c in 1:k; Jt[c, a] = w.HL[(c-1)*O.pp+a, b]; end
            for c in k+1:KP; Jt[c, a] = 0.0; end
            _pf_add!(Jt, c0, O.HQs, c0 * k, KP, z, 1, 1, k, 1.0, v)
            m == 0 || _pf_add!(Jt, c0, dq, 0, KP, VF, a, O.p, m, 1.0, v)
        end
        margin && _pf_margin!(E.b, tmp, w, R, b, z, e, E.fl, dq, v)
        A = w.A
        fill!(A, 0.0)
        for c in 1:k
            A[c, c] = 1.0
            o = (c - 1) * KP
            c <= 8 ? _pf_add!(A, o, Jt, 0, KP, Jt, c, KP, O.p, 1.0, Val(8)) : _pf_add!(A, o, Jt, 0, KP, Jt, c, KP, O.p, 1.0, v)
        end
        _pf_factor!(A, E.U, E.di, k, v)
    end
    nothing
end
"Order 2: the wedges' effect on the series per unit of the residuals, by regime."
@inline function _pf_effect!(w::_PfWork, O::_PfObs, e::_LeanFactor)
    sets = _pf_kept(w, O, e.id + 1)
    got = @inbounds sets[e.id+1]
    got === nothing || return got::Matrix{Float64}
    sets[e.id+1] = O.V[1:O.p, e.ix] * e.X
end
@inline function _pf_kept(w::_PfWork, O::_PfObs, n::Int)
    sets = O.sets[w.id]
    if O.cleared[w.id] != w.lean.cleared
        empty!(sets)
        O.cleared[w.id] = w.lean.cleared
    end
    while length(sets) < n; push!(sets, nothing); end
    sets
end
# gradient of the margin of side `fl`; `dq`: the derivatives of the residuals of the wedge equations
@inline function _pf_margin!(out::Vector{Float64}, tmp, w::_PfWork, R::_PfRules, b::Int, z, e, fl::Bool, dq::Matrix{Float64}, v::Val{KP}) where {KP}
    f, sign_ = R.side[fl ? 2 : 1]
    @inbounds begin
        @simd for i in 1:KP; out[i] = 0.0; end
        if f > 0
            row = R.first[f]
            R.two && _pf_mul!(out, R.DQ1, (f - 1) * KP * R.k, z, R.k, v)
            for c in 1:R.k; out[c] += R.two ? w.DL[(c-1)*R.nd+row, b] : R.DZ[row, c]; end
            e === nothing || for q in eachindex(e.ix); _pf_axpy!(out, 0, dq, (q - 1) * KP, e.K[row, q], v); end
        elseif e !== nothing && e.ix[1] == 1
            for q in eachindex(e.ix); _pf_axpy!(out, 0, dq, (q - 1) * KP, e.X[1, q], v); end
        end
        @simd for i in 1:KP; out[i] *= sign_; end
    end
end

function _pf_set!(w::_PfWork, R::_PfRules, O::_PfObs, e::Union{Nothing,_LeanFactor}, v::Val{KP}) where {KP}
    id = e === nothing ? 1 : e.id + 1
    sets = _pf_kept(w, O, id)
    got = @inbounds sets[id]
    got === nothing || return got::_PfSet
    k, m = R.k, e === nothing ? 0 : length(e.ix)
    dq, Jt = e === nothing ? zeros(KP, 0) : R.RZ[:, e.ix], copy(O.HZt)
    VF = e === nothing ? zeros(O.p, 0) : O.V[1:O.p, e.ix] * e.X
    mul!(Jt, dq, VF', 1.0, 1.0)
    A, U, di = zeros(KP, k), zeros(KP, k), zeros(KP)
    mul!(view(A, 1:k, :), view(Jt, 1:k, :), view(Jt, 1:k, :)')
    for c in 1:k; A[c, c] += 1.0; end
    _pf_factor!(A, U, di, k, v)
    Lc = zeros(KP, k)
    _pf_lower!(Lc, 0, U, di, k, v)
    C = Lc * Lc[1:k, :]'
    bs, Sb, s = zeros(KP, 2), zeros(KP, 2), zeros(2)
    b1, t = zeros(KP), zeros(KP)
    for i in 1:2
        _pf_margin!(b1, t, w, R, 1, t, e, i == 2, dq, v)
        bs[:, i] = b1
        mul!(view(Sb, :, i), C, view(b1, 1:k))
        s[i] = sqrt(max(dot(view(Sb, :, i), b1), 1e-300))
    end
    sets[id] = _PfSet(Jt, VF, C, Lc, bs, Sb, s, sum(log, view(di, 1:k)))
end

"The linearised problem at the point `E`: the gradient, the step to the mode and S b in `w`; returns `(sqrt(b' S b), margin at the mode, d' A d, d' b)`."
@inline function _pf_gauss!(w::_PfWork, R::_PfRules, O::_PfObs, E::_PfPoint, v::Val{KP}) where {KP}
    k, g, st, Sb = R.k, w.g, w.step, w.Sb
    @inbounds begin
        @simd for i in 1:KP; g[i] = E.z[i]; end
        if R.two
            Jt = E.Jt
            _pf_add!(g, 0, Jt, 0, KP, E.r, 1, 1, O.p, -1.0, v)
            u, y, t = w.u, w.w, w.tmp
            @simd for i in 1:KP; t[i] = g[i]; end
            _pf_solve1!(u, t, E.U, E.di, k, v)
            @simd for i in 1:KP; t[i] = E.b[i]; end
            _pf_solve1!(y, t, E.U, E.di, k, v)
            dd = _pf_dot(u, 0, u, 0, v); db = -_pf_dot(u, 0, y, 0, v); ss = _pf_dot(y, 0, y, 0, v)
            _pf_solve2!(st, u, E.U, E.di, k, v)
            @simd for i in 1:KP; st[i] = -st[i]; end
            _pf_solve2!(Sb, y, E.U, E.di, k, v)
            return sqrt(max(ss, 1e-300)), E.c + db, dd, db
        end
        T = E.set
        _pf_add!(g, 0, T.Jt, 0, KP, E.r, 1, 1, O.p, -1.0, v)
        _pf_mul!(st, T.C, 0, g, k, v)
        o = E.fl ? KP : 0
        dd = db = 0.0
        @simd for i in 1:KP
            dd += st[i] * g[i]
            Sb[i] = T.Sb[o+i]
        end
        @simd for i in 1:KP; st[i] = -st[i]; end
        @simd for i in 1:KP; db += st[i] * T.b[o+i]; end
        return T.s[E.fl ? 2 : 1], E.c + db, dd, db
    end
end

# ------------------------------------------------------------------------------------------------ the search
"What the search found for every particle and side: log evidence, mean, and the covariance as C - gamma Sb Sb' with C = Lc Lc' (order 1: of the regime `set`)."
struct _PfFound
    logZ::Matrix{Float64}
    mean::Array{Float64,3}
    Sb::Array{Float64,3}
    gamma::Matrix{Float64}
    set::Matrix{_PfSet}
    U::Matrix{Float64}                   # order 2: the factors of the precisions (KP k, 2 N) and the inverses of their diagonals
    di::Matrix{Float64}
end
_PfFound(R::_PfRules, N::Int) = _PfFound(zeros(2, N), zeros(R.kp, 2, N), zeros(R.kp, 2, N), zeros(2, N), fill(_PF_NOSET, 2, R.two ? 0 : N),
                                         zeros(R.kp * R.k, R.two ? 2N : 0), zeros(R.kp, R.two ? 2N : 0))

"`_opf_sides!` for the particles `ids`."
function _pf_sides!(F::_PfFound, w::_PfWork, h, R::_PfRules, O::_PfObs, S::Matrix{Float64}, X1::Matrix{Float64}, ids::Vector{Int}, const_::Float64, iterations::Int, v::Val{KP}) where {KP}
    k = R.k
    for a in 1:_PF_BLOCK:length(ids)
        block = view(ids, a:min(a + _PF_BLOCK - 1, length(ids)))
        _pf_block!(w, R, O, S, X1, block)
        for (b, n) in enumerate(block)
            _pf_one!(F, w, h, R, O, b, n, const_, iterations, v)
        end
    end
end
function _pf_one!(F::_PfFound, w::_PfWork, h, R::_PfRules, O::_PfObs, b::Int, n::Int, const_::Float64, iterations::Int, v::Val{KP}) where {KP}
    k, pts = R.k, w.pts
    E0, E, Et, spare = pts[1], pts[1], pts[2], pts[3]
    st, Sb = w.step, w.Sb
    w.member += 1
    @inbounds begin
        F.logZ[1, n] = F.logZ[2, n] = -Inf
        # mode without the bound
        P, o = Et, (b - 1) * O.pp
        fill!(P.z, 0.0)
        for _ in 1:(R.two ? 3 : 1)
            r = P.r
            if R.two
                q = 0
                for c in 1:k, a in 1:c; w.zz[q+=1] = P.z[a] * P.z[c]; end
                @simd for i in 1:O.pp; r[i] = 0.0; end
                _pf_gemv!(r, O.pp, w.HL, (b - 1) * O.pp * k, O.pp, P.z, k)
                _pf_gemv!(r, O.pp, O.HQ, 0, O.pp, w.zz, q)
                @simd ivdep for i in 1:O.pp; r[i] = w.R0[o+i] - r[i]; end
            else
                @simd ivdep for i in 1:O.pp; r[i] = w.R0[o+i]; end
            end
            P.fl, P.c, P.e = false, 0.0, nothing
            _pf_complete!(P, w, R, O, b, v, false)
            _pf_gauss!(w, R, O, P, v)
            @simd ivdep for i in 1:KP; P.z[i] += st[i]; end
        end
        copyto!(E0.z, P.z)
        found = _pf_eval!(E0, w, h, R, O, b)
        for frac in (0.5, 0.25, 0.0)                                       # no model solution there: start closer to zero shocks
            found && break
            @simd ivdep for i in 1:KP; E0.z[i] = P.z[i] * frac; end
            found = _pf_eval!(E0, w, h, R, O, b)
        end
        found || return
        _pf_complete!(E0, w, R, O, b, v)
        best = E0.phi
        for side in 1:2
            binding = side == 2
            E, Et, spare = E0, pts[2], pts[3]
            have = E.fl == binding
            if !have                                                       # start on this side: move across the bound, in the metric of the linearised problem
                nb = 0.0
                if R.two
                    @simd for i in 1:KP; nb += E.b[i]^2; end
                else
                    c = E.fl ? KP : 0
                    @simd for i in 1:KP; nb += E.set.b[c+i]^2; end
                end
                dist = abs(E.c) / max(sqrt(nb), 1e-300)
                0.5 * dist^2 < best + 20 || continue                       # no mass there: squared distance to the bound under the prior
                for push_ in (0.1, 0.5, 2.0, 5.0)
                    s, = _pf_gauss!(w, R, O, E, v)
                    fac, bad = (E.c / s + push_) / s, false
                    for i in 1:KP
                        x = E.z[i] - Sb[i] * fac
                        bad |= !(abs(x) <= 40)
                        Et.z[i] = x
                    end
                    (bad || !_pf_eval!(Et, w, h, R, O, b)) && break
                    _pf_complete!(Et, w, R, O, b, v)
                    E, Et = Et, E === E0 ? spare : E
                    E.fl == binding && (have = true; break)
                end
                have || continue
            end
            # constrained Gauss-Newton on this side
            alpha, conv = 1.0, false
            for _ in 1:iterations
                s, cm, dd, db = _pf_gauss!(w, R, O, E, v)
                lift = max(0.02 * s - cm, 0.0) / (s * s)
                len2 = dd + 2 * lift * db + (lift * s)^2                   # d' A d of the lifted step
                len2 < 0.02 && (conv = true)
                (len2 >= 0.02 && alpha > 0.02) || break
                @simd ivdep for i in 1:KP; Et.z[i] = E.z[i] + alpha * (st[i] + Sb[i] * lift); end
                if _pf_eval!(Et, w, h, R, O, b) && Et.phi < E.phi && Et.fl == binding
                    _pf_complete!(Et, w, R, O, b, v)
                    E, Et = Et, E === E0 ? spare : E
                    alpha = min(1.0, 2 * alpha)
                else
                    alpha *= 0.35
                end
            end
            best = min(best, E.phi)
            s, cm, dd, _ = _pf_gauss!(w, R, O, E, v)
            delta = cm / s
            lPhi = _opf_logcdf(delta)
            ld = 0.0
            if R.two
                for i in 1:k; ld += log(E.di[i]); end
            else
                ld = E.set.ld
            end
            lz = -E.phi + (conv ? 0.5 * dd + lPhi : 0.0) + ld
            lam = exp(-0.5 * delta^2 - 0.5 * _SF_LOG2PI - lPhi)
            shr = clamp(lam * (lam + delta), 0.0, 0.999)
            fin = isfinite(lz)
            for i in 1:KP
                x = conv ? E.z[i] + st[i] + Sb[i] * (lam / s) : E.z[i]     # not converged: around the best point found
                fin &= isfinite(x)
                F.mean[i, side, n] = x
            end
            fin || continue
            F.logZ[side, n] = lz + const_
            F.gamma[side, n] = conv ? shr / (s * s) : 0.0
            for i in 1:KP; F.Sb[i, side, n] = Sb[i]; end
            if R.two
                c = 2(n - 1) + side
                copyto!(F.U, (c - 1) * KP * k + 1, E.U, 1, KP * k)
                for i in 1:KP; F.di[i, c] = E.di[i]; end
            else
                F.set[side, n] = E.set
            end
        end
    end
    nothing
end

# ------------------------------------------------------------------------------------------------ the draws
"The lower triangular factor of scale^2 (C - gamma Sb Sb') of particle `n` and `side` (columns of KP, at `L[at+1:...]`), the inverse of its diagonal and the sum of its logs; false: not positive definite."
@inline function _pf_covfactor!(L::Matrix{Float64}, di::Matrix{Float64}, c::Int, F::_PfFound, R::_PfRules, n::Int, scale::Float64, x::Vector{Float64}, v::Val{KP}) where {KP}
    k, at = R.k, (c - 1) * KP * R.k
    @inbounds begin
        if !isfinite(F.logZ[c, n])                                         # nothing found: standard normals, never drawn from
            for i in 1:KP*k; L[at+i] = 0.0; end
            for i in 1:k; L[at+(i-1)*KP+i] = scale; di[i, c] = 1 / scale; end
            return true, k * log(scale)
        end
        if R.two
            q = 2(n - 1) + c
            _pf_lower_at!(L, at, F.U, (q - 1) * KP * k, F.di, (q - 1) * KP, k, v)
        else
            Lc = F.set[c, n].Lc
            @simd ivdep for i in 1:KP*k; L[at+i] = Lc[i]; end
        end
        g = sqrt(F.gamma[c, n])
        @simd for i in 1:KP; x[i] = g * F.Sb[i, c, n]; end
        p, fine = 1.0, true
        for j in 1:k                                                       # rank-one change of the factor
            o = at + (j - 1) * KP
            a, y = L[o+j], x[j]
            t = (a - y) * (a + y)
            fine &= t > 0
            q = sqrt(max(t, 0.0))
            co, si = q / a, y / a
            ci = 1 / co
            @simd ivdep for i in 1:KP
                l = (L[o+i] - si * x[i]) * ci
                x[i] = co * x[i] - si * l
                L[o+i] = l * scale
            end
            for i in 1:j-1; L[o+i] = 0.0; x[i] = 0.0; end
            x[j] = 0.0
            L[o+j] = q * scale
            p *= q * scale
            di[j, c] = 1 / (q * scale)
        end
        ld = log(p)
        isfinite(ld) || (ld = 0.0; for j in 1:k; ld -= log(di[j, c]); end)
        return fine, ld
    end
end
@inline function _pf_lower_at!(L::Matrix{Float64}, at::Int, U::Matrix{Float64}, uo::Int, di::Matrix{Float64}, dio::Int, k::Int, v::Val{KP}) where {KP}
    @inbounds for c in 1:k
        o = at + (c - 1) * KP
        @simd for i in 1:KP; L[o+i] = 0.0; end
        L[o+c] = di[dio+c]
        for i in c+1:k; L[o+i] = -_pf_dot(U, uo + (i - 1) * KP, L, o, v) * di[dio+i]; end
    end
end

"`_opf_draw!` for the particles `cols`: the shocks `z` (N, k), their log densities `lp` and `lq`; ancestors in ascending order share their factors."
function _pf_draw!(z::Matrix{Float64}, lp, lq_, bad, cols::UnitRange{Int}, anc, comp, F::_PfFound, R::_PfRules, mix::Matrix{Float64}, eta::Matrix{Float64}, chi::Vector{Float64},
                   dof::Float64, scale::Float64, v::Val{KP}) where {KP}
    k = R.k
    L, di, x, t, e = zeros(KP, 2k), zeros(KP, 2), zeros(KP), zeros(KP), zeros(KP)
    ld1 = ld2 = 0.0
    cg = isfinite(dof) ? SpecialFunctions.loggamma(0.5 * (dof + k)) - SpecialFunctions.loggamma(0.5 * dof) - 0.5 * k * log(dof * pi) : -0.5 * k * _SF_LOG2PI
    last_, fine = 0, true
    @inbounds for n in cols
        a = anc[n]
        if a != last_
            f1, ld1 = _pf_covfactor!(L, di, 1, F, R, a, scale, t, v)
            f2, ld2 = _pf_covfactor!(L, di, 2, F, R, a, scale, t, v)
            fine, last_ = f1 & f2, a
        end
        fine || (bad[n] = true)
        c = comp[n]
        if c < 3
            q = 1 / sqrt(chi[n])
            @simd for i in 1:KP; x[i] = F.mean[i, c, a]; end
            for j in 1:k; _pf_axpy!(x, 0, L, ((c - 1) * k + j - 1) * KP, eta[j, n] * q, v); end
        else
            for i in 1:k; x[i] = eta[i, n]; end
            for i in k+1:KP; x[i] = 0.0; end
        end
        s = _pf_dot(x, 0, x, 0, v)
        for i in 1:k; z[n, i] = x[i]; end
        l0 = -0.5 * s - 0.5 * k * _SF_LOG2PI
        lp[n] = l0
        q3 = log(mix[3, a]) + l0
        q1 = _pf_component(mix[1, a], ld1, x, t, F, L, di, 1, a, k, cg, dof, v)
        q2 = _pf_component(mix[2, a], ld2, x, t, F, L, di, 2, a, k, cg, dof, v)
        mx = max(q1, q2, q3)
        lq_[n] = mx + log((q1 == mx ? 1.0 : exp(q1 - mx)) + (q2 == mx ? 1.0 : exp(q2 - mx)) + (q3 == mx ? 1.0 : exp(q3 - mx)))
    end
    nothing
end
@inline function _pf_component(share::Float64, ld::Float64, x, t, F::_PfFound, L, di, c::Int, a::Int, k::Int, cg::Float64, dof::Float64, v::Val{KP}) where {KP}
    share > 0 || return -Inf
    @inbounds begin
        @simd ivdep for i in 1:KP; t[i] = x[i] - F.mean[i, c, a]; end
        e2 = 0.0
        for j in 1:k
            y = t[j] * di[j, c]
            e2 += y * y
            _pf_axpy!(t, 0, L, ((c - 1) * k + j - 1) * KP, -y, v)
        end
        log(share) + cg - ld - (isfinite(dof) ? 0.5 * (dof + k) * log1p(e2 / dof) : 0.5 * e2)
    end
end

# ------------------------------------------------------------------------------------------------ the filter
"Whether `obc_particle_filter` can run on the numbers it needs only."
function _pf_lean(tr::NewsTransition, k::Int)
    h = tr.h
    r = tr.rules::_NewsRules
    _sf_lean_on() && h.nc == 1 && h.order <= 2 && !_sf_cubature(h) && r.ok && (h isa ObcHO || r.fun !== nothing) && 1 <= k <= 64
end

"What the periods of one filter share (`_OpfRun` of the general code)."
struct _PfRun{TR<:NewsTransition,D<:SFDraws}
    trans::TR
    Y::Matrix{Float64}
    H::Matrix{Float64}
    rows::Vector{Int}
    B::Vector{Matrix{Float64}}                                       # as in `_OpfRun`: the different bases of the shocks (heteroskedastic_filter: one for each covariance matrix),
    which::Vector{Int}                                               # which of them holds in each period, and the covariance matrices
    Qs::Union{Nothing,Vector{Matrix{Float64}}}
    N::Int
    k::Int
    defensive::Float64
    blind::Float64
    dof::Float64
    scale::Float64
    iterations::Int
    threads::Int
    draws::D
    rules::Vector{_PfRules}                                          # by the basis; all of the same sizes
    works::Vector{_PfWork}
    found::_PfFound
    move::_LeanMove
    seen::Dict{Vector{Int},Tuple{_PfObs,Matrix{Float64},Float64}}    # by the basis and the series observed: the whitened series, the whitening matrix and the log of its determinant
end
function _PfRun(c::_OpfRun)
    tr = c.trans
    h = tr.h
    Rs = [_PfRules(tr, c.rows, B) for B in c.B]
    R = Rs[1]
    move = _LeanMove(tr, c.rows .- (tr.blocks - 1) * h.n, c.N, c.threads)
    _PfRun(tr, c.Y, c.H, c.rows, c.B, c.which, c.Qs, c.N, c.k, c.defensive, c.blind, c.dof, c.scale, c.iterations, c.threads, c.draws, Rs, [_PfWork(R, _LeanWork(), i) for i in 1:c.threads],
           _PfFound(R, c.N), move, Dict{Vector{Int},Tuple{_PfObs,Matrix{Float64},Float64}}())
end

"The particles after a period, by row: the state variables of the total and (order 2) of the first-order component."
struct _PfState
    S::Matrix{Float64}
    X1::Matrix{Float64}
    lW::Vector{Float64}
    log_start::Float64
end
_opf_blank(c::_PfRun) = (r = _opf_result(c.trans, c.Y, 0); r)
_opf_blank(c::_OpfRun) = _opf_result(c.trans, c.Y)
function _opf_begin(c::_PfRun, guided_start::Bool, psi::Union{Nothing,_Ahead})
    h, st = c.trans.h, _opf_begin_(c, guided_start, psi, c.Qs)
    _PfState(permutedims(st.X[(c.trans.blocks-1)*h.n.+h.sv, :]), h.order == 2 ? permutedims(st.X[h.sv, :]) : zeros(c.N, 0), st.lW, st.log_start)
end

function _pf_series(c::_PfRun, which::Int, o::Vector{Int})
    get!(c.seen, vcat(which, o)) do
        Li = Matrix(inv(cholesky(Symmetric(c.H[o, o])).L))
        _PfObs(c.rules[which], Li, o, zeros(length(o)), c.threads), Li, isempty(o) ? 0.0 : sum(log, diag(Li))
    end
end

"log psi `r` at particles by row."
function _ahead_logpsi(a::_Ahead, r::_AheadPsi, S::Matrix{Float64}, ::Val{:lean})
    N = size(S, 1)
    d = (S .- a.mean') * r.D'
    s = zeros(N)
    @inbounds for i in eachindex(r.e), n in 1:N; s[n] += (r.e[i] - d[n, i])^2; end
    l1, l2 = log1p(-a.eps), log(a.eps) + r.flat
    @inbounds for n in 1:N
        x = r.logdet - 0.5 * s[n]
        s[n] = a.eps > 0 ? _sf_logaddexp(l1 + x, l2) : x
    end
    s
end
_ahead_logpsi(a::_Ahead, t::Int, S::Matrix{Float64}, v::Val{:lean}) = (r = _ahead_at(a, t); r === nothing ? zeros(size(S, 1)) : _ahead_logpsi(a, r, S, v))

function _opf_periods!(res::ObcPFResult, c::_PfRun, first_::Int, last_::Int, st::_PfState, psi::Union{Nothing,_Ahead})
    R = c.rules[1]
    R.kp == 8 ? _pf_periods!(res, c, first_, last_, st, psi, Val(8)) : R.kp == 16 ? _pf_periods!(res, c, first_, last_, st, psi, Val(16)) :
    _pf_periods!(res, c, first_, last_, st, psi, Val(R.kp))
end
function _pf_periods!(res::ObcPFResult, c::_PfRun, first_::Int, last_::Int, st::_PfState, psi::Union{Nothing,_Ahead}, v::Val{KP}) where {KP}
    trans, Y, N, k, F, mv = c.trans, c.Y, c.N, c.k, c.found, c.move
    ns, ny = c.rules[1].ns, size(Y, 1)
    defensive, blind, Bts = c.defensive, c.blind, permutedims.(c.B)
    S, X1, lW, first_period = copy(st.S), copy(st.X1), st.lW, st.log_start
    lean = Val(:lean)
    before = psi === nothing ? Float64[] : _ahead_logpsi(psi, first_ - 1, S, lean)
    U, z, S2, X2 = zeros(N, size(c.B[1], 1)), zeros(N, k), similar(S), similar(X1)
    lev, mix, lp, lq_, lw = zeros(N), zeros(3, N), zeros(N), zeros(N), zeros(N)
    for t in first_:last_
        u0, eta, chi, u1 = draws_particle(c.draws, t - 1, k, c.dof)
        o = findall(isfinite, view(Y, :, t))
        which = c.which[t]
        R, Bt = c.rules[which], Bts[which]
        later = psi === nothing || t <= psi.gap ? nothing : _ahead_at(psi, t)
        if isempty(o) && later === nothing
            permutedims!(z, eta, (2, 1))
            mul!(U, z, Bt)
            nf = _lean_move!(mv, trans, S, X1, U, c.threads)
            psi === nothing ? copyto!(lw, lW) : (lw .= lW .- before)
        else
            y = Y[o, t]
            O, Li, logdet_ = _pf_series(c, which, o)
            q = length(o)
            if later === nothing
                O.y[1:q] = Li * (y .- R.hc[o])
            else                                                          # psi's values are further observations of the state variables
                W = zeros(q + length(later.e), q + ns)
                W[1:q, 1:q] = Li
                W[q+1:end, q+1:end] = later.D
                O = _PfObs(R, W, vcat(o, ny .+ (1:ns)), vcat(Li * y, later.e .+ later.D * psi.mean), c.threads)
            end
            const_ = logdet_ - 0.5 * O.p * _SF_LOG2PI
            _pf_search_all!(c, R, O, S, X1, lW, const_, v)
            unguided = 0.0
            @inbounds for n in 1:N
                a, b = F.logZ[1, n], F.logZ[2, n]
                l = lev[n] = _sf_logaddexp(a, b)
                if isfinite(l)
                    mix[1, n], mix[2, n], mix[3, n] = exp(a - l) * (1 - defensive), exp(b - l) * (1 - defensive), defensive
                else
                    mix[1, n], mix[2, n], mix[3, n] = 0.0, 0.0, 1.0
                    unguided += exp(lW[n])
                end
            end
            res.unguided[t] = unguided
            psi === nothing ? (lw .= lW .+ lev) : (lw .= lW .- before .+ lev)
            top = maximum(lw)
            pi_ = if isfinite(top)
                weight = exp.(lw .- top)
                (1 - blind) .* weight ./ sum(weight) .+ blind .* exp.(lW)
            else
                exp.(lW)
            end
            anc, comp = _opf_choose(pi_, mix, u0, u1)
            bad = zeros(Bool, N)
            _pf_draw_all!(c, R, z, lp, lq_, bad, anc, comp, mix, eta, chi, v)
            any(bad) && throw(EnKFError("period $t: a proposal covariance of the particle filter is not positive definite", :singular, t))
            mul!(U, z, Bt)
            _pf_gather!(S2, S, anc); _pf_gather!(X2, X1, anc)
            nf = _lean_move!(mv, trans, S2, X2, U, c.threads)
            S2, X2, S, X1 = S, X1, S2, X2
            r = zeros(N, q)
            for (j, i) in enumerate(o); @inbounds @simd for n in 1:N; r[n, j] = y[j] - mv.tp[n, ns+i]; end; end
            r = r * Li'
            cly = -0.5 * q * _SF_LOG2PI + logdet_
            s2 = lev
            fill!(s2, 0.0)
            @inbounds for j in 1:q; @simd for n in 1:N; s2[n] += r[n, j]^2; end; end
            logN = log(N)
            @inbounds for n in 1:N
                a = anc[n]
                lw[n] = lW[a] - log(pi_[a]) - 0.5 * s2[n] + cly + lp[n] - lq_[n] - logN
                psi === nothing || (lw[n] -= before[a])
            end
        end
        copyto!(S, 1, mv.tp, 1, N * ns)
        if psi !== nothing
            before = _ahead_logpsi(psi, t, S, lean)
            lw .+= before
        end
        for n in 1:N
            isfinite(lw[n]) || (lw[n] = -Inf)
        end
        if nf > 0
            lw[mv.failed] .= -Inf
            res.failed_members += nf
            push!(res.failed_periods, (t, nf))
        end
        mx = maximum(lw)
        if !isfinite(mx)
            res.LIK = Inf
            res.lik[t] = Inf
            return nothing
        end
        wn = exp.(lw .- mx)
        sw = sum(wn)
        tot = lnorm = mx + log(sw)
        if !isempty(o)                                                   # the sum of the starting weights: the likelihood of the first period with data
            tot += first_period
            first_period = 0.0
        end
        (psi !== nothing || !isempty(o) || any(==(-Inf), lw)) && (res.lik[t] = -tot)
        lW = lw .- lnorm
        wn ./= sw
        res.ess[t] = 1.0 / dot(wn, wn)
        sb = sz = 0.0
        @inbounds @simd for n in 1:N; sb += wn[n] * mv.flags[n, 1]; end
        @inbounds for i in 1:k; @simd for n in 1:N; sz += wn[n] * z[n, i]^2; end; end
        res.binding_share[t] = sb
        res.shock_size[t] = sz / k
        isfinite(sum(S)) && isfinite(sum(X1)) || (replace!(x -> isfinite(x) ? x : 0.0, S); replace!(x -> isfinite(x) ? x : 0.0, X1))
    end
    _PfState(S, X1, lW, first_period)
end
# (functions of their own: a variable that is assigned again must not be shared with a block of a loop)
function _pf_search_all!(c::_PfRun, R::_PfRules, O::_PfObs, S::Matrix{Float64}, X1::Matrix{Float64}, lW::Vector{Float64}, const_::Float64, v::Val)
    F = c.found
    _sf_blocks(c.N, c.threads) do w, cols
        ids = Int[]
        for n in cols
            F.logZ[1, n] = F.logZ[2, n] = -Inf
            lW[n] == -Inf || push!(ids, n)                        # a particle without weight has no descendants
        end
        _pf_sides!(F, c.works[w], c.trans.workers[w], R, O, S, X1, ids, const_, c.iterations, v)
    end
end
function _pf_draw_all!(c::_PfRun, R::_PfRules, z, lp, lq_, bad, anc, comp, mix, eta, chi, v::Val)
    _sf_blocks(c.N, c.threads) do _, cols
        _pf_draw!(z, lp, lq_, bad, cols, anc, comp, c.found, R, mix, eta, chi, c.dof, c.scale, v)
    end
end
function _pf_gather!(B::Matrix{Float64}, A::Matrix{Float64}, at::Vector{Int})
    @inbounds for j in axes(A, 2); @simd ivdep for i in axes(B, 1); B[i, j] = A[at[i], j]; end; end
end
