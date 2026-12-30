# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# OccBin's piecewise-linear solver for the likelihood filters, one unexpected shock at a time (default mode; Octave mode runs `simulate`).
#
# `simulate` (occbin.jl) is the definition: the same guesses, the same tests and the same error codes. What differs is what is computed:
#   * decision rules are kept with the columns of the predetermined variables only (the others are zero), one node of a tree a regime sequence
#     counted from its end (the rule of a period depends on the regimes of that and the later periods only);
#   * of a rule within a spell only the rows are computed that the path of the constraints' variables and the rule of the period before read (`_fast_rule`: all of it);
#   * a guess is tested on the path of the variables that the constraints read; beyond the last binding period that path is one product of a
#     matrix with the state;
#   * the variables themselves are computed for the accepted guess, where asked for.
# The sums have fewer terms or another order, so last digits differ from `simulate`'s (test/test_occbin_fast.jl).

const _FastRegime = Vector{Tuple{Vector{Int},Vector{Int}}}          # one constraint an entry: map_regime.m's (regime, regimestart)

"""
The matrices of a regime: `B`, `A[:, fc]` and `X0 = [C[:, sc] J D]`. The rule of a period solves `(B + A T') X = -(X0 + A C')`, `T'`, `C'` those of the
next period. `T'` has the states' columns only, so the other columns of the matrix are always `B`'s: they are eliminated once (QR), which leaves a system
of the size of the states for each rule and products for the other variables. `reduced = false`: `B`'s columns there are dependent to working precision.
"""
struct _FastMats
    B::Matrix{Float64}; Af::Matrix{Float64}; X0::Matrix{Float64}
    reduced::Bool
    Bs::Matrix{Float64}; As::Matrix{Float64}; Xs::Matrix{Float64}          # the states' system: (Bs + As T') X_s = -(Xs + As C')
    Bo::Matrix{Float64}; Ao::Matrix{Float64}; Xo::Matrix{Float64}          # the others: X_o = -(Xo + Ao C') - (Bo + Ao T') X_s
    Bn::Matrix{Float64}; An::Matrix{Float64}; Xn::Matrix{Float64}          # their rows `need`
end
"The power of two next to `x` (1 for 0)."
_size2(x::Float64) = x == 0 ? 1.0 : ldexp(1.0, clamp(exponent(x), -1000, 1000))
function _FastMats(B::Matrix{Float64}, Af::Matrix{Float64}, X0::Matrix{Float64}, sc::Vector{Int}, oc::Vector{Int}, need::Vector{Int})
    no = length(oc)
    z = zeros(0, 0)
    full() = _FastMats(B, Af, X0, false, z, z, z, z, z, z, z, z, z)
    all(isfinite, B) && all(isfinite, Af) && all(isfinite, X0) || return full()
    # Equations of very different size (1e-4 and 1e5 in one model): Q mixes them, and the small ones would keep the rounding errors of the large. Each is
    # divided by its size, a power of two, which rounds nothing. `B`, `Af` and `X0` stay as they are for the whole system.
    size_ = [_size2(max(maximum(abs, view(B, i, :); init=0.0), maximum(abs, view(Af, i, :); init=0.0))) for i in axes(B, 1)]
    Br, Ar, Xr = B ./ size_, Af ./ size_, X0 ./ size_
    Q, R = qr(Br[:, oc])
    # (the columns scaled to size 1: whether they are dependent does not hang on the variables' units)
    (no == 0 || _rcond(R ./ [(x = norm(view(R, :, j)); x == 0 ? 1.0 : x) for j in axes(R, 2)]') > 1e-12) || return full()
    U = UpperTriangular(R)
    part(M) = (Y = Q' * M; (Matrix(U \ Y[1:no, :]), Y[no+1:end, :]))
    (Bo, Bs), (Ao, As), (Xo, Xs) = part(Br[:, sc]), part(Ar), part(Xr)
    _FastMats(B, Af, X0, true, Bs, As, Xs, Bo, Ao, Xo, Bo[need, :], Ao[need, :], Xo[need, :])
end

mutable struct _OccFast
    ob::Occbin
    n::Int; ns::Int; nx::Int; k::Int; nk::Int
    sc::Vector{Int}                                  # variables with a non-zero column in some rule (the states)
    cv::Vector{Int}                                  # variables read by the constraints
    at::Vector{Int}                                  # place of a variable among them
    fc::Vector{Int}                                  # variables with a lead in some regime
    oc::Vector{Int}                                  # the variables that are not in sc
    reg::Vector{_FastMats}                           # by regime code (the last one: code 0)
    M::Matrix{Float64}; Z::Matrix{Float64}; Ys::Matrix{Float64}; zo::Vector{Float64}      # work arrays of `_fast_rule!`
    child::Vector{Int32}                             # child[code + (node << k)]: next node, 0 if not there yet; node 0 is the reference regime
    rule::Vector{Union{Nothing,Matrix{Float64}}}     # node + 1: [T[:, sc] R C], n x (ns + nx + 1), once `_fast_rule` has been asked for it
    from::Vector{NTuple{2,Int32}}                    # node + 1: (node of the next period, regime code)
    L::Vector{Float64}                               # node + 1: the rows fc of [T[:, sc] C], nf x (ns + 1) numbers each
    E::Vector{Float64}                               # node + 1: the rows (sc, cv) of R, (ns + nk) x nx numbers each
    need::Vector{Int}                                # places in oc of the variables that cv and fc read
    cg::Vector{Int}; fg::Vector{Int}                 # places of cv and of fc in [sc; oc[need]]
    G::Matrix{Float64}                               # work array: the rows [sc; oc[need]] of a rule
    W::Vector{Float64}                               # node + 1: the rows (sc, cv) of [T[:, sc] C], (ns + nk) x (ns + 1) numbers each
    tail::Matrix{Float64}                            # (nk cap) x ns: the condition variables h periods after a state, reference regime
    path::Matrix{Float64}                            # (nk cap) x 1
    y::Vector{Float64}; y1::Vector{Float64}
    cap::Int                                         # rows of the following: a multiple of 64, so that a column is a run of whole words (`nw`)
    nw::Int
    hist::Vector{BitMatrix}                          # the guesses, cap x k each
    len::Vector{Int}
    vb::BitMatrix; vr::BitMatrix
    nodes::Vector{Int}
    generation::Int                                  # how often the tree has been emptied (`_fast_trim!`)
    room::NTuple{3,Base.RefValue{Int}}               # how long W, L and E may become without a copy
    largest::Float64                                 # above it a rule is held against the limits `_rule_limit` (`max_rule_size`)
end

"Off: the filters of the default mode use `simulate` too (tests)."
const _OCC_FAST = Ref(true)

struct _FastGiveUp <: Exception end                   # `simulate` has to do it (a condition without a real value, a guess beyond the horizon)

"What the filters read of a solution: the first periods' regimes and rules, and the states before and after the first period."
struct _OccFastOut
    regime_history::Vector{_FastRegime}
    node::NTuple{3,Int}
    s0::Vector{Float64}                              # state before period 1 and
    s1::Vector{Float64}                              # after it
end

function _occ_fast(ob::Occbin)
    get!(() -> _OccFast(ob), ob.extra, :fast)::_OccFast
end

function _OccFast(ob::Occbin)
    n, k, nx = ob.n, ob.k, ob.n_exo
    used = Set{Int}()
    for c in ob.model.occbin_constraints, key in ("bind", "relax")
        txt = strip(string(something(get(c, key, ""), "")))
        isempty(txt) || _collect_vars!(used, _parse_constraint(txt), ob.model)
    end
    cv = sort!(collect(used)); nk = length(cv)
    at = zeros(Int, n); for (c, i) in enumerate(cv); at[i] = c; end
    M = [regime_matrices(ob, ntuple(j -> (code >> (j - 1)) & 1 == 1, k)) for code in 1:(1<<k)-1]
    nz(X, j) = any(!iszero, view(X, :, j))
    sc = [j for j in 1:n if nz(ob.P, j) || any(m -> nz(m[1], j), M)]
    fc = [j for j in 1:n if any(m -> nz(m[3], j), M)]
    ns = length(sc)
    oc = setdiff(1:n, sc)
    need = [i for (i, v) in enumerate(oc) if v in used || v in fc]
    place = Dict(v => i for (i, v) in enumerate(vcat(sc, oc[need])))
    cg, fg = [place[v] for v in cv], [place[v] for v in fc]
    reg = [_FastMats(Matrix{Float64}(m[2]), m[3][:, fc], hcat(m[1][:, sc], m[4], m[5]), sc, oc, need) for m in M]
    (W, L, E), room = _fast_arrays()
    f = _OccFast(ob, n, ns, nx, k, nk, sc, cv, at, fc, oc, reg, zeros(ns, ns), zeros(length(fc), ns + nx + 1), zeros(ns, ns + nx + 1), zeros(length(oc)), Int32[], Union{Nothing,Matrix{Float64}}[], NTuple{2,Int32}[], L, E, need, cg, fg, zeros(ns + length(need), ns + nx + 1), W, zeros(0, 0), zeros(0, 1), zeros(ns + nk),
                 zeros(ns + nk), 0, 0, BitMatrix[], Int[], falses(0, 0), falses(0, 0), Int[], 0, room, _rule_limit(ob) === nothing ? Inf : min(MAX_RULE_SIZE, _max_rule_size(ob)))
    _fast_node!(f, hcat(ob.P[:, sc], ob.Q, zeros(n)))
    f
end
"The whole rule of a node, `[T[:, sc] R C]`."
@inline function _fast_rule(f::_OccFast, node::Int)
    r = @inbounds f.rule[node+1]
    r === nothing ? _fast_whole!(f, node) : r
end
@noinline function _fast_whole!(f::_OccFast, node::Int)
    next_, code = f.from[node+1]
    m = f.reg[code == 0 ? 1 << f.k : Int(code)]
    X = Matrix{Float64}(undef, f.n, f.ns + f.nx + 1)
    _fast_reduced!(X, f, m, Int(next_)) || _fast_full!(X, f, m, Int(next_))
    f.rule[node+1] = X
end

"Store a rule as a new node; returns its number (0: the reference regime)."
function _fast_node!(f::_OccFast, r::Matrix{Float64}, next_::Int=0, code::Int=0)
    ns, no = f.ns, length(f.need)
    for q in axes(r, 2)
        for i in 1:ns; f.G[i, q] = r[f.sc[i], q]; end
        for i in 1:no; f.G[ns+i, q] = r[f.oc[f.need[i]], q]; end
    end
    id = _fast_keep!(f, next_, code)
    f.rule[id+1] = r
    id
end
# The arrays W, L and E of a tree that is done with, for the next one: a likelihood fills some megabytes of them, and new memory costs more than the numbers in it.
const _FAST_SPARE = Vector{NTuple{3,Vector{Float64}}}()
const _FAST_SPARE_LOCK = ReentrantLock()
"Bytes above which the arrays of a tree are not kept."
const _FAST_SPARE_BYTES = 32 * 2^20
"Take the arrays of a finished likelihood's tree for the next one. The tree itself is gone: a later use of `ob` builds a new one."
function _fast_release!(ob::Occbin)
    f = pop!(ob.extra, :fast, nothing)
    f === nothing && return
    f = f::_OccFast
    a = (f.W, f.L, f.E)
    f.W, f.L, f.E = Float64[], Float64[], Float64[]
    f.room = (Ref(0), Ref(0), Ref(0))
    8 * sum(length, a) <= _FAST_SPARE_BYTES || return
    lock(_FAST_SPARE_LOCK) do
        length(_FAST_SPARE) < Threads.maxthreadid() && push!(_FAST_SPARE, a)
    end
    nothing
end
"Arrays for a new tree, those of an earlier one where there are any."
function _fast_arrays()
    a = lock(() -> isempty(_FAST_SPARE) ? nothing : pop!(_FAST_SPARE), _FAST_SPARE_LOCK)
    a === nothing && return (Float64[], Float64[], Float64[]), (Ref(0), Ref(0), Ref(0))
    room = map(x -> Ref(length(x)), a)
    foreach(x -> resize!(x, 0), a)
    a, room
end
"`resize!` that doubles the room when it is used up: Julia adds an eighth, which for thousands of rules copies the array many times."
function _longer!(v::Vector{T}, n::Int, room::Base.RefValue{Int}) where {T}
    if n > room[]
        room[] = 2n
        sizehint!(v, 2n)
    end
    resize!(v, n)
end
"A new node from the rows in `f.G`."
function _fast_keep!(f::_OccFast, next_::Int, code::Int)
    ns, nx, nk, nf, G = f.ns, f.nx, f.nk, length(f.fc), f.G
    push!(f.rule, nothing); push!(f.from, (Int32(next_), Int32(code)))
    c, w, l, e = length(f.child), length(f.W), length(f.L), length(f.E)
    resize!(f.child, c + (1 << f.k))
    _longer!(f.W, w + (ns + nk) * (ns + 1), f.room[1]); _longer!(f.L, l + nf * (ns + 1), f.room[2]); _longer!(f.E, e + (ns + nk) * nx, f.room[3])
    @inbounds begin
        for i in 1:1<<f.k; f.child[c+i] = 0; end
        for q in 1:ns+1
            j = q <= ns ? q : ns + nx + 1
            @simd for i in 1:ns; f.W[w+i] = G[i, j]; end
            for i in 1:nk; f.W[w+ns+i] = G[f.cg[i], j]; end
            for i in 1:nf; f.L[l+i] = G[f.fg[i], j]; end
            w += ns + nk; l += nf
        end
        for j in ns+1:ns+nx
            @simd for i in 1:ns; f.E[e+i] = G[i, j]; end
            for i in 1:nk; f.E[e+ns+i] = G[f.cg[i], j]; end
            e += ns + nk
        end
    end
    length(f.rule) - 1
end

"""
Empty the tree when its rules take more than `OCCBIN_RULE_MEMO_BYTES`. Called at the start of a solution only, so the nodes of a solution are valid until the
next one starts. A rule computed again has the same bits, so results do not depend on the budget.
"""
function _fast_trim!(f::_OccFast)
    n = length(f.rule)
    n > 1 && n * 8 * length(f.rule[1]::Matrix{Float64}) > OCCBIN_RULE_MEMO_BYTES[] || return
    _fast_empty!(f)
end
"A new `max_rule_size`: the rules kept so far were tested with the old one."
function _fast_limit!(f::_OccFast)
    f.largest = _rule_limit(f.ob) === nothing ? Inf : min(MAX_RULE_SIZE, _max_rule_size(f.ob))
    _fast_empty!(f)
end
function _fast_empty!(f::_OccFast)
    resize!(f.rule, 1); resize!(f.from, 1); resize!(f.L, length(f.fc) * (f.ns + 1)); resize!(f.E, (f.ns + f.nk) * f.nx); resize!(f.W, (f.ns + f.nk) * (f.ns + 1)); resize!(f.child, 1 << f.k); fill!(f.child, 0)
    f.generation += 1
    nothing
end

"The node one period before `node` when that period's regime is `code`; -1: its rule is above `max_rule_size`."
@inline function _fast_child(f::_OccFast, node::Int, code::Int)
    id = @inbounds f.child[(node << f.k)+code+1]
    id != 0 ? Int(id) : _fast_rule!(f, node, code)
end
@noinline function _fast_rule!(f::_OccFast, node::Int, code::Int)
    m = f.reg[code == 0 ? 1 << f.k : code]
    id = if _fast_compact!(f, m, node)
        _fast_keep!(f, node, code)
    else
        X = Matrix{Float64}(undef, f.n, f.ns + f.nx + 1)
        _fast_reduced!(X, f, m, node) || _fast_full!(X, f, m, node)
        _fast_node!(f, X, node, code)
    end
    if isfinite(f.largest) && _fast_too_large(f, id)          # (the last node stays unused)
        f.child[(node << f.k)+code+1] = -1
        return -1
    end
    f.child[(node << f.k)+code+1] = id
    id
end
"Whether the rule of a new node, whose main rows are in `f.G`, is above `max_rule_size`."
function _fast_too_large(f::_OccFast, id::Int)
    big = 0.0
    @inbounds for x in f.G; a = abs(x); a > big && (big = a); end          # (NaN is not above)
    big > f.largest || return false
    periods, q = 0, id
    while q != 0; periods += 1; q = Int(f.from[q+1][1]); end
    e = _rule_size(f.ob, _fast_rule(f, id), _rule_limit(f.ob)::Vector{Float64}, periods)
    e === nothing && return false
    f.ob.extra[:explosion] = e
    true
end
function _fast_full!(X::Matrix{Float64}, f::_OccFast, m::_FastMats, next_::Int)
    M, Y, Af, last, nf = copy(m.B), copy(m.X0), m.Af, size(X, 2), length(f.fc)
    o = next_ * nf * (f.ns + 1)                             # L[o+(j-1)nf+q]: lead variable q of the next period's rule, column j (the last: its constant)
    @inbounds for q in 1:nf
        for j in 1:f.ns, i in 1:f.n; M[i, f.sc[j]] += Af[i, q] * f.L[o+(j-1)*nf+q]; end
        for i in 1:f.n; Y[i, last] += Af[i, q] * f.L[o+f.ns*nf+q]; end
    end
    X .= .-_rule_solve(M, Y)
    true
end
"The rule from the states' system; false where that is singular."
function _fast_reduced!(X::Matrix{Float64}, f::_OccFast, m::_FastMats, next_::Int)
    m.reduced || return false
    ns, nc, nf, no, Z = f.ns, size(X, 2), length(f.fc), length(f.oc), f.Z
    Y = Matrix{Float64}(undef, ns, nc)
    _fast_states!(Y, f, m, next_, nc) || return false
    if ns >= _FAST_BLAS[]
        X[f.sc, :] = Y
        X[f.oc, :] = _fast_others!(Matrix{Float64}(undef, no, nc), f, next_, m.Xo, m.Ao, m.Bo, Y, nc)
        return true
    end
    L, o = f.L, next_ * nf * (ns + 1)
    @inbounds for c in 1:nc
        for j in 1:ns; X[f.sc[j], c] = Y[j, c]; end
        for q in 1:nf
            t = c == nc ? L[o+ns*nf+q] : 0.0                    # C' + T' X_s, lead variables
            for j in 1:ns; t += L[o+(j-1)*nf+q] * Y[j, c]; end
            Z[q, c] = t
        end
        y = f.zo
        @simd for i in 1:no; y[i] = -m.Xo[i, c]; end
        for q in 1:nf
            t = Z[q, c]
            @simd for i in 1:no; y[i] -= m.Ao[i, q] * t; end
        end
        for j in 1:ns
            t = Y[j, c]
            @simd for i in 1:no; y[i] -= m.Bo[i, j] * t; end
        end
        for i in 1:no; X[f.oc[i], c] = y[i]; end
    end
    true
end
"States from which on LAPACK and matrix products make the rules; smaller systems are faster with the loops."
const _FAST_BLAS = Ref(32)
"The rows `fc` of [T' C'] of the next period, a matrix."
_fast_next(f::_OccFast, next_::Int) = (n = length(f.fc) * (f.ns + 1); reshape(view(f.L, next_*n+1:(next_+1)*n), length(f.fc), f.ns + 1))
function _fast_states_blas!(Y::Matrix{Float64}, f::_OccFast, m::_FastMats, next_::Int, nc::Int)
    ns, M, T = f.ns, f.M, _fast_next(f, next_)
    copyto!(M, m.Bs)
    mul!(M, m.As, view(T, :, 1:ns), 1.0, 1.0)
    Y .= .-m.Xs
    mul!(view(Y, :, nc), m.As, view(T, :, ns + 1), -1.0, 1.0)
    _, ipiv, info = LAPACK.getrf!(M; check=false)
    info == 0 || return false
    LAPACK.getrs!('N', M, ipiv, Y)
    true
end
"-(X + A (C' + T' Y) + B Y): the rows of the other variables."
function _fast_others!(G, f::_OccFast, next_::Int, X::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64}, Y::Matrix{Float64}, nc::Int)
    ns, T = f.ns, _fast_next(f, next_)
    Z = f.Z
    mul!(Z, view(T, :, 1:ns), Y)
    for q in axes(Z, 1); Z[q, nc] += T[q, ns+1]; end
    G .= .-X
    mul!(G, A, Z, -1.0, 1.0)
    mul!(G, B, Y, -1.0, 1.0)
end
# the states' rows: elimination with row exchanges
function _fast_states!(Y::Matrix{Float64}, f::_OccFast, m::_FastMats, next_::Int, nc::Int)
    f.ns >= _FAST_BLAS[] && return _fast_states_blas!(Y, f, m, next_, nc)
    ns, nf, M, L = f.ns, length(f.fc), f.M, f.L
    o = next_ * nf * (ns + 1)
    @inbounds begin
        for j in 1:ns
            @simd for i in 1:ns; M[i, j] = m.Bs[i, j]; end
            for q in 1:nf
                t = L[o+(j-1)*nf+q]
                @simd for i in 1:ns; M[i, j] += m.As[i, q] * t; end
            end
        end
        for c in 1:nc
            @simd for i in 1:ns; Y[i, c] = -m.Xs[i, c]; end
        end
        for q in 1:nf
            t = L[o+ns*nf+q]
            @simd for i in 1:ns; Y[i, nc] -= m.As[i, q] * t; end
        end
        for j in 1:ns
            p, big = j, abs(M[j, j])
            for i in j+1:ns; a = abs(M[i, j]); a > big && ((p, big) = (i, a)); end
            big > 0 || return false
            if p != j
                for c in 1:ns; M[j, c], M[p, c] = M[p, c], M[j, c]; end
                for c in 1:nc; Y[j, c], Y[p, c] = Y[p, c], Y[j, c]; end
            end
            d = 1 / M[j, j]
            @simd for i in j+1:ns; M[i, j] *= d; end
            for c in j+1:ns
                t = M[j, c]
                @simd ivdep for i in j+1:ns; M[i, c] -= M[i, j] * t; end
            end
            for c in 1:nc
                t = Y[j, c]
                @simd ivdep for i in j+1:ns; Y[i, c] -= M[i, j] * t; end
            end
        end
        for c in 1:nc, j in ns:-1:1
            t = Y[j, c] / M[j, j]
            Y[j, c] = t
            @simd ivdep for i in 1:j-1; Y[i, c] -= M[i, j] * t; end
        end
    end
    true
end
"The rows [sc; oc[need]] of a rule, into `f.G`, with the operations of `_fast_reduced!`; false where that has to do it."
function _fast_compact!(f::_OccFast, m::_FastMats, next_::Int)
    m.reduced || return false
    ns, nc, nf, no, G, z, Y = f.ns, f.ns + f.nx + 1, length(f.fc), length(f.need), f.G, f.Z, f.Ys
    _fast_states!(Y, f, m, next_, nc) || return false
    if ns >= _FAST_BLAS[]
        copyto!(view(G, 1:ns, :), Y)
        _fast_others!(view(G, ns+1:ns+no, :), f, next_, m.Xn, m.An, m.Bn, Y, nc)
        return true
    end
    L, o = f.L, next_ * nf * (ns + 1)
    @inbounds for c in 1:nc
        @simd for j in 1:ns; G[j, c] = Y[j, c]; end
        for q in 1:nf
            t = c == nc ? L[o+ns*nf+q] : 0.0
            for j in 1:ns; t += L[o+(j-1)*nf+q] * Y[j, c]; end
            z[q, 1] = t
        end
        @simd for i in 1:no; G[ns+i, c] = -m.Xn[i, c]; end
        for q in 1:nf
            t = z[q, 1]
            @simd ivdep for i in 1:no; G[ns+i, c] -= m.An[i, q] * t; end
        end
        for j in 1:ns
            t = Y[j, c]
            @simd ivdep for i in 1:no; G[ns+i, c] -= m.Bn[i, j] * t; end
        end
    end
    true
end

"The unconstrained regime within a binding episode (code 0) needs its matrices too."
function _fast_ref_regime!(f::_OccFast)
    length(f.reg) == 1 << f.k && return
    C, B, A, J, D = regime_matrices(f.ob, ntuple(_ -> false, f.k))
    push!(f.reg, _FastMats(Matrix{Float64}(B), A[:, f.fc], hcat(C[:, f.sc], J, D), f.sc, f.oc, f.need))
    nothing
end

function _fast_buffers!(f::_OccFast, rows::Int, maxit::Int)
    if f.cap < rows
        cap = 64 * cld(rows, 64)
        f.cap, f.nw = cap, cap ÷ 64
        r, ns, nk = f.rule[1]::Matrix{Float64}, f.ns, f.nk
        f.path = zeros(nk * cap, 1)
        f.vb, f.vr = falses(cap, f.k), falses(cap, f.k)
        t = zeros(nk * cap, ns)
        X = r[f.cv, 1:ns]; S = r[f.sc, 1:ns]
        for h in 1:cap
            t[(h-1)*nk+1:h*nk, :] = X
            X = X * S
        end
        f.tail = t
        f.nodes = zeros(Int, cap)
        empty!(f.hist); empty!(f.len)
    end
    while length(f.hist) < maxit + 1; push!(f.hist, falses(f.cap, f.k)); push!(f.len, 0); end
    nothing
end

"map_regime.m of the columns of the guess from period `a` on."
function _fast_regime(H::BitMatrix, a::Int, N::Int, k::Int, nw::Int)
    out = _FastRegime(undef, k)
    @inbounds for j in 1:k
        cur = H[a, j]
        reg, start = [Int(cur)], [1]
        for i in a+1:_fast_last(H, j, N, nw)+1
            v = H[i, j]
            if v != cur
                cur = v; push!(reg, Int(v)); push!(start, i - a + 1)
            end
        end
        out[j] = (reg, start)
    end
    out
end

"The last of the periods 1 to N of column `j` that differs from period N (0: none)."
@inline function _fast_last(H::BitMatrix, j::Int, N::Int, nw::Int)
    @inbounds begin
        flip = H[N, j] ? typemax(UInt64) : UInt64(0)
        o, w = (j - 1) * nw, (N - 1) >> 6
        x = (H.chunks[o+w+1] ⊻ flip) & (typemax(UInt64) >> (63 - ((N - 1) & 63)))
        while x == 0
            w -= 1
            w < 0 && return 0
            x = H.chunks[o+w+1] ⊻ flip
        end
        return (w << 6) + 64 - leading_zeros(x)
    end
end

"The guess `per` (one (regime, start) pair a constraint) into `H`; it must fit into `N` periods."
function _fast_guess!(H::BitMatrix, per, N::Int, k::Int)
    length(per) == k || throw(ArgumentError("init_regime needs one (regime, start) pair per constraint"))
    fill!(H, false)
    for j in 1:k
        regime, start = per[j]
        regime[end] != 0 && (H[1:N, j] .= true)
        for ir in 1:length(regime)-1
            a, b = Int(start[ir]), Int(start[ir+1]) - 1
            b <= N || throw(_FastGiveUp())
            v = regime[ir] != 0
            for i in a:b; H[i, j] = v; end
        end
    end
end

"Last period of the last binding regime (`_tmax`), and the nodes of the periods 1 to it; -1: a rule is above `max_rule_size`."
function _fast_nodes!(f::_OccFast, H::BitMatrix, N::Int)
    k, tm = f.k, 0
    for j in 1:k; tm = max(tm, _fast_last(H, j, N, f.nw)); end
    node = 0
    @inbounds for t in tm:-1:1
        code = 0
        for j in 1:k; H[t, j] && (code |= 1 << (j - 1)); end
        # Dynare's reading of the last binding period: one constraint binds; of two, (0, 0) counts as (0, 1)
        t == tm && (k == 1 ? (code = 1) : (code == 0 && (code = 2)))
        code == 0 && _fast_ref_regime!(f)
        node = _fast_child(f, node, code)
        node < 0 && return -1
        f.nodes[t] = node
    end
    tm
end

"The path of the condition variables over `N` periods for the nodes found by `_fast_nodes!`; returns the state after period 1 in `s1`."
function _fast_path!(f::_OccFast, tm::Int, N::Int, s0::Vector{Float64}, shock::AbstractVector{Float64}, s1::Vector{Float64})
    ns, nk, m = f.ns, f.nk, f.ns + f.nk
    P, W, y, z = f.path, f.W, f.y, f.y1
    @inbounds begin
        for i in 1:ns; y[i] = s0[i]; end
        T1 = max(tm, 1)
        for t in 1:T1
            node = tm == 0 ? 0 : f.nodes[t]
            o = node * m * (ns + 1)
            c = o + ns * m
            @simd for i in 1:m; z[i] = W[c+i]; end
            for j in 1:ns
                x, q = y[j], o + (j - 1) * m
                @simd for i in 1:m; z[i] += W[q+i] * x; end
            end
            if t == 1
                for e in 1:f.nx
                    u = shock[e]
                    u == 0 && continue
                    q = (node * f.nx + e - 1) * m
                    @simd for i in 1:m; z[i] += f.E[q+i] * u; end
                end
                for i in 1:ns; s1[i] = z[i]; end
            end
            for i in 1:nk; P[(t-1)*nk+i, 1] = z[ns+i]; end
            y, z = z, y
        end
        nt = (N - T1) * nk
        o = T1 * nk
        if nt > 0
            G = f.tail
            @simd for i in 1:nt; P[o+i, 1] = 0.0; end
            for j in 1:ns
                x = y[j]
                @simd for i in 1:nt; P[o+i, 1] += G[i, j] * x; end
            end
        end
    end
    nothing
end

"OccBin's tests on the path (in the latest world): the cells that must change."
function _fast_flags!(f::_OccFast, H, N::Int)
    ob, hit = f.ob, false
    ss = _ss_det(ob)
    for (j, cn) in enumerate(ob.cons)
        hit |= cn.flags(f.vb, f.vr, j, H, f.path, 1, f.nk, N, f.at, ob.ys, ob.params, ss)::Bool
    end
    hit
end

# `periodic_solution` and a finite `max_check_ahead_periods` only matter where guesses alternate or reach that far: `simulate` has such a period (`_FastGiveUp`)
_fast_sim_ok(sim::Dict{Symbol,Any}) = !sim[:curb_retrench] && sim[:periodic_solution_strict] && sim[:periodic_solution_threshold] == 1 && sim[:check_ahead_periods] <= sim[:max_check_ahead_periods] &&
    !sim[:reset_check_ahead_periods_in_new_period] && !sim[:reset_regime_in_new_period] && sim[:maxit] >= 1

"""
`occbin.solver` for a shock in period 1 and `S` periods of interest: `(error_flag, _OccFastOut)`. `init`: deviations from the steady state before period 1;
`init_regime`: guesses for the leading periods as in `simulate`. `max_check`: max_check_ahead_periods; `periodic`: periodic_solution, which picks one of the guesses where they
alternate. Throws `_FastGiveUp` where `simulate` has to be used.
"""
function _fast_solve(f::_OccFast, shock::AbstractVector{Float64}, init::AbstractVector{Float64}, S::Int, periods::Int, check_ahead::Int, maxit::Int, init_regime=nothing,
                     max_check::Float64=Inf, pick::Bool=false)
    _obc_tick()
    _fast_trim!(f)
    k = f.k
    N = max(check_ahead, max(periods, S) - S) + 1
    _fast_buffers!(f, N + maxit + 1, maxit)
    hist, len, nw = f.hist, f.len, f.nw
    s0, s1 = init[f.sc], zeros(f.ns)
    init_regime === nothing || isempty(init_regime) ? fill!(hist[1].chunks, 0) : _fast_guess!(hist[1], init_regime[1], N, k)
    changed, it, increased, periodic, loop = true, 0, false, false, false
    tm = 0
    H = hist[1]
    while true
        it += 1
        H = hist[it]
        if it > 1
            grow = false
            for j in 1:k; grow |= H[N, j]; end
            grow && (N += 1; increased = true)              # a free period more
        end
        len[it] = N
        tm = _fast_nodes!(f, H, N)
        tm < 0 && return 314, nothing
        _fast_path!(f, tm, N, s0, shock, s1)
        changed = try
            Base.invokelatest(_fast_flags!, f, H, N)::Bool
        catch e
            e isa DomainError || rethrow()
            fill!(f.vb, false); fill!(f.vr, false)
            throw(_FastGiveUp())
        end
        if max_check < N && _fast_beyond(f, H, Int(max_check), N, k)
            fill!(f.vb, false); fill!(f.vr, false)
            throw(_FastGiveUp())
        end
        changed || break
        # the next guess, and whether it is one of the former ones
        X = hist[it+1]
        periodic = it > 1 && !increased
        @inbounds for j in 1:k
            d = 0
            for w in (j-1)*nw+1:j*nw
                u = H.chunks[w]
                v = (u & ~f.vr.chunks[w]) | (~u & f.vb.chunks[w])
                X.chunks[w] = v
                d += count_ones(u) - count_ones(v)
                f.vb.chunks[w] = 0; f.vr.chunks[w] = 0
            end
            periodic &= d <= 1                          # simul.periodic_solution_threshold (`_fast_sim_ok`: 1)
        end
        if it > 1 && !increased
            periodic &= hist[it-1].chunks == X.chunks
            for h in 1:it-1; loop |= hist[h].chunks == X.chunks; end
        end
        (it < maxit && !periodic && !loop) || break
    end
    if changed && maxit > 1
        periodic && pick && throw(_FastGiveUp())
        return periodic ? 310 : loop ? 313 : 311, nothing
    end
    @inbounds for j in 1:k; H[N, j] && return 312, nothing; end
    regs = Vector{_FastRegime}(undef, S)
    regs[1] = _fast_regime(H, 1, N, k, nw)
    n1 = tm >= 1 ? f.nodes[1] : 0; n2 = tm >= 2 ? f.nodes[2] : 0; n3 = tm >= 3 ? f.nodes[3] : 0
    if S > 1
        # the periods after the shock: the guess moves on by a period, or is the caller's; it is recorded, not tested
        a = 1
        for sp in 2:S
            if init_regime !== nothing && sp <= length(init_regime)
                H = hist[maxit+1]; a = 1
                _fast_guess!(H, init_regime[sp], N, k)
                for j in 1:k; H[N, j] && return 312, nothing; end
            else
                a += 1                                  # the last period of the guess is free, and so are those that follow it
            end
            regs[sp] = _fast_regime(H, a, N, k, nw)
        end
    end
    0, _OccFastOut(regs, (n1, n2, n3), s0, s1)
end

"Whether the guess `H` or its test has anything after the period `last`, where `simulate` enforces the reference regime."
function _fast_beyond(f::_OccFast, H::BitMatrix, last::Int, N::Int, k::Int)
    @inbounds for j in 1:k, i in last+1:N
        (H[i, j] || f.vb[i, j] || f.vr[i, j]) && return true
    end
    false
end

"All variables (deviations) in period 1 of a solution."
function _fast_first(f::_OccFast, o::_OccFastOut, shock::AbstractVector{Float64})
    r, ns = _fast_rule(f, o.node[1]), f.ns
    x = r[:, end]
    @inbounds for j in 1:ns; t = o.s0[j]; @simd for i in 1:f.n; x[i] += r[i, j] * t; end; end
    @inbounds for e in 1:f.nx; t = shock[e]; @simd for i in 1:f.n; x[i] += r[i, ns+e] * t; end; end
    x
end

"The node of the first period of regime `reg` (`_regime_rule`); -1: its rule is above `max_rule_size`."
function _fast_regime_node(f::_OccFast, reg)
    _fast_trim!(f)
    N = maximum(maximum(s) for (_, s) in reg) + 1
    _fast_buffers!(f, N, 1)
    H = f.hist[1]
    fill!(H.chunks, 0)
    for j in 1:f.k
        r, s = reg[j]
        for q in 1:length(r)-1, i in Int(s[q]):Int(s[q+1])-1; H[i, j] = r[q] != 0; end
    end
    tm = _fast_nodes!(f, H, N)
    tm <= 0 ? tm : f.nodes[1]
end
