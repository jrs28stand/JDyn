# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# OccBin's piecewise-linear solver for the likelihood filters, one unexpected shock at a time (default mode; Octave mode runs `simulate`).
#
# `simulate` (occbin.jl) is the definition: the same guesses, the same tests and the same error codes. What differs is what is computed:
#   * decision rules are kept with the columns of the predetermined variables only (the others are zero), one node of a tree a regime sequence
#     counted from its end (the rule of a period depends on the regimes of that and the later periods only);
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
end
function _FastMats(B::Matrix{Float64}, Af::Matrix{Float64}, X0::Matrix{Float64}, sc::Vector{Int}, oc::Vector{Int})
    no = length(oc)
    z = zeros(0, 0)
    full() = _FastMats(B, Af, X0, false, z, z, z, z, z, z)
    all(isfinite, B) && all(isfinite, Af) && all(isfinite, X0) || return full()
    Q, R = qr(B[:, oc])
    (no == 0 || _rcond(R) > 1e-12) || return full()
    U = UpperTriangular(R)
    part(M) = (Y = Q' * M; (Matrix(U \ Y[1:no, :]), Y[no+1:end, :]))
    (Bo, Bs), (Ao, As), (Xo, Xs) = part(B[:, sc]), part(Af), part(X0)
    _FastMats(B, Af, X0, true, Bs, As, Xs, Bo, Ao, Xo)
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
    M::Matrix{Float64}; Z::Matrix{Float64}; zo::Vector{Float64}      # work arrays of `_fast_rule!`
    child::Vector{Int32}                             # child[code + (node << k)]: next node, 0 if not there yet; node 0 is the reference regime
    rule::Vector{Matrix{Float64}}                    # node + 1: [T[:, sc] R C], n x (ns + nx + 1)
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
    reg = [_FastMats(Matrix{Float64}(m[2]), m[3][:, fc], hcat(m[1][:, sc], m[4], m[5]), sc, oc) for m in M]
    f = _OccFast(ob, n, ns, nx, k, nk, sc, cv, at, fc, oc, reg, zeros(ns, ns), zeros(length(fc), ns + nx + 1), zeros(length(oc)), Int32[], Matrix{Float64}[], Float64[], zeros(0, 0), zeros(0, 1), zeros(ns + nk),
                 zeros(ns + nk), 0, 0, BitMatrix[], Int[], falses(0, 0), falses(0, 0), Int[], 0)
    _fast_node!(f, hcat(ob.P[:, sc], ob.Q, zeros(n)))
    f
end

"Store a rule as a new node; returns its number (0: the reference regime)."
function _fast_node!(f::_OccFast, r::Matrix{Float64})
    push!(f.rule, r)
    append!(f.child, zeros(Int32, 1 << f.k))
    ns, c = f.ns, f.ns + f.nx + 1
    for q in 1:ns+1
        j = q <= ns ? q : c
        for i in f.sc; push!(f.W, r[i, j]); end
        for i in f.cv; push!(f.W, r[i, j]); end
    end
    length(f.rule) - 1
end

"""
Empty the tree when its rules take more than `OCCBIN_RULE_MEMO_BYTES`. Called at the start of a solution only, so the nodes of a solution are valid until the
next one starts. A rule computed again has the same bits, so results do not depend on the budget.
"""
function _fast_trim!(f::_OccFast)
    n = length(f.rule)
    n > 1 && n * 8 * length(f.rule[1]) > OCCBIN_RULE_MEMO_BYTES[] || return
    resize!(f.rule, 1); resize!(f.W, (f.ns + f.nk) * (f.ns + 1)); resize!(f.child, 1 << f.k); fill!(f.child, 0)
    f.generation += 1
    nothing
end

"The node one period before `node` when that period's regime is `code`."
@inline function _fast_child(f::_OccFast, node::Int, code::Int)
    id = @inbounds f.child[(node << f.k)+code+1]
    id != 0 ? Int(id) : _fast_rule!(f, node, code)
end
@noinline function _fast_rule!(f::_OccFast, node::Int, code::Int)
    m = f.reg[code == 0 ? 1 << f.k : code]
    Tn = f.rule[node+1]
    X = Matrix{Float64}(undef, f.n, f.ns + f.nx + 1)
    m.reduced && _fast_reduced!(X, f, m, Tn) || _fast_full!(X, f, m, Tn)
    id = _fast_node!(f, X)
    f.child[(node << f.k)+code+1] = id
    id
end
function _fast_full!(X::Matrix{Float64}, f::_OccFast, m::_FastMats, Tn::Matrix{Float64})
    M, Y, Af, last = copy(m.B), copy(m.X0), m.Af, size(X, 2)
    @inbounds for (q, v) in enumerate(f.fc)
        for j in 1:f.ns, i in 1:f.n; M[i, f.sc[j]] += Af[i, q] * Tn[v, j]; end
        for i in 1:f.n; Y[i, last] += Af[i, q] * Tn[v, last]; end
    end
    X .= .-_rule_solve(M, Y)
    true
end
"The rule from the states' system; false where that is singular."
function _fast_reduced!(X::Matrix{Float64}, f::_OccFast, m::_FastMats, Tn::Matrix{Float64})
    ns, nc, nf, no, M, Z = f.ns, size(X, 2), length(f.fc), length(f.oc), f.M, f.Z
    Y = Matrix{Float64}(undef, ns, nc)
    @inbounds begin
        for j in 1:ns
            @simd for i in 1:ns; M[i, j] = m.Bs[i, j]; end
            for q in 1:nf
                t = Tn[f.fc[q], j]
                @simd for i in 1:ns; M[i, j] += m.As[i, q] * t; end
            end
        end
        for c in 1:nc, i in 1:ns; Y[i, c] = -m.Xs[i, c]; end
        for q in 1:nf
            t = Tn[f.fc[q], nc]
            @simd for i in 1:ns; Y[i, nc] -= m.As[i, q] * t; end
        end
        for j in 1:ns                                       # elimination with row exchanges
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
                @simd for i in j+1:ns; M[i, c] -= M[i, j] * t; end
            end
            for c in 1:nc
                t = Y[j, c]
                @simd for i in j+1:ns; Y[i, c] -= M[i, j] * t; end
            end
        end
        for c in 1:nc, j in ns:-1:1
            t = Y[j, c] / M[j, j]
            Y[j, c] = t
            @simd for i in 1:j-1; Y[i, c] -= M[i, j] * t; end
        end
        for c in 1:nc
            for j in 1:ns; X[f.sc[j], c] = Y[j, c]; end
            for q in 1:nf
                t = c == nc ? Tn[f.fc[q], nc] : 0.0       # C' + T' X_s, lead variables
                for j in 1:ns; t += Tn[f.fc[q], j] * Y[j, c]; end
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
    end
    true
end

"The unconstrained regime within a binding episode (code 0) needs its matrices too."
function _fast_ref_regime!(f::_OccFast)
    length(f.reg) == 1 << f.k && return
    C, B, A, J, D = regime_matrices(f.ob, ntuple(_ -> false, f.k))
    push!(f.reg, _FastMats(Matrix{Float64}(B), A[:, f.fc], hcat(C[:, f.sc], J, D), f.sc, f.oc))
    nothing
end

function _fast_buffers!(f::_OccFast, rows::Int, maxit::Int)
    if f.cap < rows
        cap = 64 * cld(rows, 64)
        f.cap, f.nw = cap, cap ÷ 64
        r, ns, nk = f.rule[1], f.ns, f.nk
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

"Last period of the last binding regime (`_tmax`), and the nodes of the periods 1 to it."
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
                R = f.rule[node+1]
                for e in 1:f.nx
                    u = shock[e]
                    u == 0 && continue
                    for i in 1:ns; z[i] += R[f.sc[i], ns+e] * u; end
                    for i in 1:nk; z[ns+i] += R[f.cv[i], ns+e] * u; end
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
    r, ns = f.rule[o.node[1]+1], f.ns
    x = r[:, end]
    @inbounds for j in 1:ns; t = o.s0[j]; @simd for i in 1:f.n; x[i] += r[i, j] * t; end; end
    @inbounds for e in 1:f.nx; t = shock[e]; @simd for i in 1:f.n; x[i] += r[i, ns+e] * t; end; end
    x
end

"The node of the first period of regime `reg` (`_regime_rule`)."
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
    tm == 0 ? 0 : f.nodes[1]
end
