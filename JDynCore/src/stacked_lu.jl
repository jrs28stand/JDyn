# `A \ b` for the Newton steps of stacked problems (perfect foresight, stochastic extended path) in the default mode: a port of pydyn's
# stacked_lu.py and _ckernels/stacked_lu.c (GPL v3 or later, same owner).
#
# The matrices of one problem have the same non-zero positions at every step, repeated from period to period. `StackedLU` takes the row singletons
# (equations with one unknown left) out first, as UMFPACK does, orders the unknowns of ONE period, keeps that order for all periods, going through
# them forwards or backwards, whichever needs fewer multiplications, and factorises with partial pivoting on the scaled rows (Gilbert and Peierls'
# left-looking method with Eisenstat and Liu's pruning). Later steps repeat the elimination with the same pivots as long as each is at least 0.1 times
# the largest candidate of its column, the rule UMFPACK chooses its pivots by; else the pivots are chosen again.
#
# For a matrix it finds singular or does not take, `slu_solve!` returns false and the caller goes on as before (UMFPACK, then Octave's treatment of a
# singular matrix). Octave mode never comes here.

const _SLU_PIVOT_TOL = 0.1       # the pivots of the last factorisation are kept while they are at least this part of the largest candidate
const _SLU_MIN_BLOCKS = 12       # fewer periods than this are left to UMFPACK
const _SLU_TRIAL = 8             # periods of the short problem on which the orders are compared
const _SLU_MAX_FILL = 400        # more entries of L and U per unknown than this: UMFPACK's dense kernels are the better choice

"The factors: the singletons (`prow`, `pcol`, pivots `Pd`), then L (without its unit diagonal), U (without its diagonal `D`) of the other unknowns `q`."
struct SLUFactors
    n::Int
    prow::Vector{Int}
    pcol::Vector{Int}
    q::Vector{Int}
    Lp::Vector{Int}
    Li::Vector{Int32}            # positions in the pivot sequence
    Lx::Vector{Float64}
    Up::Vector{Int}
    Ui::Vector{Int32}            # columns in the order of the updates
    Ux::Vector{Float64}
    D::Vector{Float64}
    piv::Vector{Int32}           # the row that is pivot k
    pinv::Vector{Int32}          # the position of a row (-1: a singleton's)
    Pd::Vector{Float64}
    x::Vector{Float64}           # work, zero between calls
    y::Vector{Float64}
    r::Vector{Float64}           # row scales, 1 / largest entry
end

"The row singletons of the matrix, in an order in which each is an equation with one unknown left: (rows, columns)."
function _slu_peel(A::SparseMatrixCSC{Float64,Int})
    n = size(A, 1)
    Ap, Ai, Ax = SparseArrays.getcolptr(A), rowvals(A), nonzeros(A)
    cnt, left, cdone = zeros(Int32, n), zeros(Int, n), falses(n)
    prow, pcol = Int[], Int[]
    @inbounds for j in 1:n, p in Ap[j]:Ap[j+1]-1
        cnt[Ai[p]] += 1; left[Ai[p]] ⊻= j                     # left: the exclusive or of the unknowns
    end
    queue = Int[i for i in 1:n if cnt[i] == 1]
    h = 0
    @inbounds while h < length(queue)
        h += 1
        i = queue[h]
        cnt[i] == 1 || continue
        j = left[i]
        cdone[j] && continue
        p = Ap[j]
        while Ai[p] != i; p += 1; end
        (Ax[p] == 0.0 || !isfinite(Ax[p])) && continue
        cdone[j] = true
        push!(prow, i); push!(pcol, j)
        for p in Ap[j]:Ap[j+1]-1
            r = Ai[p]
            left[r] ⊻= j; cnt[r] -= 1
            cnt[r] == 1 && push!(queue, r)
        end
    end
    prow, pcol, cdone
end

function _slu_row_scales!(r, q, A)
    Ap, Ai, Ax = SparseArrays.getcolptr(A), rowvals(A), nonzeros(A)
    fill!(r, 0.0)
    @inbounds for j in q, p in Ap[j]:Ap[j+1]-1
        a = abs(Ax[p]); a > r[Ai[p]] && (r[Ai[p]] = a)
    end
    @inbounds for i in eachindex(r); r[i] = r[i] > 0.0 ? 1.0 / r[i] : 1.0; end
end

"The pivots of the singletons; false where one is zero or not finite."
function _slu_singletons!(Pd, prow, pcol, A)
    Ap, Ai, Ax = SparseArrays.getcolptr(A), rowvals(A), nonzeros(A)
    @inbounds for h in eachindex(prow)
        p = Ap[pcol[h]]
        while Ai[p] != prow[h]; p += 1; end
        Pd[h] = Ax[p]
        (Ax[p] == 0.0 || !isfinite(Ax[p])) && return false
    end
    true
end

"Factorise `A` with the singletons `prow`, `pcol` and the other unknowns in the order `q`; nothing if a column has no usable pivot."
function _slu_factor(A::SparseMatrixCSC{Float64,Int}, prow::Vector{Int}, pcol::Vector{Int}, q::Vector{Int})
    n, m = size(A, 1), length(q)
    Ap, Ai, Ax = SparseArrays.getcolptr(A), rowvals(A), nonzeros(A)
    Pd, r = zeros(length(prow)), zeros(n)
    _slu_singletons!(Pd, prow, pcol, A) || return nothing
    _slu_row_scales!(r, q, A)
    cap = 3nnz(A) + n
    Li, Lx, Ui, Ux = Vector{Int32}(undef, cap), Vector{Float64}(undef, cap), Vector{Int32}(undef, cap), Vector{Float64}(undef, cap)
    Lp, Up, D = zeros(Int, m + 1), zeros(Int, m + 1), zeros(m)
    piv, pinv = zeros(Int32, m), zeros(Int32, n)                  # pinv: 0 none yet, -1 a singleton's
    x, y = zeros(n), zeros(m)
    mark, stack, pos, topo, pend = zeros(Int32, n), zeros(Int32, m + 1), zeros(Int, m + 1), zeros(Int32, m + 1), zeros(Int, m)
    @inbounds for i in prow; pinv[i] = -1; end
    nl, nu = 0, 0                                                 # entries so far
    @inbounds for k in 1:m
        p0, p1 = Ap[q[k]], Ap[q[k]+1] - 1
        Lp[k], Up[k] = nl + 1, nu + 1
        if nl + m > length(Li); c = length(Li) + length(Li) ÷ 2 + m; resize!(Li, c); resize!(Lx, c); end
        if nu + k > length(Ui); c = length(Ui) + length(Ui) ÷ 2 + k; resize!(Ui, c); resize!(Ux, c); end
        top = m + 1
        for p in p0:p1
            i = Ai[p]
            mark[i] == k && continue
            mark[i] = k
            c = pinv[i]
            c < 0 && continue                                     # a singleton's equation: its unknown is known already
            if c == 0; nl += 1; Li[nl] = i; continue; end
            head = 1; stack[1] = c; pos[1] = 0
            while head >= 1
                c = stack[head]
                a = Lp[c]; e = a + pend[c]; t = a + pos[head]
                down = false
                while t < e
                    rr = Li[t]; t += 1
                    mark[rr] == k && continue
                    mark[rr] = k
                    d = pinv[rr]
                    if d == 0; nl += 1; Li[nl] = rr; continue; end
                    pos[head] = t - a
                    head += 1; stack[head] = d; pos[head] = 0; down = true
                    break
                end
                if !down; top -= 1; topo[top] = c; head -= 1; end
            end
        end
        for p in p0:p1; x[Ai[p]] += Ax[p]; end
        for t in top:m
            c = topo[t]; rr = piv[c]
            u = x[rr]; x[rr] = 0.0
            nu += 1; Ui[nu] = c; Ux[nu] = u
            u == 0.0 && continue
            @simd ivdep for h in Lp[c]:Lp[c+1]-1; x[Li[h]] -= u * Lx[h]; end
        end
        big, at, bad = 0.0, 0, false
        for h in Lp[k]:nl
            a = abs(x[Li[h]]) * r[Li[h]]
            if a > big; big = a; at = h; end
            bad |= !isfinite(a)
        end
        for p in p0:p1; pinv[Ai[p]] < 0 && (x[Ai[p]] = 0.0); end
        (at == 0 || bad) && return nothing
        rr = Li[at]; d = x[rr]
        Li[at] = Li[nl]; nl -= 1
        D[k] = d; piv[k] = rr; pinv[rr] = k; x[rr] = 0.0
        for h in Lp[k]:nl; Lx[h] = x[Li[h]] / d; x[Li[h]] = 0.0; end
        Lp[k+1] = nl + 1
        pend[k] = nl + 1 - Lp[k]
        # pruning: once row rr (pivot k) is in column c of L and column k has an entry in row c of U, what else c reaches is reached through k
        for t in Up[k]:nu
            c = Ui[t]
            a, b = Lp[c], Lp[c+1]
            pend[c] == b - a || continue
            h = a
            while h < b && Li[h] != rr; h += 1; end
            h == b && continue
            while a < b
                if pinv[Li[a]] > 0; a += 1; continue; end
                b -= 1
                Li[a], Li[b] = Li[b], Li[a]; Lx[a], Lx[b] = Lx[b], Lx[a]
            end
            pend[c] = a - Lp[c]
        end
    end
    Lp[m+1], Up[m+1] = nl + 1, nu + 1
    resize!(Li, nl); resize!(Lx, nl); resize!(Ui, nu); resize!(Ux, nu)
    @inbounds for h in 1:nl; Li[h] = pinv[Li[h]]; end
    SLUFactors(n, prow, pcol, q, Lp, Li, Lx, Up, Ui, Ux, D, piv, pinv, Pd, x, y, r)
end

"The elimination again for another matrix of the same pattern, with the same pivots; false where one fails the test (the factors are then unusable)."
function _slu_refactor!(f::SLUFactors, A::SparseMatrixCSC{Float64,Int}, tol::Float64=_SLU_PIVOT_TOL)
    Ap, Ai, Ax = SparseArrays.getcolptr(A), rowvals(A), nonzeros(A)
    q, Lp, Li, Lx, Up, Ui, Ux, D, piv, pinv, x, r = f.q, f.Lp, f.Li, f.Lx, f.Up, f.Ui, f.Ux, f.D, f.piv, f.pinv, f.y, f.r
    _slu_singletons!(f.Pd, f.prow, f.pcol, A) || return false
    _slu_row_scales!(r, q, A)
    fill!(x, 0.0)
    @inbounds for k in eachindex(q)
        for p in Ap[q[k]]:Ap[q[k]+1]-1
            i = pinv[Ai[p]]
            i > 0 && (x[i] += Ax[p])
        end
        for t in Up[k]:Up[k+1]-1
            c = Ui[t]
            u = x[c]; x[c] = 0.0; Ux[t] = u
            u == 0.0 && continue
            @simd ivdep for h in Lp[c]:Lp[c+1]-1; x[Li[h]] -= u * Lx[h]; end
        end
        d = x[k]; a = abs(d) * r[piv[k]]; big = a
        x[k] = 0.0
        for h in Lp[k]:Lp[k+1]-1
            v = x[Li[h]]; s = abs(v) * r[piv[Li[h]]]
            x[Li[h]] = 0.0; Lx[h] = v / d
            s <= big || (big = s)
        end
        D[k] = d
        (a > 0.0 && a >= tol * big && isfinite(big)) || return false
    end
    true
end

"`x = A \\ b` with the factors of `A` (the columns of the singletons are read from it)."
function _slu_solve!(x::Vector{Float64}, f::SLUFactors, A::SparseMatrixCSC{Float64,Int}, b::AbstractVector{Float64})
    Ap, Ai, Ax = SparseArrays.getcolptr(A), rowvals(A), nonzeros(A)
    w, y, Lp, Li, Lx, Up, Ui, Ux, D = f.x, f.y, f.Lp, f.Li, f.Lx, f.Up, f.Ui, f.Ux, f.D
    copyto!(w, b)
    @inbounds for h in eachindex(f.prow)
        j = f.pcol[h]
        v = x[j] = w[f.prow[h]] / f.Pd[h]
        v == 0.0 && continue
        for p in Ap[j]:Ap[j+1]-1; w[Ai[p]] -= v * Ax[p]; end
    end
    m = length(f.q)
    @inbounds for k in 1:m; y[k] = w[f.piv[k]]; end
    @inbounds for k in 1:m
        v = y[k]
        v == 0.0 && continue
        @simd ivdep for h in Lp[k]:Lp[k+1]-1; y[Li[h]] -= v * Lx[h]; end
    end
    @inbounds for k in m:-1:1
        v = y[k] /= D[k]
        v == 0.0 && continue
        @simd ivdep for h in Up[k]:Up[k+1]-1; y[Ui[h]] -= v * Ux[h]; end
    end
    @inbounds for k in 1:m; x[f.q[k]] = y[k]; end
    fill!(w, 0.0)
    x
end

"Multiplications of the elimination."
_slu_work(f::SLUFactors) = sum(c -> f.Lp[c+1] - f.Lp[c], f.Ui; init=0)
"Smallest over largest pivot of the scaled matrix (UMFPACK's estimate of the condition)."
function _slu_ratio(f::SLUFactors)
    lo, hi = Inf, 0.0
    @inbounds for k in eachindex(f.D); a = abs(f.D[k]) * f.r[f.piv[k]]; lo = min(lo, a); hi = max(hi, a); end
    isempty(f.D) ? 1.0 : lo / hi
end

"""
An order of the unknowns of a period, from the pattern of a period in the middle of `A` (`n` unknowns per period), the unknowns `done` (singletons) apart:
minimum degree for an elimination with row exchanges (the rows an unknown appears in merge into one when it is eliminated), the unknowns that also appear in
the equations of the periods still to come at the end. Returns the position of each unknown.
"""
function _slu_period_order(A::SparseMatrixCSC{Float64,Int}, n::Int, done::AbstractVector{Bool}, backward::Bool)
    t = size(A, 1) ÷ n ÷ 2                                        # periods before the one looked at
    base = t * n
    Ai = rowvals(A)
    here = [v for v in 1:n if !done[base+v]]
    rows = sort!(unique!(Int[Ai[p] for v in here for p in nzrange(A, base + v)]))
    At = sparse(transpose(A[rows, :]))                            # the equations as columns
    number = Dict{Int,Int}(base + v => k for (k, v) in enumerate(here))
    masks = BitSet[]
    for i in eachindex(rows)
        s = BitSet()
        for p in nzrange(At, i)
            c = rowvals(At)[p]
            (done[c] || (backward ? c > base + n : c <= base)) && continue        # the periods gone through do not count
            push!(s, get!(number, c, length(number) + 1))
        end
        push!(masks, s)
    end
    late = [any(p -> backward ? Ai[p] <= base : Ai[p] > base + n, nzrange(A, base + v)) for v in here]
    m = length(here)
    where_ = [Set{Int}(i for i in eachindex(rows) if j in masks[i]) for j in 1:m]
    degree(j) = (u = BitSet(); foreach(i -> union!(u, masks[i]), where_[j]); length(u))
    deg = [(late[j], degree(j), j) for j in 1:m]
    todo, order = Set(1:m), Int[]
    while !isempty(todo)
        j = minimum(k -> deg[k], todo)[3]
        delete!(todo, j); push!(order, j)
        rs = where_[j]
        isempty(rs) && continue
        u = BitSet(); foreach(i -> union!(u, masks[i]), rs)
        delete!(u, j)
        touched = [k for k in todo if k in u]
        # the merged row stands for the rows left over: as many as there were, less the pivot row
        rest = sort!(collect(rs))[2:end]
        gone = copy(rs)
        for k in touched; setdiff!(where_[k], gone); end
        for i in gone; masks[i] = BitSet(); end
        if !isempty(rest)
            masks[rest[1]] = u
            for k in touched; push!(where_[k], rest[1]); end
        end
        for k in touched; deg[k] = (late[k], degree(k), k); end
    end
    pos = fill(m + 1, n)
    for (k, j) in enumerate(order); pos[here[j]] = k; end
    pos
end

"The unknowns of all periods that are not `done`, in the order of elimination; `pos`: the order in a period."
function _slu_ordering(done, n::Int, backward::Bool, pos::Vector{Int})
    T = length(done) ÷ n
    p = sortperm(pos)                                             # stable: ties in the order of the unknowns
    q = Int[]; sizehint!(q, length(done))
    for t in (backward ? (T:-1:1) : (1:T)), v in p
        j = (t - 1) * n + v
        done[j] || push!(q, j)
    end
    q
end

"""
The solver of the Newton steps of one stacked problem with `n` unknowns per period. `tree`: the "periods" are the nodes of a tree of future innovations,
numbered from the root; every branch is then eliminated from its end.
"""
mutable struct StackedLU
    n::Int
    tree::Bool
    fac::Union{Nothing,SLUFactors}
    colptr::Vector{Int}                                           # the pattern of the factors
    rowval::Vector{Int}
    how::Union{Nothing,Tuple{Bool,Vector{Int}}}
    off::Int                                                      # size of the systems that are left to UMFPACK
end
StackedLU(n::Int, tree::Bool=false) = StackedLU(n, tree, nothing, Int[], Int[], nothing, 0)

"Forget the factors: the next matrix gets its own pivots, so that a simulation does not depend on what was solved before."
slu_restart!(s::StackedLU) = (s.fac = nothing; s)
slu_restart!(::Nothing) = nothing

"`(backward, the order in a period)`, from the first matrix of the problem."
function _slu_choose(s::StackedLU, A::SparseMatrixCSC{Float64,Int})
    n = s.n
    s.tree && return (true, _slu_period_order(A, n, _slu_peel(A)[3], true))
    k = min(_SLU_TRIAL, size(A, 1) ÷ n) * n
    S = A[1:k, 1:k]
    prow, pcol, done = _slu_peel(S)
    best, how = typemax(Int), (false, collect(1:n))
    for backward in (false, true), own in (false, true)
        pos = own ? _slu_period_order(S, n, done, backward) : backward ? collect(n:-1:1) : collect(1:n)
        f = _slu_factor(S, prow, pcol, _slu_ordering(done, n, backward, pos))
        f === nothing && continue
        w = _slu_work(f)
        w < best && ((best, how) = (w, (backward, pos)))
    end
    how
end

"""
`x = A \\ b`; false if the solver does not take the system or finds it singular (`check`: also if it is singular to machine precision by UMFPACK's measure,
the ratio of the smallest to the largest pivot).
"""
function slu_solve!(x::Vector{Float64}, s::StackedLU, A::SparseMatrixCSC{Float64,Int}, b::AbstractVector{Float64}; check::Bool=true)
    N = size(A, 1)
    (s.off == N || size(A, 2) != N || length(b) != N || N % s.n != 0 || N ÷ s.n < _SLU_MIN_BLOCKS) && return false
    (all(isfinite, nonzeros(A)) && all(isfinite, b)) || return false
    f = s.fac !== nothing && s.colptr == SparseArrays.getcolptr(A) && s.rowval == rowvals(A) ? s.fac : nothing
    if f === nothing || !_slu_refactor!(f, A)
        s.fac = nothing
        s.how === nothing && (s.how = _slu_choose(s, A))
        prow, pcol, done = _slu_peel(A)
        f = _slu_factor(A, prow, pcol, _slu_ordering(done, s.n, s.how...))
        f === nothing && return false
        s.colptr, s.rowval = copy(SparseArrays.getcolptr(A)), copy(rowvals(A))
    end
    s.fac = nothing
    check && _slu_ratio(f) + 1.0 == 1.0 && return false
    if length(f.Li) + length(f.Ui) > _SLU_MAX_FILL * N               # this system still, the next ones by UMFPACK
        s.off = N
    else
        s.fac = f
    end
    _slu_solve!(x, f, A, b)
    all(isfinite, x)
end
