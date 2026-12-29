# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# Heterogeneous agents: Dynare 7.2's Fortran MEX files (mex/sources/heterogeneity, *.f08 and utils/*.f08; Copyright (C) 2025-2026 Dynare
# Team, author Normann Rion, GPL-3.0-or-later), ported from pydyn/_ckernels/hank.c and pydyn/heterogeneity/kernels.py, modified in 2026.
# Every sum is formed in the order of the Fortran code and of the reference BLAS it calls, without fused multiply-adds, so that the results
# have the bits of the MEX files (Julia does not contract or reorder floating-point operations without @fastmath). Arrays are
# column-major with Dynare's shapes; indices of grid intervals and of corners are 0-based, as in the C code they follow.

# ------------------------------------------------------------------------------------------------ grids and Markov chains
"interpolation.f08, bracket_linear_weight: the interval (0-based) of the grid `x` that holds `q` and the weight of its lower end."
@inline function _het_bracket1(x, off::Int, n::Int, q::Float64)
    @inbounds begin
        q < x[off+1] && return 0, 1.0
        q >= x[off+n] && return n - 2, 0.0
        lo, hi = 0, n - 1
        while hi - lo > 1
            mid = (hi + lo + 2) ÷ 2 - 1                          # the 1-based midpoint of the Fortran code
            if q >= x[off+mid+1]
                lo = mid
            else
                hi = mid
            end
        end
        return lo, (x[off+lo+2] - q) / (x[off+lo+2] - x[off+lo+1])
    end
end

function _het_bracket(x::AbstractVector{Float64}, xq::AbstractVector{Float64})
    n = length(x)
    ind, w = Vector{Int32}(undef, length(xq)), Vector{Float64}(undef, length(xq))
    for i in eachindex(xq)
        ind[i], w[i] = _het_bracket1(x, 0, n, xq[i])
    end
    ind, w
end

"build_linear_splines_basis_matrix: m x (number of points), the weights of the two nodes of each point."
function _het_splines(ind::Vector{Int32}, w::Vector{Float64}, m::Int)
    I_, J_, V = Int[], Int[], Float64[]
    for j in eachindex(ind)
        i, q = Int(ind[j]), w[j]
        if q != 0
            push!(I_, i + 1); push!(J_, j); push!(V, q)
        end
        if q < 1 && 1 - q != 0
            push!(I_, i + 2); push!(J_, j); push!(V, 1 - q)
        end
    end
    sparse(I_, J_, V, m, length(ind))
end

"compute_stationary: (p, whether the power iteration converged)."
function _het_stationary(P::Matrix{Float64}, tol::Float64, maxiter::Int)
    n = size(P, 1)
    p, t = fill(1.0 / n, n), zeros(n)
    for _ in 1:maxiter
        @inbounds for j in 1:n                                   # matmul: one sequential sum per column
            s = p[1] * P[1, j]
            for i in 2:n
                s += p[i] * P[i, j]
            end
            t[j] = s
        end
        diff = 0.0
        for j in 1:n
            diff = max(diff, abs(t[j] - p[j]))
        end
        p, t = t, p
        diff < tol && return p, true
    end
    p, false
end

# exp of n numbers as gfortran compiles a loop on x86-64: pairs through libmvec's _ZGVbN2v_exp, the last one of an odd number through exp
const _HetV2 = NTuple{2,VecElement{Float64}}
const _HET_VEXP = Ref{Ptr{Cvoid}}(C_NULL)
function _het_vexp!(x::Vector{Float64})
    f = C_NULL
    if octave_exact() && Sys.ARCH === :x86_64
        if _HET_VEXP[] == C_NULL
            h = Libdl.dlopen("libmvec.so.1"; throw_error=false)
            h === nothing || (_HET_VEXP[] = Libdl.dlsym(h, :_ZGVbN2v_exp))
        end
        f = _HET_VEXP[]
    end
    i, n = 1, length(x)
    if f != C_NULL
        while i + 1 <= n
            v = ccall(f, _HetV2, (_HetV2,), (VecElement(x[i]), VecElement(x[i+1])))
            x[i], x[i+1] = v[1].value, v[2].value
            i += 2
        end
    end
    while i <= n
        x[i] = _mexp(x[i])::Float64
        i += 1
    end
    x
end

_het_seq(v) = (s = v[1]; for i in 2:length(v); s += v[i]; end; s)

"""
    y, p, P = het_rouwenhorst(rho, sigma, N, tol, maxiter)

The N-state Markov chain of a process whose log is an AR(1) with persistence `rho` and unconditional standard deviation `sigma`; the grid
`y` has stationary mean one (Dynare's `rouwenhorst`, mex/sources/heterogeneity/utils/markov.f08).
"""
function het_rouwenhorst(rho::Real, sigma::Real, N::Integer, tol::Real=1e-12, maxiter::Integer=100_000)
    p = (1.0 + rho) / 2.0
    P = zeros(N, N)
    P[1, 1] = p; P[1, 2] = 1.0 - p; P[2, 1] = 1.0 - p; P[2, 2] = p
    for k in 3:N
        A = P[1:k-1, 1:k-1]
        B1, B2, B3, B4 = zeros(k, k), zeros(k, k), zeros(k, k), zeros(k, k)
        B1[1:k-1, 1:k-1] = p .* A
        B2[1:k-1, 2:k] = (1.0 - p) .* A
        B3[2:k, 1:k-1] = (1.0 - p) .* A
        B4[2:k, 2:k] = p .* A
        P[1:k, 1:k] = ((B1 .+ B2) .+ B3) .+ B4
        P[2:k-1, :] ./= 2.0
    end
    pv, _ = _het_stationary(P, Float64(tol), Int(maxiter))
    s = Float64[-1.0 + (i - 1) * (2.0 / (N - 1)) for i in 1:N]
    mean_ = _het_seq(s .* pv)
    d = s .- mean_
    s = s .* (sigma / sqrt(_het_seq(pv .* (d .* d))))
    y = _het_vexp!(s)
    y ./= _het_seq(pv .* y)
    y, pv, P
end

"Reference dgemv('N'): y = A x, column by column."
function _het_gemv(A::Matrix{Float64}, x::Vector{Float64})
    y = zeros(size(A, 1))
    @inbounds for j in axes(A, 2)
        t = x[j]
        for i in axes(A, 1)
            y[i] += t * A[i, j]
        end
    end
    y
end

# ------------------------------------------------------------------------------------------------ interpolation
_het_flip(t::Int) = trailing_zeros(t) + 1          # gray_code.f08: the dimension (1-based) that flips at step t >= 1

"""
gray_code.f08: the corners of the cells of N points in n dimensions, in the order of the Gray code; `idx[t*N + j]` the linear index of
the corner (-1 where it has no weight), `beta[t*N + j]` its weight, from the weights `ind`, `w` (N x n) of the lower ends.
"""
function _het_corners(ind::Matrix{Int32}, w::Matrix{Float64}, dims::Vector{Int})
    N, n = size(w)
    K = 1 << n
    stride = cumprod(Int[1; dims[1:n-1]])
    lin, z, b = zeros(Int32, N), zeros(Int32, N), zeros(N)
    idx, beta = Vector{Int32}(undef, K * N), Vector{Float64}(undef, K * N)
    @inbounds for j in 1:N
        a, h, p = 0, 0, 1.0
        for k in 1:n
            v = w[j, k]
            a += stride[k] * ind[j, k]
            v == 0.0 ? (h += 1) : (p = p * v)
        end
        lin[j], z[j], b[j] = a, h, p
        idx[j] = h == 0 ? a : -1
        beta[j] = p
    end
    up = fill(false, n)
    for t in 1:K-1
        k = _het_flip(t)
        s = up[k] ? -stride[k] : stride[k]
        up[k] = !up[k]
        u = up[k]
        @inbounds for j in 1:N
            v = w[j, k]
            lin[j] += s
            if v == 1.0
                z[j] += u ? 1 : -1
            elseif v == 0.0
                z[j] += u ? -1 : 1
            else
                b[j] = b[j] * (u ? (1.0 - v) / v : v / (1.0 - v))
            end
            idx[t*N+j] = z[j] == 0 ? lin[j] : -1
            beta[t*N+j] = b[j]
        end
    end
    idx, beta
end

"""
compute_Phi_tilde_e.f08 and sparse(): the expectation of the policies at the next state as a matrix (N_sp x N_sp).
`x_bar * Phi_e` is the expectation of tomorrow's policies.
"""
function _het_phi_e(ind::Matrix{Int32}, w::Matrix{Float64}, dims::Vector{Int}, Mu::Matrix{Float64})
    Nsp, n = size(w)
    Ne = size(Mu, 1)
    K = 1 << n
    stride = cumprod(Int[1; dims[1:n-1]])
    colptr = Vector{Int}(undef, Nsp + 1)
    rows, vals = Int[], Float64[]
    sizehint!(rows, K * Ne * Nsp); sizehint!(vals, K * Ne * Nsp)
    v, pos, cu = Matrix{Float64}(undef, Ne, K), Vector{Int}(undef, K), Vector{Float64}(undef, Ne)
    order = Vector{Int}(undef, K)
    up = fill(false, n)
    colptr[1] = 1
    for j in 1:Nsp
        e = (j - 1) % Ne + 1
        a, z, nc, b = 0, 0, 0, 1.0
        fill!(up, false)
        for k in 1:n
            q = w[j, k]
            a += stride[k] * ind[j, k]
            q == 0.0 ? (z += 1) : (b = b * q)
        end
        for k in 1:Ne
            cu[k] = b * Mu[e, k]
        end
        if z == 0
            nc += 1
            v[:, nc] .= cu
            pos[nc] = a
        end
        for t in 1:K-1
            k = _het_flip(t)
            q = w[j, k]
            a += up[k] ? -stride[k] : stride[k]
            up[k] = !up[k]
            if q == 1.0
                z += up[k] ? 1 : -1
            elseif q == 0.0
                z += up[k] ? -1 : 1
            else
                r = up[k] ? (1.0 - q) / q : q / (1.0 - q)
                for m in 1:Ne
                    cu[m] = cu[m] * r
                end
            end
            if z == 0
                nc += 1
                v[:, nc] .= cu
                pos[nc] = a
            end
        end
        for i in 1:nc                                        # ascending rows
            p = i
            while p > 1 && pos[order[p-1]] > pos[i]
                order[p] = order[p-1]
                p -= 1
            end
            order[p] = i
        end
        for i in 1:nc, k in 1:Ne
            q = v[k, order[i]]
            if q != 0.0
                push!(rows, pos[order[i]] * Ne + k)
                push!(vals, q)
            end
        end
        colptr[j+1] = length(rows) + 1
    end
    SparseMatrixCSC(Nsp, Nsp, colptr, rows, vals)
end

"X * S for a dense X and a sparse S, in Octave's order."
function _het_csc_apply(X::Matrix{Float64}, S::SparseMatrixCSC{Float64,Int})
    m, nc = size(X, 1), size(S, 2)
    Y = zeros(m, nc)
    rv, nz = rowvals(S), nonzeros(S)
    @inbounds for j in 1:nc, p in nzrange(S, j)
        v, c = nz[p], rv[p]
        for i in 1:m
            Y[i, j] += X[i, c] * v
        end
    end
    Y
end

"""
expectations.f08, compute_expected_dx: the expected derivatives of the policies `x` (nx x N_sp) with respect to the n states,
nx x n x N_sp. As Dynare: with two states or more, the derivative with respect to a state whose choice is at the last grid point
(weight 0) is lost.
"""
function _het_expected_dx(x::Matrix{Float64}, ind::Matrix{Int32}, w::Matrix{Float64}, inv_h::Matrix{Float64}, Mu::Matrix{Float64}, dims::Vector{Int}, top::Bool=false)
    nx, Nsp = size(x)
    n, Ne = size(w, 2), size(Mu, 1)
    Na = Nsp ÷ Ne
    E = Array{Float64,3}(undef, nx, n, Nsp)
    if n == 1
        m = nx * (Na - 1)
        D, Y = Matrix{Float64}(undef, m, Ne), zeros(m, Ne)
        @inbounds for j in 0:Na-2, e in 1:Ne, i in 1:nx
            D[j*nx+i, e] = x[i, e+Ne*(j+1)] - x[i, e+Ne*j]
        end
        _het_gemm_nt!(Y, D, Mu)
        @inbounds for j in 1:Nsp
            h = inv_h[j, 1]
            e = (j - 1) % Ne + 1
            o = nx * Int(ind[j, 1])
            for i in 1:nx
                E[i, 1, j] = h * Y[o+i, e]
            end
        end
        return E
    end
    K = 1 << n
    stride = cumprod(Int[1; dims[1:n-1]])
    X = Matrix{Float64}(undef, nx * Na, Ne)
    for j in 0:Na-1, e in 1:Ne, i in 1:nx
        X[j*nx+i, e] = x[i, e+Ne*j]
    end
    Y = zeros(nx * Na, Ne)
    _het_gemm_nt!(Y, X, Mu)
    up = fill(false, n)
    @inbounds for j in 1:Nsp
        low, z0, b0 = 0, 0, 1.0
        for k in 1:n
            v = w[j, k]
            low += stride[k] * ind[j, k]
            v == 0.0 ? (z0 += 1) : (b0 = b0 * v)
        end
        e = (j - 1) % Ne + 1
        for k in 1:n
            wk = w[j, k]
            b = wk != 0.0 ? b0 / wk : b0
            fill!(up, false)
            z, a = z0 - (top && wk == 0.0), low
            b = -inv_h[j, k] * b
            for i in 1:nx
                E[i, k, j] = z == 0 ? b * Y[a*nx+i, e] : 0.0
            end
            for t in 1:K-1
                f = _het_flip(t)
                a += up[f] ? -stride[f] : stride[f]
                up[f] = !up[f]
                if f == k
                    b = -b
                else
                    v = w[j, f]
                    if v == 1.0
                        z += up[f] ? 1 : -1
                    elseif v == 0.0
                        z += up[f] ? -1 : 1
                    else
                        b = b * (up[f] ? (1.0 - v) / v : v / (1.0 - v))
                    end
                end
                if z == 0
                    for i in 1:nx
                        E[i, k, j] = E[i, k, j] + b * Y[a*nx+i, e]
                    end
                end
            end
        end
    end
    E
end

"C = A * M' as the reference dgemm('N','T'); C zero on entry is not assumed."
function _het_gemm_nt!(C::Matrix{Float64}, A::Matrix{Float64}, M::Matrix{Float64})
    m, k = size(A)
    n = size(M, 1)
    @inbounds for j in 1:n
        for i in 1:m
            C[i, j] = 0.0
        end
        for l in 1:k
            t = M[j, l]
            @simd for i in 1:m
                C[i, j] += t * A[i, l]
            end
        end
    end
    C
end

"expectations.f08, compute_expected_y: E = B' (mu y) for one column, into `e`; `Y` work space of the length of y."
function _het_expected_y!(e::Vector{Float64}, Y::Vector{Float64}, Ne::Int, idx::Vector{Int32}, beta::Vector{Float64}, mu::Matrix{Float64},
                          y::Vector{Float64})
    Nom = length(y)
    Na = Nom ÷ Ne
    K = length(idx) ÷ Nom
    @inbounds for j in 0:Na-1, i in 1:Ne                   # reference dgemm('N','N'): mu * reshape(y, Ne, Na)
        s = 0.0
        for l in 1:Ne
            s += y[l+Ne*j] * mu[i, l]
        end
        Y[i+Ne*j] = s
    end
    @inbounds for j in 1:Nom
        e[j] = idx[j] >= 0 ? beta[j] * Y[idx[j]*Ne+(j-1)%Ne+1] : 0.0
    end
    @inbounds for t in 1:K-1, j in 1:Nom
        a = idx[t*Nom+j]
        a >= 0 && (e[j] = e[j] + beta[t*Nom+j] * Y[a*Ne+(j-1)%Ne+1])
    end
    e
end

"""
curlyDs.f08, one column: the change of the distribution when the policies of the states change by `a` (Nom x n), written to
`out[off + inc*i]`; `acc` work space of length Nom.
"""
function _het_curly_d!(out::Array{Float64}, off::Int, inc::Int, Ne::Int, ind::Matrix{Int32}, w::Matrix{Float64}, inv_h::Matrix{Float64},
                       a::Matrix{Float64}, om::Vector{Float64}, mu::Matrix{Float64}, dims::Vector{Int}, acc::Vector{Float64}, top::Bool=false)
    Nom, n = size(w)
    Na = Nom ÷ Ne
    fill!(acc, 0.0)
    if n == 1
        @inbounds for m in 1:Nom                             # cells of different shocks are different: the order over j is the Fortran one
            c = Int(ind[m, 1]) * Ne + (m - 1) % Ne + 1
            v = inv_h[m, 1] * om[m] * a[m, 1]
            acc[c] = acc[c] - v
            acc[c+Ne] = acc[c+Ne] + v
        end
    else
        K = 1 << n
        stride = Ne .* cumprod(Int[1; dims[1:n-1]])
        up = fill(false, n)
        @inbounds for k in 1:n, q in 1:Nom
            fill!(up, false)
            z, m, b0 = -Int(top && w[q, k] == 0.0), (q - 1) % Ne, 1.0
            for d in 1:n
                v = w[q, d]
                m += stride[d] * ind[q, d]
                v == 0.0 ? (z += 1) : (b0 = b0 * v)
            end
            b = inv_h[q, k] * b0 * om[q]
            w[q, k] != 0.0 && (b = b / w[q, k])
            v = -b * a[q, k]
            z == 0 && (acc[m+1] = acc[m+1] + v)
            for t in 1:K-1
                f = _het_flip(t)
                m += up[f] ? -stride[f] : stride[f]
                up[f] = !up[f]
                if f == k
                    v = -v
                else
                    u = w[q, f]
                    if u == 1.0
                        z += up[f] ? 1 : -1
                    elseif u == 0.0
                        z += up[f] ? -1 : 1
                    else
                        v = v * (up[f] ? (1.0 - u) / u : u / (1.0 - u))
                    end
                end
                z == 0 && (acc[m+1] = acc[m+1] + v)
            end
        end
    end
    @inbounds for j in 0:Na-1, e in 1:Ne
        t = 0.0
        for l in 1:Ne
            t += mu[l, e] * acc[l+Ne*j]
        end
        out[off+inc*(e-1+Ne*j)] = t
    end
    nothing
end

"""
solve.m: the responses of the policies to news about the inputs, T periods ahead, and what they do to the aggregates and the
distribution. `x` (no x ny x N_sp) on entry the response at the date of the change; `lead` the positions of the variables that the
equations contain with a lead; `cF` (no x nl x N_sp). `exact`: E[x(+1)] with the sparse matrix Phi_e in Dynare's order of the products;
otherwise the shocks first, then the corners. `Phi_d` (nothing where the two grids are the same) takes a policy to the grid of the
distribution. Fills `curlyD` (T x Nom x ny) and `curlyY` (T x ny x nix).
"""
function _het_backward!(exact::Bool, curlyD::Array{Float64,3}, curlyY::Array{Float64,3}, lead::Vector{Int}, cF::Array{Float64,3},
                        x::Array{Float64,3}, idx::Vector{Int32}, beta::Vector{Float64}, mu::Matrix{Float64},
                        Phi_e::SparseMatrixCSC{Float64,Int}, Phi_d::Union{Nothing,SparseMatrixCSC{Float64,Int}}, st::Vector{Int},
                        ix::Vector{Int}, hist::Vector{Float64}, ind::Matrix{Int32}, w::Matrix{Float64}, inv_h::Matrix{Float64},
                        dims::Vector{Int}, top::Bool=false)
    T = size(curlyD, 1)
    no, ny, Nsp = size(x)
    nl, Ne, Nom = length(lead), size(mu, 1), length(hist)
    ns, nix = length(st), length(ix)
    m = nl * ny
    L, M = Matrix{Float64}(undef, m, Nsp), zeros(m, exact ? 0 : Nsp)
    E = zeros(m)
    acc, h, g = zeros(Nom), zeros(Nom, ns), zeros(Nom)
    for s in 1:T
        if s > 1
            _het_leads!(L, x, lead)
            exact || _het_shock_mean!(M, L, mu)
            _het_step!(x, L, M, E, cF, exact, Phi_e, idx, beta, Ne)
        end
        for y in 1:ny
            for k in 1:ns+nix
                o = k <= ns ? st[k] : ix[k-ns]
                _het_to_dist!(g, x, o, y, Phi_d)
                if k <= ns
                    copyto!(h, (k - 1) * Nom + 1, g, 1, Nom)
                else
                    c = 0.0
                    @inbounds for j in 1:Nom
                        c += g[j] * hist[j]
                    end
                    curlyY[s, y, k-ns] = c
                end
            end
            _het_curly_d!(curlyD, s + T * Nom * (y - 1), T, Ne, ind, w, inv_h, h, hist, mu, dims, acc, top)
        end
    end
    nothing
end

function _het_leads!(L::Matrix{Float64}, x::Array{Float64,3}, lead::Vector{Int})
    nl, ny = length(lead), size(x, 2)
    @inbounds for j in axes(x, 3), y in 1:ny, l in 1:nl
        L[l+nl*(y-1), j] = x[lead[l], y, j]
    end
end

# M = L(:, e', a) * mu', cell by cell of the states
function _het_shock_mean!(M::Matrix{Float64}, L::Matrix{Float64}, mu::Matrix{Float64})
    m, Nsp = size(L)
    Ne = size(mu, 1)
    @inbounds for a in 0:Nsp÷Ne-1, j in 1:Ne
        c = a * Ne + j
        for i in 1:m
            M[i, c] = 0.0
        end
        for l in 1:Ne
            t = mu[j, l]
            for i in 1:m
                M[i, c] += t * L[i, a*Ne+l]
            end
        end
    end
end

function _het_step!(x::Array{Float64,3}, L::Matrix{Float64}, M::Matrix{Float64}, E::Vector{Float64}, cF::Array{Float64,3}, exact::Bool,
                    Phi_e::SparseMatrixCSC{Float64,Int}, idx::Vector{Int32}, beta::Vector{Float64}, Ne::Int)
    no, ny, Nsp = size(x)
    m = size(L, 1)
    nl = size(cF, 2)
    K = exact ? 0 : length(idx) ÷ Nsp
    rv, nz = rowvals(Phi_e), nonzeros(Phi_e)
    @inbounds for j in 1:Nsp
        fill!(E, 0.0)
        if exact
            for p in nzrange(Phi_e, j)
                v, c = nz[p], rv[p]
                for i in 1:m
                    E[i] += L[i, c] * v
                end
            end
        else
            for t in 0:K-1
                a = idx[t*Nsp+j]
                a < 0 && continue
                v, c = beta[t*Nsp+j], a * Ne + (j - 1) % Ne + 1
                for i in 1:m
                    E[i] += M[i, c] * v
                end
            end
        end
        for y in 1:ny                                        # reference dgemm('N','N'): cF(:, :, j) * E
            for o in 1:no
                x[o, y, j] = 0.0
            end
            for l in 1:nl
                t = E[l+nl*(y-1)]
                for o in 1:no
                    x[o, y, j] += t * cF[o, l, j]
                end
            end
        end
    end
end

# the response of variable o to input y on the grid of the distribution
function _het_to_dist!(g::Vector{Float64}, x::Array{Float64,3}, o::Int, y::Int, Phi_d)
    if Phi_d === nothing
        @inbounds for j in eachindex(g)
            g[j] = x[o, y, j]
        end
    else
        rv, nz = rowvals(Phi_d), nonzeros(Phi_d)
        @inbounds for j in eachindex(g)
            t = 0.0
            for p in nzrange(Phi_d, j)
                t += x[o, y, rv[p]] * nz[p]
            end
            g[j] = t
        end
    end
end

"""
F (me x T) = E' * D' with every element summed from the first row to the last, as the reference dgemm does: E (Nom x me), D (T x Nom).
Blocks of 8 x 4 sums side by side.
"""
function _het_seq_product!(F::Matrix{Float64}, E::AbstractMatrix{Float64}, D::AbstractMatrix{Float64})
    Nom, me = size(E)
    T = size(D, 1)
    pe = zeros(8, Nom)
    pd = zeros(4, Nom)
    for i in 0:8:me-1
        ni = min(8, me - i)
        @inbounds for l in 1:Nom, k in 1:8
            pe[k, l] = k <= ni ? E[l, i+k] : 0.0
        end
        for t in 0:4:T-1
            nt = min(4, T - t)
            @inbounds for l in 1:Nom, k in 1:4
                pd[k, l] = k <= nt ? D[t+k, l] : 0.0
            end
            s = _het_block_8x4(pe, pd)
            for k in 1:nt, q in 1:ni
                F[i+q, t+k] = s[k][q]
            end
        end
    end
    F
end

@inline _het_v(pe, l) = @inbounds (pe[1, l], pe[2, l], pe[3, l], pe[4, l], pe[5, l], pe[6, l], pe[7, l], pe[8, l])
@inline _het_axpy(s::NTuple{8,Float64}, e::NTuple{8,Float64}, d::Float64) =
    (s[1] + e[1] * d, s[2] + e[2] * d, s[3] + e[3] * d, s[4] + e[4] * d, s[5] + e[5] * d, s[6] + e[6] * d, s[7] + e[7] * d, s[8] + e[8] * d)

function _het_block_8x4(pe::Matrix{Float64}, pd::Matrix{Float64})
    z = ntuple(_ -> 0.0, Val(8))
    s1, s2, s3, s4 = z, z, z, z
    @inbounds for l in axes(pe, 2)
        e = _het_v(pe, l)
        s1 = _het_axpy(s1, e, pd[1, l])
        s2 = _het_axpy(s2, e, pd[2, l])
        s3 = _het_axpy(s3, e, pd[3, l])
        s4 = _het_axpy(s4, e, pd[4, l])
    end
    (s1, s2, s3, s4)
end

# ------------------------------------------------------------------------------------------------ steady state
"interpolation.f08, interpolate: V (M x points of the policies) -> A (M x N)."
function _het_interpolate!(A::Matrix{Float64}, idx::Vector{Int32}, beta::Vector{Float64}, V::AbstractMatrix{Float64})
    M, N = size(A)
    K = length(idx) ÷ N
    @inbounds for t in 0:K-1, j in 1:N
        i = idx[t*N+j]
        if t == 0
            if i >= 0
                for k in 1:M
                    A[k, j] = beta[j] * V[k, i+1]
                end
            else
                for k in 1:M
                    A[k, j] = 0.0
                end
            end
        elseif i >= 0
            b = beta[t*N+j]
            for k in 1:M
                A[k, j] = A[k, j] + b * V[k, i+1]
            end
        end
    end
    A
end

"The ratios that `_het_forward!` multiplies: the weight of the first corner, then r_up or r_down of the dimension that flips (1 for a hard one)."
function _het_ratios(w::Matrix{Float64})
    N, n = size(w)
    K = 1 << n
    ratio = Vector{Float64}(undef, K * N)
    @inbounds for j in 1:N
        p = 1.0
        for k in 1:n
            w[j, k] != 0.0 && (p = p * w[j, k])
        end
        ratio[j] = p
    end
    up = fill(false, n)
    for t in 1:K-1
        k = _het_flip(t)
        up[k] = !up[k]
        u = up[k]
        @inbounds for j in 1:N
            v = w[j, k]
            ratio[t*N+j] = v == 1.0 || v == 0.0 ? 1.0 : u ? (1.0 - v) / v : v / (1.0 - v)
        end
    end
    ratio
end

"""
aggregate_residuals_tensor.f08, solve_distribution_tensor: `iters` steps of the distribution `d` (changed in place); the largest change
in the last step. `mut` = mu'; `acc`, `nx`, `inc` work space of the length of d.
"""
function _het_forward!(d::Vector{Float64}, idx::Vector{Int32}, ratio::Vector{Float64}, mut::Matrix{Float64}, iters::Int,
                       acc::Vector{Float64}, nx::Vector{Float64}, inc::Vector{Float64})
    Nom, Ne = length(d), size(mut, 1)
    Na, K = Nom ÷ Ne, length(idx) ÷ Nom
    diff = 0.0
    for it in 1:iters
        fill!(acc, 0.0)
        for t in 0:K-1
            @inbounds for j in 1:Nom
                inc[j] = t == 0 ? ratio[j] * d[j] : inc[j] * ratio[t*Nom+j]
                a = idx[t*Nom+j]
                a >= 0 && (acc[a*Ne+(j-1)%Ne+1] += inc[j])
            end
        end
        @inbounds for j in 0:Na-1, i in 1:Ne               # reference dgemm('N','N'): mu' * reshape(acc, Ne, Na)
            s = 0.0
            for l in 1:Ne
                s += acc[l+Ne*j] * mut[i, l]
            end
            nx[i+Ne*j] = s
        end
        if it == iters
            @inbounds for j in 1:Nom
                q = abs(d[j] - nx[j])
                q > diff && (diff = q)
            end
        end
        copyto!(d, nx)
    end
    diff
end
