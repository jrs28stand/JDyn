# Order 3 for the news-shock method (obc_order = 3), used by both formulations (src/obc_ho.jl, src/obc_regime_ho.jl).
# Port of pydyn/obc_ho3.py (the executable specification; docs/OBC_ACCURACY.md), GPL-3.0-or-later. The construction (pruned base
# simulation, first-order bound offset, expected path of the pruned system) follows T. D. Holden's DynareOBC; the pruned third-order
# recursion is that of Dynare 7.2's simult_.m (Andreasen, Fernandez-Villaverde and Rubio-Ramirez, 2018).
#
# Pruned system (deviations; x1, x2, x3 the state parts of the previous period's components y1, y2, y3):
#   y1 = ghx x1 + ghu u
#   y2 = ghx x2 + (ghxx x1x1 + 2 ghxu x1u + ghuu uu + ghs2) / 2
#   y3 = ghx x3 + ghxx x1x2 + ghxu x2u + (ghxxx x1x1x1 + ghuuu uuu) / 6 + (ghxxu x1x1u + ghxuu x1uu + ghxss x1 + ghuss u) / 2
# The expected path needs s1 = E x1, W = E x1 x1', s2 = E x2, Z = E x2 x1', s3 = E x3, T = E x1 x1 x1, which follow a linear
# recursion (`_o3_expected_path`, the slow reference). The gap path is therefore affine in the time-t values of
# (y1 + y2 + y3, x1, x1x1, x2x1, x1x1x1, o_pre), with coefficients obtained once per parameter set by propagating each functional
# backwards through the recursion (`_o3_maps`).

"""
Third-order terms of a higher-order news solver (declaration-order rows). `ghxxxf`: `ghxxx` on the distinct monomials
`x_a x_b x_c`, `a <= b <= c` (`ia, ib, ic`); `iu, ju` the distinct `x_i x_j`.
"""
struct ObcO3
    ghxxx::Matrix{Float64}
    ghxxxf::Matrix{Float64}
    ghxxu::Matrix{Float64}
    ghxuu::Matrix{Float64}
    ghuuu::Matrix{Float64}
    ghxss::Matrix{Float64}
    ghuss::Matrix{Float64}
    M1::Matrix{Float64}          # the terms linear in x1 of E y3: (ghxss + ghxuu vec(Sigma)) / 2
    iu::Vector{Int}
    ju::Vector{Int}
    ia::Vector{Int}
    ib::Vector{Int}
    ic::Vector{Int}
    # work space of one period
    cub::Vector{Float64}         # monomials of x1
    k12::Vector{Float64}         # x1 (x) x2
    k2u::Vector{Float64}         # x2 (x) u
    k11u::Vector{Float64}        # x1 (x) x1 (x) u
    k1uu::Vector{Float64}        # x1 (x) u (x) u
    kuuu::Vector{Float64}
    y3::Vector{Float64}
end

# number of columns of z at order 3: y total (n), x1, x1x1, x2x1, x1x1x1, o_pre (n)
_o3_nz(t::ObcO3, n::Int, ns::Int) = 2n + ns + length(t.iu) + ns^2 + length(t.ia)

function _o3_terms(dr, ov::Vector{Int}, n::Int, ns::Int, nx::Int, Sigma::Matrix{Float64})
    r(k) = _dr_rows(dr[k], ov)
    ghxxx, ghxxu, ghxuu, ghuuu, ghxss, ghuss = r("ghxxx"), r("ghxxu"), r("ghxuu"), r("ghuuu"), r("ghxss"), r("ghuss")
    iu = [i for i in 1:ns for j in i:ns]
    ju = [j for i in 1:ns for j in i:ns]
    idx = [(a, b, c) for a in 1:ns for b in a:ns for c in b:ns]
    ia, ib, ic = Int[t[1] for t in idx], Int[t[2] for t in idx], Int[t[3] for t in idx]
    ghxxxf = zeros(n, length(idx))
    for (m, (a, b, c)) in enumerate(idx)
        mult = a == c ? 1.0 : (a == b || b == c) ? 3.0 : 6.0
        col = ((a - 1) * ns + b - 1) * ns + c
        @views ghxxxf[:, m] .= mult .* ghxxx[:, col]
    end
    M1 = copy(ghxss)
    vS = vec(Sigma)
    for a in 1:ns
        @views mul!(M1[:, a], ghxuu[:, (a-1)*nx^2+1:a*nx^2], vS, 1.0, 1.0)
    end
    M1 .*= 0.5
    ObcO3(ghxxx, ghxxxf, ghxxu, ghxuu, ghuuu, ghxss, ghuss, M1, iu, ju, ia, ib, ic,
          zeros(length(idx)), zeros(ns^2), zeros(ns * nx), zeros(ns^2 * nx), zeros(ns * nx^2), zeros(nx^3), zeros(n))
end

# k[(a-1) * length(y) + b] = x[a] y[b]
function _kron_to!(k::AbstractVector, x::AbstractVector, y::AbstractVector)
    m = length(y)
    @inbounds for a in eachindex(x), b in 1:m
        k[(a-1)*m+b] = x[a] * y[b]
    end
    k
end

"""
    _o3_step!(y3, t, ghx, ghxx, ghxu, x1, x2, x3, u) -> y3

The third-order component from the previous period's state components and the shock.
"""
function _o3_step!(y3::Vector{Float64}, t::ObcO3, ghx, ghxx, ghxu, x1, x2, x3, u)
    cub = t.cub
    @inbounds for m in eachindex(cub)
        cub[m] = x1[t.ia[m]] * x1[t.ib[m]] * x1[t.ic[m]]
    end
    ns, nx = length(x1), length(u)
    _kron_to!(t.k12, x1, x2)
    _kron_to!(t.k2u, x2, u)
    @inbounds for a in 1:ns, b in 1:ns, e in 1:nx
        t.k11u[((a-1)*ns+b-1)*nx+e] = x1[a] * x1[b] * u[e]
    end
    @inbounds for a in 1:ns, e in 1:nx, f in 1:nx
        t.k1uu[((a-1)*nx+e-1)*nx+f] = x1[a] * u[e] * u[f]
    end
    @inbounds for e in 1:nx, f in 1:nx, g in 1:nx
        t.kuuu[((e-1)*nx+f-1)*nx+g] = u[e] * u[f] * u[g]
    end
    mul!(y3, ghx, x3)
    mul!(y3, ghxx, t.k12, 1.0, 1.0)
    mul!(y3, ghxu, t.k2u, 1.0, 1.0)
    mul!(y3, t.ghxxxf, cub, 1 / 6, 1.0)
    mul!(y3, t.ghuuu, t.kuuu, 1 / 6, 1.0)
    mul!(y3, t.ghxxu, t.k11u, 0.5, 1.0)
    mul!(y3, t.ghxuu, t.k1uu, 0.5, 1.0)
    mul!(y3, t.ghxss, x1, 0.5, 1.0)
    mul!(y3, t.ghuss, u, 0.5, 1.0)
    y3
end

# z of one period from the realised components: tot = y1 + y2 + y3, x1, x2, o_pre
function _o3_z!(z::AbstractVector, t::ObcO3, tot, x1, x2, o_pre)
    n, ns = length(o_pre), length(x1)
    @inbounds begin
        copyto!(z, 1, tot, 1, n)
        p = n
        for a in 1:ns
            z[p+a] = x1[a]
        end
        p += ns
        for m in eachindex(t.iu)
            z[p+m] = x1[t.iu[m]] * x1[t.ju[m]]
        end
        p += length(t.iu)
        for i in 1:ns, j in 1:ns
            z[p+(i-1)*ns+j] = x2[i] * x1[j]
        end
        p += ns^2
        for m in eachindex(t.ia)
            z[p+m] = x1[t.ia[m]] * x1[t.ib[m]] * x1[t.ic[m]]
        end
        p += length(t.ia)
        copyto!(z, p + 1, o_pre, 1, n)
    end
    z
end

# z from expected moments (the fast IRFs): W = E x1 x1', Z = E x2 x1', T3[a,b,c] = E x1_a x1_b x1_c
function _o3_z_moments!(z::AbstractVector, t::ObcO3, tot, s1, W, Z, T3, o_pre)
    n, ns = length(o_pre), length(s1)
    copyto!(z, 1, tot, 1, n)
    p = n
    z[p+1:p+ns] .= s1
    p += ns
    for m in eachindex(t.iu)
        z[p+m] = W[t.iu[m], t.ju[m]]
    end
    p += length(t.iu)
    for i in 1:ns, j in 1:ns
        z[p+(i-1)*ns+j] = Z[i, j]
    end
    p += ns^2
    for m in eachindex(t.ia)
        z[p+m] = T3[t.ia[m], t.ib[m], t.ic[m]]
    end
    p += length(t.ia)
    copyto!(z, p + 1, o_pre, 1, n)
    z
end

"""
    _o3_maps(h, aC, aB, aA, H) -> (G, c0)

Affine maps of the functionals `f_t = aC E_{t-1} + aB E_t + aA E_{t+1}`, `t = 1..H`, of the expected path at order 3: `f = c0 + G z`
(row `(f - 1) H + t`; the lag of the first period and the shock are added by the caller), `z` as `_o3_z!`. `h`: `ObcHO` or
`ObcHORegime`. Each functional `a` is propagated backwards: the coefficients of `a . E y(t+k)` on the time-t moments follow from those
one period earlier by the adjoint of the moment recursion. Work per functional and period `O(ns^4)`.
"""
function _o3_maps(h, aC::AbstractMatrix, aB::AbstractMatrix, aA::AbstractMatrix, H::Int)
    t = h.o3::ObcO3
    n, ns, nx, sv = h.n, h.ns, h.nx, h.sv
    m = size(aB, 1)
    nq, nc3 = length(t.iu), length(t.ia)
    nz = _o3_nz(t, n, ns)
    G, c0 = zeros(m * H, nz), zeros(m * H)
    F, ghx, P, SigS = h.ghxs, h.ghx, h.P, h.SigS
    H2 = h.ghxx[sv, :]                                       # rows G_i of the states
    C3 = t.ghxxx[sv, :]
    M1s = t.M1[sv, :]
    g = h.c2[sv]
    GS = h.ghus * h.Sigma                                    # ns x nx
    Xus = Matrix{Float64}(undef, ns * nx, ns)                # (i, e) x a: ghxu of state i on x_a u_e
    for a in 1:ns, e in 1:nx, i in 1:ns
        Xus[(e-1)*ns+i, a] = h.ghxu[sv[i], (a-1)*nx+e]
    end
    vS = vec(SigS)
    rz = zeros(nz)                                           # the coefficient row of one period
    com, comn, ext, extn = zeros(ns), zeros(ns), zeros(ns), zeros(ns)
    L2, L2n, LZ, LZn, LZF, tmp2 = (zeros(ns, ns) for _ in 1:6)
    L3 = zeros(ns, ns^2)                                     # (a, (b, c)): the symmetric tensor L3[a,b,c]
    X3, Y3 = zeros(ns, ns^2), zeros(ns^2, ns)
    V3 = zeros(ns^2, ns)
    LZGS = zeros(ns, nx)
    w2, w3 = zeros(ns^2), zeros(ns^3)
    a_y = zeros(n)
    aP, aPn = zeros(n), zeros(n)
    for f in 1:m, (A, off) in ((aB, 0), (aA, -1), (aC, 1))   # period k of the path enters row t = k + 1 + off
        base = (f - 1) * H
        copyto!(a_y, view(A, f, :))
        all(iszero, a_y) && continue
        # k = 0: on y1 + y2 + y3 and o_pre
        r = 1 + off
        if 1 <= r <= H
            @inbounds for i in 1:n
                G[base+r, i] += a_y[i]
                G[base+r, nz-n+i] += a_y[i]
            end
        end
        mul!(com, ghx', a_y)
        mul!(ext, t.M1', a_y)
        mul!(w2, h.ghxx', a_y)
        @inbounds for j in 1:ns, i in 1:ns
            L2[i, j] = 0.5 * w2[(i-1)*ns+j]
            LZ[i, j] = w2[(i-1)*ns+j]
        end
        mul!(w3, t.ghxxx', a_y)
        @inbounds for a in 1:ns, b in 1:ns, c in 1:ns
            L3[a, (c-1)*ns+b] = w3[((a-1)*ns+b-1)*ns+c] / 6
        end
        c = dot(a_y, h.c2)
        mul!(aP, P', a_y)
        for k in 1:H
            r = k + 1 + off
            if 1 <= r <= H
                row = base + r
                c0[row] += c
                @inbounds for i in 1:ns
                    G[row, sv[i]] += com[i]
                    G[row, n+i] += ext[i]
                end
                p = n + ns
                @inbounds for q in 1:nq
                    i, j = t.iu[q], t.ju[q]
                    G[row, p+q] += i == j ? L2[i, i] : L2[i, j] + L2[j, i]
                end
                p += nq
                @inbounds for i in 1:ns, j in 1:ns
                    G[row, p+(i-1)*ns+j] += LZ[i, j]
                end
                p += ns^2
                @inbounds for q in 1:nc3
                    a, b, cc = t.ia[q], t.ib[q], t.ic[q]
                    mult = a == cc ? 1.0 : (a == b || b == cc) ? 3.0 : 6.0
                    G[row, p+q] += mult * L3[a, (cc-1)*ns+b]
                end
                p += nc3
                @inbounds for i in 1:n
                    G[row, p+i] += aP[i]
                end
            end
            k == H && break
            # one period further ahead
            mul!(LZF, LZ, F)
            mul!(V3, H2', LZF, 0.5, 0.0)                     # V[(a,b), c], (a,b) row-major, symmetric in (a, b)
            copyto!(X3, L3)
            for _ in 1:3                                     # contract each index with F, cycling the axes
                mul!(Y3, X3', F)
                copyto!(X3, Y3)                              # reshape (ns^2, ns) -> (ns, ns^2), column-major
            end
            mul!(w3, C3', com)                               # sum_i com_i ghxxx_i, row-major (a, b, c)
            @inbounds for a in 1:ns, b in 1:ns, cc in 1:ns
                s = (V3[(a-1)*ns+b, cc] + V3[(b-1)*ns+cc, a] + V3[(cc-1)*ns+a, b]) / 3
                X3[a, (cc-1)*ns+b] += s + w3[((a-1)*ns+b-1)*ns+cc] / 6
            end
            mul!(w2, H2', com)                               # sum_i com_i G_i
            mul!(tmp2, L2, F)
            mul!(L2n, F', tmp2)
            mul!(LZn, F', LZF)
            @inbounds for j in 1:ns, i in 1:ns
                L2n[i, j] += 0.5 * w2[(i-1)*ns+j]
                LZn[i, j] += w2[(i-1)*ns+j]
            end
            # linear in x1
            mul!(extn, F', ext)
            mul!(LZGS, LZ, GS)
            mul!(extn, Xus', vec(LZGS), 1.0, 1.0)
            v1 = LZ' * g
            mul!(extn, F', v1, 1.0, 1.0)
            v2 = L3 * vS                                     # sum_{bc} L3[a,b,c] SigS[b,c]
            mul!(extn, F', v2, 3.0, 1.0)
            mul!(extn, M1s', com, 1.0, 1.0)
            c += dot(L2, SigS) + dot(com, g)
            mul!(comn, F', com)
            com, comn = comn, com
            ext, extn = extn, ext
            L2, L2n = L2n, L2
            LZ, LZn = LZn, LZ
            copyto!(L3, X3)
            mul!(aPn, P', aP)
            aP, aPn = aPn, aP
        end
    end
    G, c0
end

"""
    _o3_expected_path(h, y1, y2, y3, o_pre) -> Matrix

The expected total deviation (declaration order, `N + 1` rows) at order 3 by the forward recursion of the moments (the slow reference
of `_o3_maps`).
"""
function _o3_expected_path(h, y1, y2, y3, o_pre)
    t = h.o3::ObcO3
    N, n, ns, nx, sv = h.N, h.n, h.ns, h.nx, h.sv
    F, G, SigS, Sig = h.ghxs, h.ghus, h.SigS, h.Sigma
    H2 = h.ghxx[sv, :]
    g = h.c2[sv]
    Xus = Matrix{Float64}(undef, ns * nx, ns)
    for a in 1:ns, e in 1:nx, i in 1:ns
        Xus[(e-1)*ns+i, a] = h.ghxu[sv[i], (a-1)*nx+e]
    end
    out = zeros(N + 1, n)
    m1, m2, m3 = Vector{Float64}(y1), Vector{Float64}(y2), Vector{Float64}(y3)
    x1, x2 = m1[sv], m2[sv]
    W, Z = x1 * x1', x2 * x1'
    T3 = [x1[a] * x1[b] * x1[c] for a in 1:ns, b in 1:ns, c in 1:ns]
    Tv = zeros(ns^3)
    o = Vector{Float64}(o_pre)
    for k in 0:N
        if k > 0
            s1, s2, s3 = m1[sv], m2[sv], m3[sv]
            for a in 1:ns, b in 1:ns, c in 1:ns
                Tv[((a-1)*ns+b-1)*ns+c] = T3[a, b, c]
            end
            vZ = vec(permutedims(Z))                          # (i, j) row-major
            m3n = h.ghx * s3 .+ h.ghxx * vZ .+ t.ghxxx * Tv ./ 6 .+ t.M1 * s1
            m2 = h.ghx * s2 .+ 0.5 .* (h.ghxx * vec(permutedims(W))) .+ h.c2
            m1 = h.ghx * s1
            m3 = m3n
            Fs = F * s1
            Zn = F * Z * F'
            for i in 1:ns
                Gi = [H2[i, (a-1)*ns+b] for a in 1:ns, b in 1:ns]
                TG = [sum(Gi[a, b] * T3[a, b, c] for a in 1:ns, b in 1:ns) for c in 1:ns]
                Zn[i, :] .+= 0.5 .* (F * TG)
                Xi = [Xus[(e-1)*ns+i, a] for a in 1:ns, e in 1:nx]
                Zn[i, :] .+= G * (Sig' * (Xi' * s1))
                Zn[i, :] .+= g[i] .* Fs
            end
            Z = Zn
            U = copy(T3)
            for _ in 1:3                                      # contract each index with F, cycling the axes
                Ur = reshape(U, ns, ns^2)
                U = reshape(permutedims(F * Ur), ns, ns, ns)
            end
            for a in 1:ns, b in 1:ns, c in 1:ns
                U[a, b, c] += Fs[a] * SigS[b, c] + Fs[b] * SigS[a, c] + Fs[c] * SigS[a, b]
            end
            T3 = U
            W = F * W * F' .+ SigS
            o = h.P * o
        end
        out[k+1, :] = m1 .+ m2 .+ m3 .+ o
    end
    out
end
