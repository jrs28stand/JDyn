# Reference-LAPACK `dsyev('V','U')` (symmetric eigenproblem) with the reference BLAS operation order, in pure Julia.
#
# Octave's `eig` of a symmetric matrix calls dsyev from the system's liblapack/libblas (on Debian/Ubuntu the netlib reference
# build, LAPACK 3.12), whose rounding differs from the OpenBLAS Julia ships with by a few ulp; an optimiser that takes an eigen
# decomposition every iteration (CMA-ES) would then drift away from Octave's run. This is a transcription of dsyev with
# dsytd2 (unblocked tridiagonalisation, used by dsytrd up to n = 32), dorgtr/dorg2l, and dsteqr with their reference BLAS
# kernels (dnrm2, dsymv, ddot, daxpy, dsyr2, dgemv, dger, dscal, dswap), LAPACK 3.12.0 (BSD-3-Clause, the LAPACK authors).
# It covers 2 <= n <= 32 and matrices whose norms need no scaling; other cases return `nothing` (callers fall back to
# Julia's LAPACK). Checked against Octave 8.4's eig on random symmetric matrices (test/test_optimizers.jl).

_dnrm2_ref(x::AbstractVector) = (s = 0.0; for v in x; a = abs(v); s += a * a; end; sqrt(s))   # amed branch of the 3.12 dnrm2

function _dlarfg!(A::Matrix{Float64}, ialpha::Int, jalpha::Int, xrows::UnitRange{Int}, xcol::Int, n::Int)
    # dlarfg(n, A(ialpha,jalpha), A(xrows, xcol)): returns tau; alpha := beta, x := v
    n <= 1 && return 0.0
    alpha = A[ialpha, jalpha]
    xnorm = _dnrm2_ref(view(A, xrows, xcol))
    xnorm == 0 && return 0.0
    hyp = let xa = abs(alpha), ya = abs(xnorm), w = max(xa, ya), z = min(xa, ya)
        (z == 0 || w > floatmax(Float64)) ? w : w * sqrt(1 + (z / w)^2)
    end
    beta = -copysign(hyp, alpha)
    safmin = floatmin(Float64) / (eps(Float64) / 2)
    abs(beta) < safmin && return NaN                     # needs the rescaling loop: caller falls back
    tau = (beta - alpha) / beta
    scal = 1 / (alpha - beta)
    for i in xrows
        A[i, xcol] = scal * A[i, xcol]
    end
    A[ialpha, jalpha] = beta
    tau
end

_dlapy2_1(g) = (xa = abs(g); w = max(xa, 1.0); z = min(xa, 1.0); z == 0 ? w : w * sqrt(1 + (z / w)^2))

function _dlaev2(a, b, c)
    sm = a + c; df = a - c; adf = abs(df); tb = b + b; ab = abs(tb)
    if abs(a) > abs(c)
        acmx, acmn = a, c
    else
        acmx, acmn = c, a
    end
    rt = adf > ab ? adf * sqrt(1 + (ab / adf)^2) : (adf < ab ? ab * sqrt(1 + (adf / ab)^2) : ab * sqrt(2.0))
    if sm < 0
        rt1 = 0.5 * (sm - rt); sgn1 = -1; rt2 = (acmx / rt1) * acmn - (b / rt1) * b
    elseif sm > 0
        rt1 = 0.5 * (sm + rt); sgn1 = 1; rt2 = (acmx / rt1) * acmn - (b / rt1) * b
    else
        rt1 = 0.5 * rt; rt2 = -0.5 * rt; sgn1 = 1
    end
    if df >= 0
        cs = df + rt; sgn2 = 1
    else
        cs = df - rt; sgn2 = -1
    end
    acs = abs(cs)
    if acs > ab
        ct = -tb / cs; sn1 = 1 / sqrt(1 + ct * ct); cs1 = ct * sn1
    elseif ab == 0
        cs1 = 1.0; sn1 = 0.0
    else
        tn = -cs / tb; cs1 = 1 / sqrt(1 + tn * tn); sn1 = tn * cs1
    end
    if sgn1 == sgn2
        tn = cs1; cs1 = -sn1; sn1 = tn
    end
    rt1, rt2, cs1, sn1
end

# dlasr('R','V',direct,n rows, mm columns, c, s, Z(:, col0:))
function _dlasr_rv!(Z::Matrix{Float64}, col0::Int, mm::Int, c::Vector{Float64}, s::Vector{Float64}, c0::Int, forward::Bool)
    n = size(Z, 1)
    js = forward ? (1:mm-1) : (mm-1:-1:1)
    for j in js
        ct = c[c0+j-1]; st = s[c0+j-1]
        if ct != 1 || st != 0
            for i in 1:n
                temp = Z[i, col0+j]
                Z[i, col0+j] = ct * temp - st * Z[i, col0+j-1]
                Z[i, col0+j-1] = st * temp + ct * Z[i, col0+j-1]
            end
        end
    end
end

"""
    syev_reference(C) -> (w, V) or nothing

Eigenvalues (ascending) and eigenvectors of the symmetric matrix `C` (upper triangle used) as the reference LAPACK `dsyev('V','U')`.
"""
function syev_reference(C::AbstractMatrix{Float64})
    n = size(C, 1)
    (2 <= n <= 32) || return nothing
    A = Matrix{Float64}(C)
    anrm = 0.0
    for j in 1:n, i in 1:j
        v = abs(A[i, j]); (anrm < v || isnan(v)) && (anrm = v)
    end
    isfinite(anrm) || return nothing
    smlnum = floatmin(Float64) / eps(Float64)
    (anrm > 0 && anrm < sqrt(smlnum)) && return nothing
    anrm > sqrt(1 / smlnum) && return nothing
    # ---- dsytd2, UPLO = 'U'
    d = zeros(n); e = zeros(n); tau = zeros(n)
    for i in n-1:-1:1
        taui = _dlarfg!(A, i, i + 1, 1:i-1, i + 1, i)
        isnan(taui) && return nothing
        e[i] = A[i, i+1]
        if taui != 0
            A[i, i+1] = 1.0
            # tau(1:i) = dsymv('U', i, taui, A, A(1:i, i+1), beta = 0)
            y = zeros(i)
            for j in 1:i
                temp1 = taui * A[j, i+1]
                temp2 = 0.0
                for k in 1:j-1
                    y[k] = y[k] + temp1 * A[k, j]
                    temp2 = temp2 + A[k, j] * A[k, i+1]
                end
                y[j] = y[j] + temp1 * A[j, j] + taui * temp2
            end
            dot = 0.0
            for k in 1:i
                dot = dot + y[k] * A[k, i+1]
            end
            alpha = -0.5 * taui * dot
            for k in 1:i
                y[k] = y[k] + alpha * A[k, i+1]
            end
            # dsyr2('U', i, -1, v = A(1:i, i+1), w = y, A)
            for j in 1:i
                if A[j, i+1] != 0 || y[j] != 0
                    temp1 = -1.0 * y[j]
                    temp2 = -1.0 * A[j, i+1]
                    for k in 1:j
                        A[k, j] = A[k, j] + A[k, i+1] * temp1 + y[k] * temp2
                    end
                end
            end
            A[i, i+1] = e[i]
        end
        d[i+1] = A[i+1, i+1]
        tau[i] = taui
    end
    d[1] = A[1, 1]
    # ---- dorgtr, UPLO = 'U' -> dorg2l(n-1, n-1, n-1)
    for j in 1:n-1
        for i in 1:j-1
            A[i, j] = A[i, j+1]
        end
        A[n, j] = 0.0
    end
    for i in 1:n-1
        A[i, n] = 0.0
    end
    A[n, n] = 1.0
    m = n - 1; nn = n - 1; k = n - 1
    work = zeros(n)
    for i in 1:k
        ii = nn - k + i
        A[m-nn+ii, ii] = 1.0
        # dlarf('Left', m-nn+ii, ii-1, v = A(1:, ii), tau(i), C = A(1:, 1:ii-1))
        rows = m - nn + ii
        t = tau[i]
        if t != 0
            lastv = rows
            while lastv > 0 && A[lastv, ii] == 0
                lastv -= 1
            end
            lastc = 0                                 # iladlc: last non-zero column of C(1:lastv, 1:ii-1)
            if lastv > 0
                lastc = ii - 1
                while lastc > 0 && all(==(0), view(A, 1:lastv, lastc))
                    lastc -= 1
                end
            end
            if lastv > 0
                for j in 1:lastc                       # dgemv('T'): work = C' v
                    temp = 0.0
                    for r in 1:lastv
                        temp = temp + A[r, j] * A[r, ii]
                    end
                    work[j] = 0.0 + temp
                end
                for j in 1:lastc                       # dger: C -= tau v work'
                    if work[j] != 0
                        temp = -t * work[j]
                        for r in 1:lastv
                            A[r, j] = A[r, j] + A[r, ii] * temp
                        end
                    end
                end
            end
        end
        for r in 1:rows-1
            A[r, ii] = -tau[i] * A[r, ii]
        end
        A[rows, ii] = 1.0 - tau[i]
        for l in rows+1:m
            A[l, ii] = 0.0
        end
    end
    # ---- dsteqr('V')
    eps_ = eps(Float64) / 2; eps2 = eps_^2
    safmin = floatmin(Float64); safmax = 1 / safmin
    ssfmax = sqrt(safmax) / 3; ssfmin = sqrt(safmin) / eps2
    w1 = zeros(n); w2 = zeros(n)                      # work(1:n-1) = c, work(n:2n-2) = s
    nmaxit = n * 30; jtot = 0; l1 = 1; nm1 = n - 1
    while true
        l1 > n && break
        l1 > 1 && (e[l1-1] = 0.0)
        m = n
        if l1 <= nm1
            for mm_ in l1:nm1
                tst = abs(e[mm_])
                if tst == 0
                    m = mm_; break
                end
                if tst <= (sqrt(abs(d[mm_])) * sqrt(abs(d[mm_+1]))) * eps_
                    e[mm_] = 0.0
                    m = mm_; break
                end
            end
        end
        l = l1; lsv = l; lend = m; lendsv = lend; l1 = m + 1
        lend == l && continue
        anorm = abs(d[lend])
        for i in l:lend-1
            s_ = abs(d[i]); (anorm < s_ || isnan(s_)) && (anorm = s_)
            s_ = abs(e[i]); (anorm < s_ || isnan(s_)) && (anorm = s_)
        end
        anorm == 0 && continue
        (anorm > ssfmax || anorm < ssfmin) && return nothing
        if abs(d[lend]) < abs(d[l])
            lend = lsv; l = lendsv
        end
        if lend > l
            while true
                mm_ = lend
                if l != lend
                    for q in l:lend-1
                        tst = abs(e[q])^2
                        if tst <= (eps2 * abs(d[q])) * abs(d[q+1]) + safmin
                            mm_ = q; break
                        end
                    end
                end
                m = mm_
                m < lend && (e[m] = 0.0)
                p = d[l]
                if m == l
                    d[l] = p
                    l += 1
                    l <= lend && continue
                    break
                end
                if m == l + 1
                    rt1, rt2, c, s = _dlaev2(d[l], e[l], d[l+1])
                    w1[l] = c; w2[l] = s
                    _dlasr_rv!(A, l, 2, w1, w2, l, false)
                    d[l] = rt1; d[l+1] = rt2; e[l] = 0.0
                    l += 2
                    l <= lend && continue
                    break
                end
                jtot == nmaxit && break
                jtot += 1
                g = (d[l+1] - p) / (2 * e[l])
                r = _dlapy2_1(g)
                g = d[m] - p + (e[l] / (g + copysign(r, g)))
                s = 1.0; c = 1.0; p = 0.0
                for i in m-1:-1:l
                    f = s * e[i]; b = c * e[i]
                    c, s, r = _dlartg(g, f)
                    i != m - 1 && (e[i+1] = r)
                    g = d[i+1] - p
                    r = (d[i] - g) * s + 2 * c * b
                    p = s * r
                    d[i+1] = g + p
                    g = c * r - b
                    w1[i] = c; w2[i] = -s
                end
                _dlasr_rv!(A, l, m - l + 1, w1, w2, l, false)
                d[l] = d[l] - p
                e[l] = g
            end
        else
            while true
                mm_ = lend
                if l != lend
                    for q in l:-1:lend+1
                        tst = abs(e[q-1])^2
                        if tst <= (eps2 * abs(d[q])) * abs(d[q-1]) + safmin
                            mm_ = q; break
                        end
                    end
                end
                m = mm_
                m > lend && (e[m-1] = 0.0)
                p = d[l]
                if m == l
                    d[l] = p
                    l -= 1
                    l >= lend && continue
                    break
                end
                if m == l - 1
                    rt1, rt2, c, s = _dlaev2(d[l-1], e[l-1], d[l])
                    w1[m] = c; w2[m] = s
                    _dlasr_rv!(A, l - 1, 2, w1, w2, m, true)
                    d[l-1] = rt1; d[l] = rt2; e[l-1] = 0.0
                    l -= 2
                    l >= lend && continue
                    break
                end
                jtot == nmaxit && break
                jtot += 1
                g = (d[l-1] - p) / (2 * e[l-1])
                r = _dlapy2_1(g)
                g = d[m] - p + (e[l-1] / (g + copysign(r, g)))
                s = 1.0; c = 1.0; p = 0.0
                for i in m:l-1
                    f = s * e[i]; b = c * e[i]
                    c, s, r = _dlartg(g, f)
                    i != m && (e[i-1] = r)
                    g = d[i] - p
                    r = (d[i+1] - g) * s + 2 * c * b
                    p = s * r
                    d[i] = g + p
                    g = c * r - b
                    w1[i] = c; w2[i] = s
                end
                _dlasr_rv!(A, m, l - m + 1, w1, w2, m, true)
                d[l] = d[l] - p
                e[l-1] = g
            end
        end
        jtot < nmaxit || break
    end
    jtot >= nmaxit && n > 0 && any(!=(0), view(e, 1:n-1)) && return nothing     # no convergence: fall back
    # selection sort of the eigenvalues, swapping the eigenvectors (dsteqr, label 160)
    for ii in 2:n
        i = ii - 1; kk = i; p = d[i]
        for j in ii:n
            if d[j] < p
                kk = j; p = d[j]
            end
        end
        if kk != i
            d[kk] = d[i]; d[i] = p
            for r in 1:n
                A[r, i], A[r, kk] = A[r, kk], A[r, i]
            end
        end
    end
    d, A
end
