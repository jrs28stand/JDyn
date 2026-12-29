# The structural VAR with constant parameters behind the MS-SBVAR toolbox: data matrices, identifying restrictions, the prior of Sims and
# Zha, posterior matrices and the posterior mode of A0 and A+. `ms_estimation` starts Dynare's C programs from this estimate; `sbvar`
# reports it (ms_sbvar_sbvar.jl).
#
# Ported from pydyn (pydyn/ms_sbvar/numerics.py), which follows matlab/ms-sbvar/identification/{exclusions,lower_cholesky,upper_cholesky}.m
# and svar_global_identification_check.m of Dynare 7.2 (Copyright (C) 2011-2026 Dynare Team) and, from contrib/ms-sbvar/TZcode/MatlabFiles
# (Copyright (C) 1997-2012 Tao Zha; csminwel.m also Christopher A. Sims), fn_dataxy.m, sye.m, fn_rnrprior_covres_dobs.m, fn_rlrprior.m,
# fn_rlrpostr.m, fn_dlrpostr.m, fn_a0freefun.m, fn_a0freegrad.m, fn_tran_b2a.m, fn_tran_a2b.m, fn_gfmean.m, csminwel.m, csminit.m,
# bfgsi.m, numgradcd.m; GPL-3.0-or-later, modified in 2026.
#
# Notation of the m-files: row t of y A0 = x A+ + e; equation i has the free parameters b_i and g_i with A0(:,i) = U_i b_i and
# A+(:,i) = V_i g_i. Products, factorisations and solutions are Octave's where the reference libraries are installed (in both modes: the
# C programs then start from the same bits as in Dynare).

_ms_err(msg) = throw(ModelError(msg, :dynare))

_ms_mul(A, B; ta=false, tb=false, same=false) = omtimes(A, B; ta=ta, tb=tb, same=same)
_ms_mv(A, x) = vec(omtimes(A, reshape(x, :, 1)))
_ms_dot(a, b; same=false) = omtimes(reshape(a, :, 1), reshape(b, :, 1); ta=true, same=same)[1]
_ms_qr_r(A) = ref_available() ? oqr_r(A) : Matrix{Float64}(qr(A).R)
_ms_lu_absdiag(A) = abs.(diag(ref_available() ? _rgetrf(A)[1] : lu(A; check=false).factors))
_ms_chol(A) = try
    ochol(A)
catch e
    e isa LinearAlgebra.PosDefException || rethrow()
    _ms_err("chol: input matrix must be positive definite")
end

"Octave 8.4's `null`: the right singular vectors of the singular values up to `max(size(A))*s(1)*eps`."
function _ms_null(A::Matrix{Float64})
    _, s, Vt = osvd_econ(A)
    r = count(>(maximum(size(A)) * s[1] * eps()), s)
    r >= size(A, 2) && return zeros(size(A, 2), 0)
    Z = permutedims(Vt)[:, r+1:end]
    Z[abs.(Z).<eps()] .= 0.0
    Z
end

# ------------------------------------------------------------------------------------------------ identification/*.m
"`Z = zeros(n,n); Z(1:size(M,1),1:size(M,2)) = M` (the matrix grows where `M` is larger, as in MATLAB): `(Z, size(M))`."
function _ms_padded(M::Matrix{Float64}, n::Int)
    Z = zeros(max(n, size(M, 1)), max(n, size(M, 2)))
    isempty(M) || (Z[1:size(M, 1), 1:size(M, 2)] = M)
    Z, isempty(M) ? (0, 0) : size(M)
end

"`exclusions.m`: `(U, V, Q, R)` with `Q_i a_i = 0` for the contemporaneous and `R_i f_i = 0` for the lagged coefficients of equation `i`."
function _ms_exclusions(nvar, nlags, Qi::Vector{Matrix{Float64}}, Ri::Vector{Matrix{Float64}}, constants_exclusion::Bool)
    k = nlags * nvar + 1
    U, V, Qs, Rs = Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[]
    have = min(length(Qi), length(Ri))
    have < nvar && _ms_err("index ($(have + 1)): out of bound; value $(have + 1) out of bound $have (the restrictions cover fewer " *
                           "equations than there are observed variables)")
    for n in 1:nvar
        Q, _ = _ms_padded(Qi[n], nvar)
        R, sz = _ms_padded(Ri[n], k)
        (size(Q, 2) > nvar || size(R, 2) > k) &&
            _ms_err("svar_identification: equation $n has a restriction on a lag beyond nlags = $nlags or on a variable that is not observed")
        if constants_exclusion
            sz[1] + 1 > size(R, 1) && (R = vcat(R, zeros(sz[1] + 1 - size(R, 1), k)))
            R[sz[1]+1, k] = 1.0
        end
        push!(U, _ms_null(Q)); push!(V, _ms_null(R)); push!(Qs, Q); push!(Rs, R)
    end
    U, V, Qs, Rs
end

"`upper_cholesky.m` / `lower_cholesky.m`: `(U, V)`. Upper: equation `i` leaves out the variables before the `i`-th; lower: those after it."
function _ms_cholesky_restrictions(nvar, nlags, constants_exclusion::Bool, upper::Bool)
    k = nlags * nvar + 1
    Q = zeros(nvar, nvar, nvar)
    for i in 2:nvar
        if upper
            Q[i-1, i-1, i] = 1.0
            Q[:, :, i] .+= Q[:, :, i-1]
        else
            for r in 1:nvar-i+1
                Q[r, r+i-1, i-1] = 1.0
            end
        end
    end
    U, V = Matrix{Float64}[], Matrix{Float64}[]
    for n in 1:nvar
        R = zeros(k, k)
        constants_exclusion && (R[min(n, k), k] = 1.0)
        push!(U, _ms_null(Q[:, :, n])); push!(V, _ms_null(R))
    end
    U, V
end

_ms_rank(A) = (s = osvdvals(A); isempty(s) ? 0 : count(>(maximum(size(A)) * s[1] * eps()), s))

"The rank test of `svar_global_identification_check.m` (Rubio-Ramirez, Waggoner and Zha 2010) at one random matrix."
function _ms_globally_identified(nvar, nlags, Qi, Ri, rng)
    _, _, Q, R = _ms_exclusions(nvar, nlags, Qi, Ri, false)
    n = nvar * (nlags + 1)
    big, ranks = Matrix{Float64}[], zeros(nvar)
    for j in 1:nvar
        M = zeros(n, n)
        M[1:nvar, 1:nvar] = Q[j][1:nvar, :]
        M[nvar+1:end, nvar+1:end] = R[j][1:end-1, 1:end-1]
        push!(big, M)
        ranks[j] = _ms_rank(M)
    end
    order = sortperm(ranks; rev=true, alg=MergeSort)                 # sortrows(QQranks, -2)
    for j in 1:nvar
        X = Random.rand!(rng, Matrix{Float64}(undef, n, nvar))
        M = vcat(_ms_mul(big[order[j]], X), Matrix{Float64}(I, j, nvar))
        _ms_rank(M) < nvar && return false
    end
    true
end

# ------------------------------------------------------------------------------------------------ data and prior
"`fn_dataxy.m` without dummy observations: `phi` holds the lags and the constant, `y` the left-hand side."
struct MsData
    phi::Matrix{Float64}
    y::Matrix{Float64}
    xtx::Matrix{Float64}
    xty::Matrix{Float64}
    yty::Matrix{Float64}
end
_ms_fss(d::MsData) = size(d.y, 1)

function _ms_lagged(z::Matrix{Float64}, nlags::Int)
    T, n = size(z)
    phi = ones(T - nlags, n * nlags + 1)
    for k in 1:nlags
        phi[:, n*(k-1)+1:n*k] = z[nlags-k+1:T-k, :]
    end
    phi, z[nlags+1:end, :]
end

function _ms_data_matrices(z, nlags)
    size(z, 1) > nlags || _ms_err("the sample has $(size(z, 1)) observations, too few for nlags = $nlags")
    phi, y = _ms_lagged(z, nlags)
    xr, yr = _ms_qr_r(phi), _ms_qr_r(y)
    MsData(phi, y, _ms_mul(xr, xr; ta=true, same=true), _ms_mul(phi, y; ta=true), _ms_mul(yr, yr; ta=true, same=true))
end

"`ek'*ek/(nSample-lags)` of the autoregression of one variable (`sye.m`)."
function _ms_residual_variance(x::Vector{Float64}, nlags)
    phi, y = _ms_lagged(reshape(x, :, 1), nlags)
    xr = _ms_qr_r(phi)
    b = ref_available() ? omldivide(xr, omldivide_upper_trans(xr, _ms_mul(phi, y; ta=true))) : phi \ y
    e = vec(y .- _ms_mul(phi, b))
    _ms_dot(e, e; same=true) / (length(x) - nlags)
end

"""
`fn_rnrprior_covres_dobs.m`: `(Pi, H0, Hp)`, the random walk mean and the prior covariances of `A0` and `A+ | A0` (the same for every
equation). `mu`: the six hyperparameters; `dummies`: with the dummy observations for unit roots and cointegration.
"""
function _ms_prior(freq, nlags, z::Matrix{Float64}, mu::Vector{Float64}, dummies::Bool)
    n = size(z, 2)
    k = n * nlags + 1
    sg = [_ms_residual_variance(z[:, j], nlags) for j in 1:n]
    a = b = 0.0
    if freq == 12                                                   # monthly: the decay of the quarterly prior
        last_ = 1.0 / _gpow(Float64(ceil(Int, nlags / 3)), mu[4])
        b = nlags == 1 ? 0.0 : (0.0 - _mlog(last_)) / (1 - nlags)
        a = _mexp(-b)
    end
    pbid = zeros(k)
    for i in 1:nlags
        d2 = freq == 12 ? _gpow(a * _mexp(b * i * mu[4]), 2.0) : freq == 4 ? _gpow(1.0 / _gpow(Float64(i), mu[4]), 2.0) :
             _ms_err("Incompatibility with lags, check the possible errors!!!")
        for j in 1:n
            pbid[(i-1)*n+j] = d2 / sg[j]
        end
    end
    m1 = _gpow(mu[1], 2.0)
    H0 = Matrix(Diagonal([m1 * (1.0 / s) for s in sg]))
    pbida = (m1 * _gpow(mu[2], 2.0)) .* pbid
    pbida[end] = m1 * _gpow(mu[3], 2.0)
    local Hp
    if dummies
        bar = zeros(n + 1, k)
        bar[n+1, k] = 1.0
        start = [_ssum(view(z, 1:nlags, j)) / nlags for j in 1:n]
        for j in 1:n, m in 0:nlags-1
            bar[n+1, n*m+j] = start[j]
            bar[j, n*m+j] = start[j]
        end
        bar[1:n, :] .*= mu[5]
        bar[n+1, :] .*= mu[6]
        r = _ms_qr_r(bar)
        Hp = oinv(Matrix(Diagonal(1.0 ./ pbida)) .+ _ms_mul(r, r; ta=true, same=true))
    else
        Hp = Matrix(Diagonal(pbida))
    end
    Matrix{Float64}(I, k, n), H0, Hp
end

"`Pmat`, `H0inv`, `Hpinv` (posterior) and `Ptld`, `H0invtld`, `Hpinvtld` (prior under the restrictions), per equation."
struct MsPosterior
    P::Vector{Matrix{Float64}}
    H0inv::Vector{Matrix{Float64}}
    Hpinv::Vector{Matrix{Float64}}
    Pt::Vector{Matrix{Float64}}
    H0invt::Vector{Matrix{Float64}}
    Hpinvt::Vector{Matrix{Float64}}
end

"`fn_rlrprior.m` and `fn_rlrpostr.m`; without a prior (`Hp === nothing`) `fn_dlrpostr.m`."
function _ms_posterior(d::MsData, U, V, Pi, H0, Hp)
    out = MsPosterior((Matrix{Float64}[] for _ in 1:6)...)
    for (u, v) in zip(U, V)
        local Hpi, P, H0i
        if Hp !== nothing
            HpPi = omldivide(Hp, Pi)
            Hpt = _ms_mul(v, omldivide(Hp, v); ta=true)
            Pt = _ms_mul(_ms_mul(omldivide(Hpt, Matrix(permutedims(v))), HpPi), u)
            H0t = (_ms_mul(u, omldivide(H0, u); ta=true) .+ _ms_mul(_ms_mul(_ms_mul(u, Pi; ta=true, tb=true), HpPi), u)) .-
                  _ms_mul(_ms_mul(Pt, Hpt; ta=true), Pt)
            Hpi = _ms_mul(_ms_mul(v, d.xtx; ta=true), v) .+ Hpt
            P1 = _ms_mul(_ms_mul(v, d.xty; ta=true), u) .+ _ms_mul(Hpt, Pt)
            P = omldivide(Hpi, P1)
            H0i = ((_ms_mul(_ms_mul(u, d.yty; ta=true), u) .+ H0t) .+ _ms_mul(_ms_mul(Pt, Hpt; ta=true), Pt)) .- _ms_mul(P1, P; ta=true)
            push!(out.Pt, Pt); push!(out.H0invt, H0t); push!(out.Hpinvt, Hpt)
        else
            Hpi = _ms_mul(_ms_mul(v, d.xtx; ta=true), v)
            P1 = _ms_mul(_ms_mul(v, d.xty; ta=true), u)
            P = omldivide(Hpi, P1)
            H0i = _ms_mul(_ms_mul(u, d.yty; ta=true), u) .- _ms_mul(P1, P; ta=true)
        end
        push!(out.P, P); push!(out.H0inv, H0i); push!(out.Hpinv, Hpi)
    end
    out
end

# ------------------------------------------------------------------------------------------------ the posterior mode of A0
function _ms_cuts(U)
    out = UnitRange{Int}[]
    at = 0
    for u in U
        push!(out, at+1:at+size(u, 2))
        at += size(u, 2)
    end
    out
end

"`fn_tran_b2a.m`: `A0` from the free parameters."
_ms_b2a(b, U) = reduce(hcat, [_ms_mv(u, b[c]) for (u, c) in zip(U, _ms_cuts(U))])
"`fn_tran_a2b.m`."
_ms_a2b(A0, U) = reduce(vcat, [vec(_ms_mul(u, A0[:, j:j]; ta=true)) for (j, u) in enumerate(U)])
"`fn_gfmean.m`: `A+` at the mean of its posterior given `A0`."
_ms_aplus(b, P, V, U) = reduce(hcat, [_ms_mv(v, _ms_mv(p, b[c])) for (v, p, c) in zip(V, P, _ms_cuts(U))])

"Minus the log posterior kernel of the free parameters of `A0` (`fn_a0freefun.m`) and its gradient (`fn_a0freegrad.m`)."
struct MsA0Kernel
    U::Vector{Matrix{Float64}}
    fss::Float64
    H::Vector{Matrix{Float64}}
    cuts::Vector{UnitRange{Int}}
end
MsA0Kernel(U, fss, H) = MsA0Kernel(U, Float64(fss), H, _ms_cuts(U))

function _ms_value(k::MsA0Kernel, b::Vector{Float64})
    tra = 0.0
    for (H, c) in zip(k.H, k.cuts)
        bj = reshape(b[c], :, 1)
        tra += _ms_mul(_ms_mul(0.5 .* bj, H; ta=true), bj)[1]
    end
    -k.fss * _ssum(map(_mlog, _ms_lu_absdiag(_ms_b2a(b, k.U)))) + tra
end

function _ms_gradient(k::MsA0Kernel, b::Vector{Float64})
    g = reduce(vcat, [_ms_mv(H, b[c]) for (H, c) in zip(k.H, k.cuts)])
    B = oinv(Matrix(permutedims(_ms_b2a(b, k.U))))
    for (j, (u, c)) in enumerate(zip(k.U, k.cuts))
        x = k.fss .* B[:, j]
        for (i, at) in enumerate(c)
            g[at] -= _ms_dot(x, u[:, i])
        end
    end
    g
end

"`numgradcd.m`: `(gradient, bad)`."
function _ms_numgrad(k::MsA0Kernel, x::Vector{Float64})
    step = _gpow(eps(), 1 / 3)
    sg = all(!=(0), x) ? x ./ abs.(x) : ones(length(x))
    dh = (step .* max.(abs.(x), 1.0)) .* sg
    dh = (x .+ dh) .- x
    g = zeros(length(x)); bad = false
    for i in eachindex(x)
        up, down = copy(x), copy(x)
        up[i] = x[i] + dh[i]; down[i] = x[i] - dh[i]
        v = _ms_value(k, up) - _ms_value(k, down)
        abs(v) < 1e15 ? (g[i] = v) : (bad = true)
    end
    g ./ (2 .* dh), bad
end

struct MsMode
    f::Float64
    x::Vector{Float64}
    g::Vector{Float64}
    H::Matrix{Float64}
    itct::Int
    fcount::Int
    retcode::Int
end

const _MS_MESSAGES = Dict(1 => "zero gradient", 6 => "smallest step still improving too slow, reversed gradient",
                          5 => "largest step still improving too fast", 4 => "back and forth on step length never finished",
                          2 => "back and forth on step length never finished", 3 => "smallest step still improving too slow",
                          7 => "warning: possible inaccuracy in H matrix")

_ms_fmt(f, x...) = Printf.format(Printf.Format(f), x...)

"`csminit.m`: `(f, x, function evaluations, return code)`."
function _ms_line_search(k::MsA0Kernel, x0, f0, g, badg, H, verbose)
    ANGLE, THETA, FCHANGE, MINLAMB, MINDFAC = 0.005, 0.3, 1000.0, 1e-9, 0.01
    x, fhat, fcount, lam = x0, f0, 0, 1.0
    gnorm = _onorm(g)
    if gnorm < 1e-12 && !badg
        verbose && println("Norm of dx ", 0)
        return fhat, x, fcount, 1
    end
    dx = _ms_mv(-H, g)
    dxnorm = _onorm(dx)
    if dxnorm > 1e12
        verbose && println("Near-singular H problem.")
        dx = dx .* FCHANGE ./ dxnorm
    end
    dfhat = _ms_dot(dx, g)
    if !badg
        a = -dfhat / (gnorm * dxnorm)
        if a < ANGLE
            dx = dx .- (ANGLE * dxnorm / gnorm + dfhat / (gnorm * gnorm)) .* g
            dx = dx .* dxnorm ./ _onorm(dx)
            dfhat = _ms_dot(dx, g)
            verbose && println(_ms_fmt("Correct for low angle: %g", a))
        end
    end
    verbose && println(_ms_fmt("Predicted improvement: %18.9f", -dfhat / 2))
    factor, shrink, lam_max, lam_peak, f_peak = 3.0, true, Inf, 0.0, f0
    while true
        at = x0 .+ dx .* lam
        f = _ms_value(k, at)
        verbose && println(_ms_fmt("lambda = %10.5g; f = %20.7f", lam, f))
        if f < fhat
            fhat, x = f, at
        end
        fcount += 1
        if badg
            shrinks, grows = f0 - f < 0, false
        else
            shrinks = f0 - f < max(-THETA * dfhat * lam, 0.0)
            grows = lam > 0 && f0 - f > -(1 - THETA) * dfhat * lam
        end
        done = false
        retcode = 0
        if shrinks && (lam > lam_peak || lam < 0)
            if lam > 0 && (!shrink || lam / factor <= lam_peak)
                shrink = true
                factor = _gpow(factor, 0.6)
                while lam / factor <= lam_peak
                    factor = _gpow(factor, 0.6)
                end
                if abs(factor - 1) < MINDFAC
                    retcode, done = abs(lam) < 4 ? 2 : 7, true
                end
            end
            lam_peak < lam < lam_max && (lam_max = lam)
            lam = lam / factor
            if abs(lam) < MINLAMB
                if lam > 0 && f0 <= fhat
                    lam = -lam * _gpow(factor, 6.0)
                else
                    retcode, done = lam < 0 ? 6 : 3, true
                end
            end
        elseif (grows && lam > 0) || (shrinks && 0 < lam <= lam_peak)
            if shrink
                shrink = false
                factor = _gpow(factor, 0.6)
                if abs(factor - 1) < MINDFAC
                    retcode, done = abs(lam) < 4 ? 4 : 7, true
                end
            end
            if f < f_peak && lam > 0
                f_peak, lam_peak = f, lam
                lam_max <= lam_peak && (lam_max = lam_peak * factor * factor)
            end
            lam = lam * factor
            if abs(lam) > 1e20
                retcode, done = 5, true
            end
        else
            retcode, done = factor < 1.2 ? 7 : 0, true
        end
        if done
            verbose && println(_ms_fmt("Norm of dx %10.5g", dxnorm))
            return fhat, x, fcount, retcode
        end
    end
end

"`bfgsi.m`."
function _ms_bfgs(H, dg, dx, verbose)
    Hdg = _ms_mv(H, dg)
    dgdx = _ms_dot(dg, dx)
    if abs(dgdx) > 1e-12
        return (H .+ (1 + _ms_dot(dg, Hdg) / dgdx) .* (dx .* dx') ./ dgdx) .- ((dx .* Hdg') .+ (Hdg .* dx')) ./ dgdx
    end
    verbose && println("bfgs update failed.")
    H
end

"One line search of `csminwel.m`: value, point, gradient (nothing where none was computed), whether the gradient is bad, return code."
struct _MsTry
    f::Float64
    x::Vector{Float64}
    g::Union{Nothing,Vector{Float64}}
    bad::Bool
    rc::Int
end

"""
`csminwel.m` of Tao Zha's files with the analytic gradient of `MsA0Kernel`, from the inverse Hessian `eye`. It is not Dynare's
`csminwel1.m`: the choice among the three line searches and the convergence test differ, and the last accepted gradient is kept when a step
fails. `rng`: for the search direction after a cliff.
"""
function _ms_csminwel(k::MsA0Kernel, x0::Vector{Float64}, crit, nit, rng, verbose)
    nx = length(x0)
    f0 = _ms_value(k, x0)
    if f0 > 1e50
        verbose && println("Bad initial parameter.")
        _ms_err("csminwel: Bad initial parameter.")
    end
    x, f, H, g, badg = x0, f0, Matrix{Float64}(I, nx, nx), _ms_gradient(k, x0), false
    itct = fcount = 0
    gh = nothing
    while true
        if verbose
            println("-----------------\n-----------------\n", _ms_fmt("f at the beginning of new iteration, %20.10f", f))
            println("x = ", join((_ms_fmt("%15.8g", v) * (i % 5 == 0 || i == nx ? "\n" : "") for (i, v) in enumerate(x))))
        end
        itct += 1
        best = _MsTry[]
        f1, x1, fc, rc1 = _ms_line_search(k, x, f, g, badg, H, verbose)
        fcount += fc
        none = _MsTry(f, x, nothing, true, 101)
        if rc1 == 1
            append!(best, (_MsTry(f, x1, nothing, true, 1), _MsTry(f, x, nothing, true, 1), _MsTry(f, x, nothing, true, 1)))
        else
            g1 = rc1 in (2, 4) ? nothing : _ms_gradient(k, x1)
            bad1 = g1 === nothing
            push!(best, _MsTry(f1, x1, g1, bad1, rc1))
            if bad1
                verbose && println("\n************************* Random search. *****************************************\n",
                                   "************************* Random search. *****************************************\n",
                                   "Cliff.  Perturbing search direction.")
                u = Random.rand!(rng, Vector{Float64}(undef, nx))
                f2, x2, fc, rc2 = _ms_line_search(k, x, f, g, badg, H .+ Matrix(Diagonal(diag(H) .* u)), verbose)
                fcount += fc
                g2, bad2, third = nothing, true, none
                if f2 < f
                    if !(rc2 in (2, 4))
                        g2, bad2 = _ms_gradient(k, x2), false
                        verbose && println("badg2 = 0")
                    end
                    if bad2
                        verbose && println("Cliff again.  Try traversing")
                        away = _onorm(x2 .- x1)
                        if !(away < 1e-13)
                            slope = ((f2 - f1) / _gpow(away, 2.0)) .* (x2 .- x1)
                            f3, x3, fc, rc3 = _ms_line_search(k, x, f, slope, false, Matrix{Float64}(I, nx, nx), verbose)
                            fcount += fc
                            g3 = rc3 in (2, 4) ? nothing : _ms_gradient(k, x3)
                            (verbose && g3 !== nothing) && println("badg3 = 0")
                            third = _MsTry(f3, x3, g3, g3 === nothing, rc3)
                        end
                    end
                end
                push!(best, _MsTry(f2, x2, g2, bad2, rc2), third)
            else
                push!(best, none, none)
            end
        end
        ih = findfirst(i -> best[i].f < f && !best[i].bad, (3, 2, 1))
        local fh, xh, badgh, rc
        if ih !== nothing
            j = (3, 2, 1)[ih]
            verbose && println("ih = ", j)
            fh, xh, gh, badgh, rc = best[j].f, best[j].x, best[j].g, best[j].bad, best[j].rc
        else
            j = argmin([b.f for b in best])
            verbose && println("ih = ", j)
            fh, xh, rc = best[j].f, best[j].x, best[j].rc
            gh === nothing && (gh = _ms_numgrad(k, xh)[1])          # later iterations keep the gradient of the last accepted point
            badgh = true
        end
        stuck = abs(fh - f) < crit
        !badg && !badgh && !stuck && (H = _ms_bfgs(H, gh .- g, xh .- x, verbose))
        verbose && println("----\n", _ms_fmt("Improvement on iteration %d = %18.9f", itct, f - fh))
        done = itct > nit || stuck
        if verbose
            itct > nit ? println("iteration count termination") : stuck && println("improvement < crit termination")
            haskey(_MS_MESSAGES, rc) && println(_MS_MESSAGES[rc])
        end
        f, x, g, badg = fh, xh, gh, badgh
        done && return MsMode(fh, xh, gh, H, itct, fcount, rc)
    end
end

# ------------------------------------------------------------------------------------------------ the estimate
"What `ms_sbvar_setup.m` and `msstart2.m` compute before they part."
struct MsEstimate
    data::MsData
    U::Vector{Matrix{Float64}}
    V::Vector{Matrix{Float64}}
    post::MsPosterior
    H0::Union{Nothing,Matrix{Float64}}
    Hp::Union{Nothing,Matrix{Float64}}
    A0::Matrix{Float64}
    Aplus::Matrix{Float64}
    A0inv::Union{Nothing,Matrix{Float64}}
    mode::Union{Nothing,MsMode}
end

"""
The posterior mode (the ML estimate without prior) of the constant-parameter SBVAR. `restrictions()` gives `(U, V)`; `reduced_form`: the
contemporaneous recursive reduced form, from the Cholesky factor of the posterior, without restrictions.
"""
function _ms_estimate(z, nlags, freq, mu, restrictions, bayesian, reduced_form, rng, verbose)
    d = _ms_data_matrices(z, nlags)
    n = size(d.y, 2)
    if reduced_form
        U = [Matrix{Float64}(I, n, n) for _ in 1:n]
        V = [Matrix{Float64}(I, size(d.phi, 2), size(d.phi, 2)) for _ in 1:n]
    else
        U, V = restrictions()
        minimum(u -> size(u, 2), U) == 0 && _ms_err("A0: restrictions give no free parameters in one of equations")
        minimum(v -> size(v, 2), V) == 0 && _ms_err("Aplus: Restrictions in give no free parameters in one of equations")
    end
    Pi, H0, Hp = bayesian ? _ms_prior(freq, nlags, z, mu, true) : (nothing, nothing, nothing)
    post = _ms_posterior(d, U, V, Pi, H0, Hp)
    if reduced_form
        A0inv = _ms_chol(post.H0inv[1] ./ _ms_fss(d))
        A0 = oinv(A0inv)
        return MsEstimate(d, U, V, post, H0, Hp, A0, _ms_mul(post.P[1], A0), A0inv, nothing)
    end
    x0 = 10 .* Random.rand!(rng, Vector{Float64}(undef, sum(u -> size(u, 2), U)))
    m = _ms_csminwel(MsA0Kernel(U, _ms_fss(d), post.H0inv), x0, 1.0e-9, 10000, rng, verbose)
    A0 = _ms_b2a(m.x, U)
    MsEstimate(d, U, V, post, H0, Hp, A0, _ms_aplus(_ms_a2b(A0, U), post.P, V, U), nothing, m)
end
