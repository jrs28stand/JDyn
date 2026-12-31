# First-order perturbation solution (port of pydyn/perturbation.py, after Dynare's dyn_first_order_solver.m).

struct BlanchardKahnError <: Exception
    msg::String
    penalty::Float64          # Dynare's info(2) (a measure of the violation), NaN if not computed; used by estimation
    eigenvalues::Vector{ComplexF64}   # the generalised eigenvalues when the order condition failed (else empty)
    code::Int                         # Dynare's info(1) when it is not one of the QZ ones (401-403 cycle, 411-413 logarithmic reduction); 0: not given
    BlanchardKahnError(msg::String, penalty::Float64, eigenvalues::Vector{ComplexF64}, code::Int=0) = new(msg, penalty, eigenvalues, code)
end
BlanchardKahnError(msg::AbstractString) = BlanchardKahnError(String(msg), NaN, ComplexF64[])
BlanchardKahnError(msg::AbstractString, penalty::Real) = BlanchardKahnError(String(msg), Float64(penalty), ComplexF64[])
Base.showerror(io::IO, e::BlanchardKahnError) = print(io, "BlanchardKahnError: ", e.msg)
"""
    bk_info_vector(e::BlanchardKahnError) -> [code, info(2), info(3)]

The `info` vector resol.m returns for a failure of the first-order solution: 2 the QZ decomposition failed (dgges info, n), 3 no stable
equilibrium, 4 indeterminacy, 5 rank failure (info(2) = the penalty), 6 a Jacobian that is not finite, 7 an eigenvalue close to 0/0.
"""
function bk_info_vector(e::BlanchardKahnError)
    e.code != 0 && return [Float64(e.code), e.penalty, NaN]          # the reductions' info(1): 401-403 cycle, 411-413 logarithmic
    msg = e.msg
    mt = match(r"dgges info=(-?\d+)(?:, n=(\d+))?", msg)
    mt !== nothing && return [2.0, parse(Float64, mt.captures[1]), mt.captures[2] === nothing ? NaN : parse(Float64, mt.captures[2])]
    occursin("NaN or Inf", msg) && return [6.0, NaN, NaN]
    occursin("0/0", msg) && return [7.0, NaN, NaN]
    code = occursin("rank condition", msg) ? 5.0 : occursin("indeterminacy", msg) ? 4.0 : 3.0
    [code, e.penalty, NaN]
end

struct LoglinearError <: Exception
    msg::String
    penalty::Float64          # resol.m's info(2) = sum(ys(ys < 1e-16).^2) (NaN if not computed)
end
LoglinearError(msg::AbstractString) = LoglinearError(String(msg), NaN)
Base.showerror(io::IO, e::LoglinearError) = print(io, "LoglinearError: ", e.msg)

"Dynare's default: generalised eigenvalues below this in modulus count as stable."
const QZ_CRITERIUM = 1.0 + 1e-6
"Dynare's options_.qz_zero_threshold."
const QZ_ZERO_THRESHOLD = 1e-6

"""
    FirstOrderSolution

`y_t - ys = G (y_{t-1} - ys) + H u_t`, variables in declaration order. `ghx(sol)` / `ghu(sol)` reproduce
Dynare's `oo_.dr.ghx` / `oo_.dr.ghu` (rows in decision-rule order `order_var`, `ghx` columns restricted
to the state variables `state_var`); all indices are 1-based.
"""
struct FirstOrderSolution
    ys::Vector{Float64}
    G::Matrix{Float64}
    H::Matrix{Float64}
    order_var::Vector{Int}
    state_var::Vector{Int}
    eigenvalues::Vector{ComplexF64}
    jacobian::Matrix{Float64}
    params::Vector{Float64}
    loglinear::Bool
    steady_state::Vector{Float64}       # the steady state in levels
    extra::NamedTuple                   # from the QZ step, in levels as Dynare's dr: gx, hx (= dr.Gy), sdim, edim, nd, full_rank, backward
end
FirstOrderSolution(ys, G, H, order_var, state_var, eigenvalues, jacobian, params, loglinear, steady_state) =
    FirstOrderSolution(ys, G, H, order_var, state_var, eigenvalues, jacobian, params, loglinear, steady_state, (;))
ghx(s::FirstOrderSolution) = s.G[s.order_var, s.state_var]
ghu(s::FirstOrderSolution) = s.H[s.order_var, :]

"Decision rule as a Dict in the form `simulate` / `irf` take (Dynare's oo_.dr fields)."
function as_dr(s::FirstOrderSolution)
    d = Dict{String,Any}("ys" => s.ys, "order_var" => s.order_var, "state_var" => s.state_var, "ghx" => ghx(s), "ghu" => ghu(s), "order" => 1)
    s.loglinear && (d["in_levels"] = (ys=s.steady_state, gx=get(s.extra, :gx, nothing), Gy=get(s.extra, :hx, nothing), params=s.params))     # read by src/varexo_det.jl
    d
end

"Deviations from the steady state after a one-off shock vector at t=1; size (periods, n)."
function irf(s::FirstOrderSolution, shock::AbstractVector; periods::Int=40)
    out = zeros(periods, size(s.G, 1))
    y = s.H * Float64.(shock)
    for t in 1:periods
        out[t, :] .= y
        y = s.G * y
    end
    out
end

"""
    simulate(sol::FirstOrderSolution, shocks; y0=nothing) -> (T, n) levels

Simulate for a (T, n_exo) shock array from `y0` (levels, default the steady state). Like Dynare's
`simult_` (and `simulate(dr, ...)` for a decision-rule Dict), the result is in levels (in logs for a
`loglinear` solution); subtract `sol.ys'` for deviations.
"""
simulate(s::FirstOrderSolution, shocks::AbstractMatrix; y0=nothing) = simulate(as_dr(s), shocks; order=1, y0=y0)

"Dynare's decision-rule ordering: static, purely backward, mixed, purely forward."
function dr_ordering(lli::AbstractMatrix)
    lag = lli[:, 1] .> 0
    lead = lli[:, 3] .> 0
    idx = collect(1:length(lag))
    static, pred, both, fwrd = idx[.!lag .& .!lead], idx[lag .& .!lead], idx[lag .& lead], idx[.!lag .& lead]
    vcat(static, pred, both, fwrd), vcat(pred, both),
        (nstatic=length(static), npred=length(pred), nboth=length(both), nfwrd=length(fwrd))
end

# ---------------------------------------------------------------------- ordered QZ
# Dynare's mjdgges: LAPACK dgges with a selection function, so that the decomposition and the ordering
# are one call (Julia's schur + ordschur! is dgges3 followed by dtgsen, 20-40% slower on these sizes).
# The criterion is read from a per-thread slot set just before the ccall (no task switch can happen
# between the two).
const _QZ_CRIT = fill(QZ_CRITERIUM, 1)

function _qz_select(ar::Ptr{Float64}, ai::Ptr{Float64}, b::Ptr{Float64})::LinearAlgebra.BlasInt
    c = @inbounds _QZ_CRIT[Threads.threadid()]
    re, im, bb = unsafe_load(ar), unsafe_load(ai), unsafe_load(b)
    LinearAlgebra.BlasInt(re * re + im * im < c * c * bb * bb)
end

"""
    _ordered_qz(E, D, qz_criterium) -> (S, T, Z, alpha, beta, sdim)

Real generalised Schur form of the pencil (E, D) with the generalised eigenvalues alpha/beta of modulus
below `qz_criterium` first. In default mode the ordering is `_reorder_qz!` (qz_reorder.jl), otherwise dgges's own. Falls back to `schur` + `ordschur!` when LAPACK reports that rounding made
the reordering ambiguous (info n+2 / n+3).
"""
function _ordered_qz(E::Matrix{Float64}, D::Matrix{Float64}, qz_criterium::Real, own::Bool=!octave_exact())
    n = size(E, 1)
    A, B = copy(E), copy(D)
    sdim = Ref{_BlasInt}(0); info = Ref{_BlasInt}(0)
    alphar, alphai, beta = zeros(n), zeros(n), zeros(n)
    vsl = zeros(1, 1); vsr = zeros(n, n)
    lwork = 8n + 16 + 32n
    work = zeros(lwork); bwork = zeros(_BlasInt, n)
    sel = @cfunction(_qz_select, _BlasInt, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}))
    tid = Threads.threadid()
    length(_QZ_CRIT) < tid && append!(_QZ_CRIT, fill(QZ_CRITERIUM, tid - length(_QZ_CRIT)))
    _QZ_CRIT[tid] = Float64(qz_criterium)
    ccall((LinearAlgebra.BLAS.@blasfunc(dgges_), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
          (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ptr{Cvoid}, Ref{_BlasInt}, Ptr{Float64}, Ref{_BlasInt},
           Ptr{Float64}, Ref{_BlasInt}, Ref{_BlasInt}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64},
           Ref{_BlasInt}, Ptr{Float64}, Ref{_BlasInt}, Ptr{Float64}, Ref{_BlasInt}, Ptr{_BlasInt}, Ref{_BlasInt},
           Clong, Clong, Clong),
          'N', 'V', own ? 'N' : 'S', sel, n, A, max(1, n), B, max(1, n), sdim, alphar, alphai, beta, vsl, 1, vsr, max(1, n),
          work, lwork, bwork, info, 1, 1, 1)
    if own
        if info[] == 0
            sd = _reorder_qz!(A, B, vsr, Float64(qz_criterium), alphar, alphai, beta)
            sd >= 0 && return A, B, vsr, complex.(alphar, alphai), beta, sd
        end
        return _ordered_qz(E, D, qz_criterium, false)
    end
    if info[] == 0
        return A, B, vsr, complex.(alphar, alphai), beta, Int(sdim[])
    elseif info[] < 0 || info[] <= n
        throw(BlanchardKahnError("generalised Schur decomposition failed (LAPACK dgges info=$(info[]))"))
    end
    GS = schur(E, D)
    select = abs.(GS.α) .< qz_criterium .* abs.(GS.β)
    ordschur!(GS, select)
    GS.S, GS.T, GS.Z, Vector{ComplexF64}(GS.α), Vector{Float64}(real.(GS.β)), count(select)
end

"`A \\ B` of small matrices, or nothing for a singular `A`."
function _small_solution(A, B)
    n, r = size(B)
    PB = _padded(B)
    _solve_small!(_padded(A), PB, n, r) && all(isfinite, PB) ? PB[1:n, 1:r] : nothing
end
"`(w11 / T11) * (S11 / w11)` for the leading `k` rows and columns of the ordered Schur form, or nothing for a singular `w11`."
function _small_transition(w::Matrix{Float64}, S::Matrix{Float64}, T::Matrix{Float64}, k::Int)
    X, V, R, C = (_padded(k, k) for _ in 1:4)
    @inbounds for j in 1:k
        for i in 1:k; X[i, j] = w[i, j]; end                          # X T11 = w11, column by column
        for l in 1:j-1
            t = T[l, j]
            @simd for i in 1:k; X[i, j] -= X[i, l] * t; end
        end
        d = 1.0 / T[j, j]
        @simd for i in 1:k; X[i, j] *= d; end
        for i in 1:k; V[i, j] = w[j, i]; R[i, j] = S[j, i]; end        # w11' Y' = S11'
    end
    _solve_small!(V, R, k, k) || return nothing
    _tmul!(C, X, R, k, k, k, 1.0, true, false)
    all(isfinite, C) ? C[1:k, 1:k] : nothing
end

"""
Multiply the equations and the variables of `[A[:, sv] B[:, ov] C[:, jv] D]` by powers of two (nothing is rounded) that bring the coefficients to about the same size, and return the
scale of each variable. The Schur decomposition is exact up to rounding of its LARGEST numbers: an equation with coefficients of 1e-5 beside others of 1 loses five digits. First
the geometric mean of every row and column is brought to one, in turn (this does not depend on the units that the model is written in), then the largest number of every row and
column. Nothing is done (`nothing`) where the sizes of the equations and those of the variables lie within a factor of 8,000: there is little to gain, and the last digits of ordinary
models stay. Numbers below 2^-45 of the largest in both their row and their column do not count (rounding errors of a difference that is zero).
Against 200-bit arithmetic the error of the rules fell from 2e-7 to 1e-13 in `mixed_frequency_order2.mod`, from 1e-4 to 4e-8 (coefficients up to 760,000) in a model with 115
variables, and with units changed at random by up to 1e6 it stays at 1e-13, where the unscaled system fails or keeps two digits. Octave mode solves the system as it
stands, as Dynare.
"""
function _scale_system!(aa::Matrix{Float64}, sv::Vector{Int}, ov::Vector{Int}, jv::Vector{Int})
    n, nc = size(aa)
    nv = length(sv) + length(ov) + length(jv)
    var(j) = j <= length(sv) ? sv[j] : j <= length(sv) + n ? ov[j-length(sv)] : jv[j-length(sv)-n]
    # the non-zero entries: row, column's variable (n + 1: a shock, whose size does not matter), exponent
    rows, cols, e = Int[], Int[], Float64[]
    sizehint!(rows, 8n); sizehint!(cols, 8n); sizehint!(e, 8n)
    top = fill(-Inf, n)
    @inbounds for j in 1:nc, i in 1:n
        x = aa[i, j]
        x == 0 || (top[i] = max(top[i], Float64(exponent(x))))
    end
    # sizes of the equations and of the variables (in the three blocks together) within 2^13 of each other: left as they are
    widths = fill(-Inf, n)
    @inbounds for j in 1:nv, i in 1:n
        x = aa[i, j]
        x == 0 || (widths[var(j)] = max(widths[var(j)], Float64(exponent(x))))
    end
    spread(v) = (lo = Inf; hi = -Inf; for x in v; isfinite(x) && (lo = min(lo, x); hi = max(hi, x)); end; hi - lo)
    spread(top) <= 13 && spread(widths) <= 13 && return nothing
    @inbounds for j in 1:nc
        big = -Inf
        for i in 1:n; x = aa[i, j]; x == 0 || (big = max(big, Float64(exponent(x)))); end
        for i in 1:n
            x = aa[i, j]
            x == 0 && continue
            k = Float64(exponent(x))
            k < top[i] - 45 && k < big - 45 && continue
            push!(rows, i); push!(cols, j <= nv ? var(j) : n + 1); push!(e, k)
        end
    end
    r, c = zeros(n), zeros(n + 1)
    s, m = zeros(n + 1), zeros(Int, n + 1)
    @inbounds for _ in 1:6
        fill!(s, 0.0); fill!(m, 0)
        for q in eachindex(e); i = rows[q]; s[i] += e[q] + c[cols[q]]; m[i] += 1; end
        for i in 1:n; m[i] > 0 && (r[i] = -s[i] / m[i]); end
        fill!(s, 0.0); fill!(m, 0)
        for q in eachindex(e); v = cols[q]; s[v] += e[q] + r[rows[q]]; m[v] += 1; end
        for v in 1:n; m[v] > 0 && (c[v] = -s[v] / m[v]); end
    end
    r .= round.(r); c .= round.(c); c[n+1] = 0.0
    # the largest number of every row, then of every variable
    fill!(top, -Inf)
    @inbounds for q in eachindex(e); i = rows[q]; top[i] = max(top[i], e[q] + r[i] + c[cols[q]]); end
    @inbounds for i in 1:n; isfinite(top[i]) && (r[i] -= top[i]); end
    fill!(s, -Inf)
    @inbounds for q in eachindex(e); v = cols[q]; s[v] = max(s[v], e[q] + r[rows[q]] + c[v]); end
    @inbounds for v in 1:n; isfinite(s[v]) && (c[v] -= s[v]); end
    r .= exp2.(r); c .= exp2.(c)
    @inbounds for j in 1:nc
        f = j <= nv ? c[var(j)] : 1.0
        @simd for i in 1:n; aa[i, j] *= r[i] * f; end
    end
    resize!(c, n)
end

"""
    solve_linear_re(fm, f0, fp, fu; qz_criterium, lag, lead) -> (G, H, eigenvalues, extra)

Solve `fp E y(+1) + f0 y + fm y(-1) + fu u = 0` for `y = G y(-1) + H u` (Dynare's algorithm: static
variables removed by QR, ordered QZ on the dynamic block).
"""
function solve_linear_re(fm, f0, fp, fu; kw...)
    scaled = Ref(false)
    try
        return _solve_linear_re(fm, f0, fp, fu, scaled; kw...)
    catch e
        # no solution of the scaled system: the system as it stands decides, as in Dynare
        e isa BlanchardKahnError && scaled[] || rethrow()
    end
    _solve_linear_re(fm, f0, fp, fu, nothing; kw...)
end
function _solve_linear_re(fm, f0, fp, fu, scaled::Union{Nothing,Base.RefValue{Bool}}; qz_criterium=QZ_CRITERIUM, lag=nothing, lead=nothing,
                          qz_zero_threshold=QZ_ZERO_THRESHOLD)
    lag = lag === nothing ? vec(any(fm .!= 0; dims=1)) : lag
    lead = lead === nothing ? vec(any(fp .!= 0; dims=1)) : lead
    n = size(f0, 1)
    idx = collect(1:n)
    static, pred, both, fwrd = idx[.!lag .& .!lead], idx[lag .& .!lead], idx[lag .& lead], idx[.!lag .& lead]
    ov = vcat(static, pred, both, fwrd)
    ns, npred, nboth, nfwrd = length(static), length(pred), length(both), length(fwrd)
    nspred, nsfwrd = npred + nboth, nboth + nfwrd
    ndyn = n - ns
    nd = nspred + nsfwrd
    sv = ov[ns+1:ns+nspred]
    jv = ov[ns+npred+1:end]
    k = size(fu, 2)
    small = !octave_exact() && n <= _SMALL_ORDER && nd <= _SMALL_ORDER
    # [A | B | C | fu]: lagged states, all current variables, led jumpers, shocks (DR order)
    aa = hcat(fm[:, sv], f0[:, ov], fp[:, jv], fu)
    all(isfinite, aa) || throw(BlanchardKahnError("the Jacobian of the dynamic model contains NaN or Inf"))
    sc = scaled === nothing || octave_exact() ? nothing : _scale_system!(aa, sv, ov, jv)
    sc === nothing || (scaled[] = true)
    if ns > 0 && small
        aa = _eliminate_columns!(_padded(aa), n, nspred + 1, ns, size(aa, 2))[1:n, 1:size(aa, 2)]
    elseif ns > 0
        F = qr(aa[:, nspred+1:nspred+ns])
        lmul!(F.Q', aa)
    end
    A, B, C, FU = view(aa, :, 1:nspred), view(aa, :, nspred+1:nspred+n), view(aa, :, nspred+n+1:nspred+n+nsfwrd), view(aa, :, nspred+n+nsfwrd+1:size(aa, 2))
    local S, T, w, eig, sdim
    full_rank = true
    if nd > 0
        D = zeros(nd, nd); E = zeros(nd, nd)
        @views D[1:ndyn, 1:npred] .= B[ns+1:end, ns+1:ns+npred]
        @views D[1:ndyn, nspred+1:end] .= C[ns+1:end, :]
        @views E[1:ndyn, 1:nspred] .= .-A[ns+1:end, :]
        @views E[1:ndyn, nspred+1:end] .= .-B[ns+1:end, ns+npred+1:end]
        for r in 1:nboth
            D[ndyn+r, npred+r] = 1.0
            E[ndyn+r, nspred+r] = 1.0
        end
        S, T, w, alpha, beta, sdim = _ordered_qz(E, D, qz_criterium)
        if any((abs.(alpha) .<= qz_zero_threshold) .& (abs.(beta) .<= qz_zero_threshold))
            throw(BlanchardKahnError("one of the generalised eigenvalues is close to 0/0 (the model has a singularity: Dynare's error 7)"))
        end
        eig = ComplexF64[b == 0 && imag(a) == 0 ? complex(real(a) / b, 0.0) : a / b for (a, b) in zip(alpha, beta)]       # +-Inf, not Inf + NaN*im
    else
        S = T = w = zeros(0, 0)
        eig = ComplexF64[]
        sdim = 0
    end
    if sdim != nspred
        kind = sdim > nspred ? "indeterminacy" : "no stable solution"
        # Dynare's info(2): squared distance of the roots in the wrong group from the criterion
        nba = nd - sdim
        temp = sort(abs.(eig))
        temp = nba > nsfwrd ? temp[nd-nba+1:nd-nsfwrd] .- 1 .- qz_criterium : temp[nd-nsfwrd+1:nd-nba] .- 1 .- qz_criterium
        throw(BlanchardKahnError("Blanchard-Kahn conditions not satisfied ($kind): $(nd - sdim) unstable roots for $nsfwrd forward-looking variables", sum(abs2, temp), ComplexF64.(eig)))
    end
    w11, w12, w22 = view(w, 1:nspred, 1:nspred), view(w, 1:nspred, nspred+1:nd), view(w, nspred+1:nd, nspred+1:nd)
    if nsfwrd > 0
        w22t = permutedims(w22)
        size22 = opnorm(w22t, 1)
        Fw = lu!(w22t; check=false)
        rc = issuccess(Fw) ? LinearAlgebra.LAPACK.gecon!('1', Fw.factors, size22) : 0.0
        rc < 1e-9 && throw(BlanchardKahnError("rank condition not satisfied", -log(rc), ComplexF64.(eig)))
        full_rank = rc >= 1e-9
        gx = -(Fw \ permutedims(w12))                 # jumpers on states
    else
        gx = zeros(0, nspred)
    end
    hx = nspred > 0 && small ? _small_transition(w, S, T, nspred) : nothing
    if hx !== nothing
    elseif nspred > 0
        # hx = w11 T11^-1 S11 w11^-1: transition matrix of the states
        hx = (w11 / UpperTriangular(view(T, 1:nspred, 1:nspred))) * (view(S, 1:nspred, 1:nspred) / w11)
    else
        hx = zeros(0, 0)
    end
    ghx_ = zeros(n, nspred)
    ghx_[ns+1:ns+nspred, :] .= hx
    ghx_[ns+nspred+1:end, :] .= gx[nboth+1:end, :]
    Cgx = C * gx
    if ns > 0
        rhs = Matrix{Float64}(undef, ns, nspred)
        @views rhs .= .-A[1:ns, :]
        @views mul!(rhs, Cgx[1:ns, :], hx, -1.0, 1.0)
        @views mul!(rhs, B[1:ns, ns+1:end], ghx_[ns+1:end, :], -1.0, 1.0)
        @views ghx_[1:ns, :] .= ldiv!(UpperTriangular(B[1:ns, 1:ns]), rhs)
    end
    A_ = copy(B)
    A_[:, ns+1:ns+nspred] .+= Cgx
    G = zeros(n, n)
    H = zeros(n, k)
    G[ov, sv] .= ghx_
    if k > 0
        X = small ? _small_solution(A_, FU) : nothing
        H[ov, :] .= .-(X === nothing ? A_ \ FU : X)
    end
    if sc !== nothing                                        # y = sc .* (the scaled variables)
        G .= sc .* G ./ sc'
        H .= sc .* H
        gx = sc[jv] .* gx ./ sc[sv]'
        hx = sc[sv] .* hx ./ sc[sv]'
    end
    # Dynare's dr.gx, dr.Gy (= hx), dr.sdim and dr.edim; purely backward models (nsfwrd = 0, no leads) take the simplified branch of
    # stochastic_solvers.m: edim = number of eigenvalues above the criterion, sdim = nd - edim, full_rank = 1
    backward = !any(lead)
    edim = backward ? count(abs.(eig) .> qz_criterium) : length(eig) - sdim
    extra = (gx=Matrix{Float64}(gx), hx=Matrix{Float64}(hx), sdim=backward ? nd - edim : sdim, edim=edim, nd=nd,
             full_rank=full_rank, backward=backward)
    G, H, Vector{ComplexF64}(eig), extra
end

"""Variables Dynare takes logs of under `loglinear`: every endogenous variable except the auxiliary
variables for leads and lags of exogenous variables, which stay in levels."""
function log_mask(m::Model)
    mask = trues(m.n_endo)
    for a in get_or(m.raw, "aux_vars", [])
        get(a, "type", -1) in (2, 3) && (mask[Int(a["endo_index"])] = false)
    end
    mask
end

"Rules in log deviations for the variables in `mask` (as Dynare's stochastic_solvers.m)."
function loglinearize(ys, G, H, mask)
    if any(ys[mask] .<= 0) || !all(isfinite, ys[mask])
        bad = findall(mask .& .!(ys .> 0))
        throw(LoglinearError("The loglinearization of the model cannot be performed, because the steady state is not strictly positive (variables at positions $bad)"))
    end
    d = [mask[i] ? ys[i] : 1.0 for i in eachindex(ys)]
    log_ys = [mask[i] ? _mlog(ys[i]) : ys[i] for i in eachindex(ys)]          # dsge_likelihood.m: log(SteadyState(...)), glibc
    # stochastic_solvers.m: repmat(1./ys(k1),...) .* ghx .* repmat(ys(klag1)',...) and (1./ys) .* ghu, in this order
    invd = 1 ./ d
    log_ys, (invd .* G) .* d', invd .* H
end

"""
The rules of `discretionary_policy_1` as a `FirstOrderSolution` (declaration order: `y_t = G y_{t-1} + H u_t`, the columns of the
non-state variables of `G` zero), for the callers of `first_order` under `discretionary_policy` (estimation, posterior draws ...).
"""
function _first_order_discretion(m::Model, params, qz_criterium, store_hold::Bool=true)
    dp = try
        discretionary_policy(m; params=params === nothing ? copy(m.params) : Vector{Float64}(params), welfare=false, qz_criterium=qz_criterium, store_hold=store_hold)
    catch e
        e isa DiscretionaryPolicyError || rethrow()
        throw(BlanchardKahnError("discretionary_policy: " * e.msg))
    end
    n = m.n_endo
    nonstate = trues(n); nonstate[dp.dr["state_var"]] .= false
    G = copy(dp.H); G[:, nonstate] .= 0.0
    ys = Vector{Float64}(dp.dr["ys"])
    FirstOrderSolution(ys, G, copy(dp.G), Vector{Int}(dp.dr["order_var"]), Vector{Int}(dp.dr["state_var"]), ComplexF64[], zeros(0, 0),
                       Vector{Float64}(dp.dr["params"]), false, copy(ys))
end

"""
`ReductionSpec` for the statement that is running (`dr=cycle_reduction` / `dr=logarithmic_reduction` in its options_ table, set by
`_with_options`), or `nothing` for QZ. Same dispatch as dyn_first_order_solver.m and stochastic_solvers.m: cycle reduction wins if both flags
are set; the AIM solver comes first at order 1; k_order_solver and order 3 stop (k_order_pert.m). Order 2 is only ported for stoch_simul:
every other statement refuses rather than run QZ.
"""
function _ambient_reduction(m::Model)
    ov = _REDUCTION_OVERRIDE[]
    for kind in (ov === nothing ? ("stoch_simul", "estimation", "osr", "ramsey_policy", "calib_smoother") : ("override",))
        o = ov === nothing ? get(m.options, kind, nothing) : ov
        o isa AbstractDict || continue
        flag(k) = (v = get(o, k, false); v === true || (v isa Real && v != 0))
        cr, lr = flag("dr_cycle_reduction"), flag("dr_logarithmic_reduction")
        (cr || lr) || return nothing
        ordr = get(o, "order", 1); ordr isa Real || (ordr = 1)
        (ordr == 1 && flag("aim_solver")) && return nothing
        k = cr ? :cycle : :logarithmic
        if flag("k_order_solver") || ordr >= 3
            throw(ModelError("Option dr=$(k)_reduction is not compatible with k_order_solver"))
        end
        ordr >= 2 && throw(ModelError("dr=$(k)_reduction with order $(Int(ordr)) is only supported by stoch_simul in JDyn (it does not fall back to QZ)"))
        base = "dr_$(k)_reduction"
        num(key, d) = (v = get(o, key, d); v isa Real ? Float64(v) : d)
        return ReductionSpec(k, num(base * "_tol", k === :cycle ? 1e-7 : 1e-12), Int(num(base * "_maxiter", 100.0)),
                             k === :cycle && get(o, "replicate_dynare_bugs", false) == true, k === :cycle,
                             get(o, "replicate_dynare_bugs", false) == true || _model_replicate_bugs(m))
    end
    nothing
end

# The statements that solve at order 1 whatever options_.order says and are not run under `_with_options` (shock_decomposition, conditional_forecast,
# occbin_solver, ...): the reduction an earlier statement left in options_.
const _REDUCTION_OVERRIDE = Ref{Union{Nothing,Dict{String,Any}}}(nothing)
function with_reduction(f, options::Dict{String,Any})
    prev = _REDUCTION_OVERRIDE[]
    _REDUCTION_OVERRIDE[] = merge(options, Dict{String,Any}("order" => 1, "k_order_solver" => false))
    try
        return f()
    finally
        _REDUCTION_OVERRIDE[] = prev
    end
end

# identification (and any other statement that is not run under `_with_options`) reads the persisted options_.aim_solver through this
# override (set by the statement, `with_aim_solver`): Dynare's resol reads the global options_ whoever calls it.
const _AIM_OVERRIDE = Ref{Union{Nothing,Bool}}(nothing)
function with_aim_solver(f, on::Bool)
    prev = _AIM_OVERRIDE[]
    _AIM_OVERRIDE[] = on
    try
        return f()
    finally
        _AIM_OVERRIDE[] = prev
    end
end

"""
Whether the statement that is running solves with the AIM solver (options_.aim_solver, `dr=aim`; stochastic_solvers.m calls
AIM_first_order_solver.m in place of dyn_first_order_solver.m at order 1, except for `check`). Dynare's errors come with it: aim_solver at
order >= 2 (stochastic_solvers.m l.60; a linear model, whose Hessian is zero, is solved at order 1) and with k_order_solver (k_order_pert.m l.33).
"""
function _ambient_aim(m::Model)
    ov = _AIM_OVERRIDE[]
    ov === nothing || return ov
    for kind in ("stoch_simul", "estimation", "osr", "ramsey_policy", "calib_smoother")
        o = get(m.options, kind, nothing)
        o isa AbstractDict || continue
        flag(k) = (v = get(o, k, false); v === true || (v isa Real && v != 0))
        flag("aim_solver") || return false
        ordr = get(o, "order", 1); ordr isa Real || (ordr = 1)
        local_order = (ordr != 1 && _hessian_eq_zero_dynare(m)) ? 1 : ordr
        local_order > 1 && throw(ModelError("Option \"aim_solver\" is incompatible with order >= 2"))
        flag("k_order_solver") && throw(ModelError("Option aim_solver is not compatible with k_order_solver"))
        return true
    end
    false
end

"""
    first_order(m; ys=nothing, params=nothing, qz_criterium=nothing, loglinear=nothing) -> FirstOrderSolution

First-order solution at the steady state (computed unless `ys` is given). `qz_criterium` and
`loglinear` default to the values set in the .mod file (`stoch_simul`, `check`, `estimation`).
"""
first_order(m::Model; ys=nothing, params=nothing, qz_criterium=nothing, loglinear=nothing, store_hold::Bool=true, reduction=:ambient, aim=:auto) =
    _first_order(m, ys, params, qz_criterium, loglinear, store_hold, reduction, aim)::FirstOrderSolution
"Whether the run knows about partial information: the commands of dynare() do, and say themselves what they do with it."
_model_pinfo_known(m::Model) = m.session !== nothing || haskey(m.cache, :dynare_driver)
# one compiled body for every combination of keywords and types (a second of compilation each otherwise)
function _first_order(m::Model, @nospecialize(ys), @nospecialize(params), @nospecialize(qz_criterium), @nospecialize(loglinear), store_hold::Bool,
                      @nospecialize(reduction), @nospecialize(aim))
    # compute_decision_rules.m: options_.discretionary_policy replaces the solver by discretionary_policy_1 (which keeps the previous
    # solution as the starting point of the next one: no solve may be made that Dynare does not make)
    is_discretionary(m) && return _first_order_discretion(m, params, qz_criterium, store_hold)
    so = stoch_options(m)
    # dr=cycle_reduction / logarithmic_reduction: `reduction=:ambient` is what the running statement's options_ say (dyn_first_order_solver.m
    # reads options_ whoever calls resol); stoch_simul passes its own spec and check passes `nothing` (resol(1): task 1 keeps QZ)
    # aim_solver: `aim=:auto` follows the statement's options_ when the reduction does (`check` and the QZ-only callers pass reduction=nothing)
    aim === :auto && (aim = reduction === :ambient ? _ambient_aim(m) : false)
    reduction === :ambient && (reduction = _ambient_reduction(m))
    # stochastic_solvers.m: a model without leads of endogenous variables is solved directly, whatever the solver options
    any(>(0), m.lead_lag_incidence[:, 3]) || (aim = false; reduction = nothing)
    loglinear = loglinear === nothing ? get(so, "loglinear", false) == true : loglinear
    # solver choices: the preprocessor writes dr=cycle_reduction as dr_cycle_reduction=true, etc. (pydyn looked
    # for a "dr" key that the JSON never has, so it missed them). The solution is the same up to the
    # solver's tolerance, except for partial_information, which solves a different problem.
    # (dr=cycle_reduction / logarithmic_reduction are honoured by stoch_simul through `reduction=`; other callers solve with QZ)
    get(so, "partial_information", false) !== false && !_model_pinfo_known(m) &&
        warn_once(m, "the .mod file sets partial_information: this function solves the model under full information; stoch_simul of dynare() gives the solution under partial information")
    for key in ("dr", "sylvester", "sylvester_fixed_point_tol")
        (haskey(so, key) && so[key] !== false) && warn_once(m, "the .mod file sets $key: JDyn always uses its QZ-based solver")
    end
    if ys === nothing
        ys, params = steady_state(m; params=params)
    end
    params = params === nothing ? copy(m.params) : Vector{Float64}(params)
    ys = Vector{Float64}(ys)
    if loglinear
        mask = log_mask(m)
        # resol.m: threshold 1e-16 on every variable but the lagged/leaded exogenous auxiliaries; info(1) = 26 with
        # info(2) = sum(ys(ys < threshold).^2) over all variables (the estimation's penalty)
        if any(.!(ys[mask] .>= 1e-16))
            bad = [m.endo_names[i] for i in findall(mask .& .!(ys .>= 1e-16))]
            pen = 0.0
            for v in ys
                v < 1e-16 && (pen += v * v)
            end
            throw(LoglinearError("The loglinearization of the model cannot be performed, because the steady state is not strictly positive: $(join(bad, ", "))", pen))
        end
    end
    n = m.n_endo
    J = dynamic_jac(m, vcat(ys, ys, ys), exo_steady(m), params, ys)
    # stochastic_solvers.m's checks of g1 (Inf: info 10, complex: 6, NaN: 8), with Octave's complex values where the real Jacobian is not finite
    all(isfinite, J) || (J = _dynare_jacobian_check(m, ys, params, J))
    fm, f0, fp, fu = J[:, 1:n], J[:, n+1:2n], J[:, 2n+1:3n], J[:, 3n+1:end]
    lli = m.lead_lag_incidence
    dflt() = solve_linear_re(fm, f0, fp, fu; qz_criterium=JDynCore.qz_criterium(m, qz_criterium),
                             qz_zero_threshold=JDynCore.qz_zero_threshold(m), lag=lli[:, 1] .> 0, lead=lli[:, 3] .> 0)
    G, H, eig, extra = if aim === true
        # AIM_first_order_solver.m (src/aim.jl); the preprocessor's aim_solver is always at order 1 here (errors above)
        n_exo_det(m) > 0 && throw(ModelError("aim_solver with varexo_det: stochastic_solvers.m reads dr.gx, which the AIM solver does not set (invalid use of undefined value)"))
        aim_first_order(fm, f0, fp, fu, lli, JDynCore.qz_criterium(m, qz_criterium); replicate=any(k -> (o = get(m.options, k, nothing); o isa AbstractDict && get(o, "replicate_dynare_bugs", false) == true), ("stoch_simul", "estimation", "osr", "ramsey_policy", "calib_smoother", "options_")))
    elseif reduction !== nothing
        # dr=cycle_reduction / logarithmic_reduction (src/reduction.jl): no QZ, no eigenvalues
        try
            solve_linear_re_reduction(fm, f0, fp, fu, lli, reduction)
        catch e
            if e isa ReductionError
                # info(1) = 0: the error() of dyn_first_order_solver.m (current-variable matrix not invertible), not a return code
                e.info[1] == 0 && throw(ModelError(e.msg))
                throw(BlanchardKahnError(e.msg, e.info[2], ComplexF64[], e.info[1]))      # info(2) is the estimation's penalty
            elseif e isa LinearAlgebra.SingularException
                # Octave warns about the singular matrix and iterates on with a least-squares solution: the rules can then be anything
                throw(ModelError("dr=$(reduction.kind)_reduction: the iteration meets a singular matrix (the model has no solution this algorithm finds); use the default solver"))
            end
            rethrow()
        end
    elseif octave_exact()
        try
            solve_linear_re_octave(fm, f0, fp, fu, lli; qz_criterium=JDynCore.qz_criterium(m, qz_criterium), qz_zero_threshold=JDynCore.qz_zero_threshold(m))
        catch e
            # reference dgges's reordering failed (info n+1..n+3: rounding made the ordering ambiguous) on a Jacobian that is not
            # Octave's to the last bit (e.g. a numerically solved steady state that differs within the solver's tolerance):
            # Dynare on its own inputs did not fail, so the default solver (which falls back to schur + ordschur) is used
            (e isa BlanchardKahnError && (mt = match(r"dgges info=(\d+), n=(\d+)", e.msg); mt !== nothing && parse(Int, mt.captures[1]) > parse(Int, mt.captures[2]))) || rethrow()
            warn_once(m, "Octave mode: the reference LAPACK's dgges could not reorder the generalised Schur form ($(e.msg)); JDyn's default first-order solver is used")
            dflt()
        end
    else
        dflt()
    end
    order_var, state_var, _ = dr_ordering(lli)
    nonstate = trues(n); nonstate[state_var] .= false
    G[:, nonstate] .= 0.0                              # clean numerical noise in columns of non-states
    levels = copy(ys)
    if loglinear
        ys, G, H = loglinearize(levels, G, H, log_mask(m))
    end
    FirstOrderSolution(ys, G, H, order_var, state_var, eig, J, params, loglinear, levels, extra)
end
