# This file is part of JDyn.
#
# It is a Julia port of matlab/+identification/get_perturbation_params_derivs.m (analytic_derivation_mode 0, orders of the
# solution 1, with the second derivatives of d2flag), matlab/matrix_solver/{sylvester3, sylvester3a}.m, the analytic_derivation
# part of matlab/estimation/dsge_likelihood.m (compute_analytic_derivation_info), matlab/kalman/likelihood/{kalman_filter,
# kalman_filter_ss, computeDLIK, univariate_kalman_filter, univariate_kalman_filter_ss, univariate_computeDLIK,
# univariate_computeDstate}.m, matlab/estimation/{priordens, lpdfgbeta, lpdfgam, lpdfnorm, lpdfig1, lpdfig2}.m and
# matlab/distributions/lpdfgweibull.m of Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org), modified in
# 2026. It follows pydyn's analytic_derivation_octave.py (GPL-3.0-or-later), which established the Octave operations.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as
# published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

# Analytic derivatives of the likelihood (estimation's `analytic_derivation`, `analytic_Hessian`; osr's `analytic_derivation`).
#
# Everything follows Dynare 7.2 statement for statement. In Octave mode (`octave_exact()`) every operation is Octave's: products
# of the reference BLAS (each element a sequential sum over the inner index from zero, no fused multiply-add: `_sq` below, checked
# against `omtimes`), `\` and `inv` as Octave's dense and sparse solvers, `qz` as Octave 8's (dggbal 'P', qr of B, dgghrd, dhgeqz,
# dggbak), `schur` as dgeesx. Outside Octave mode the same recursions run with Julia's solvers (the same derivatives up to rounding).
#
# The parameter derivatives of the model come from the preprocessor's own expressions: the Julia output StaticParamsDerivs.jl and
# DynamicParamsDerivs.jl (the same temporary terms and expressions as the MATLAB output static_params_derivs.m /
# dynamic_params_derivs.m that Octave evaluates; the generated Julia does not allocate its temporary vector `T`, and its `rp` is a
# `sparse` call: the files are split into sections here and compiled into the model's module, whose `^`, `exp` and `log` are
# Octave's).

struct AnalyticDerivationError <: Exception
    msg::String
end
Base.showerror(io::IO, e::AnalyticDerivationError) =
    print(io, occursin("not supported", e.msg) ? "analytic_derivation: " : "analytic_derivation is not supported here: ", e.msg)

# ------------------------------------------------------------------------------------------ sequential products
# The reference BLAS's dgemm/dgemv/ddot/dsyrk accumulate every element of a product sequentially over the inner index, from zero,
# with one rounding per product and per sum (no FMA): `_sq` reproduces that; outside Octave mode it is also what is used (exact
# operation order, accurate; the matrices here are small).
function _sq(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    m, K = size(A)
    K2, n = size(B)
    K == K2 || throw(DimensionMismatch("_sq: $(size(A)) * $(size(B))"))
    C = zeros(m, n)
    @inbounds for j in 1:n, l in 1:K
        b = B[l, j]
        for i in 1:m
            C[i, j] = C[i, j] + A[i, l] * b
        end
    end
    C
end
function _sq(A::AbstractMatrix{Float64}, x::AbstractVector{Float64})
    m, K = size(A)
    K == length(x) || throw(DimensionMismatch("_sq: $(size(A)) * $(length(x))"))
    y = zeros(m)
    @inbounds for l in 1:K
        b = x[l]
        for i in 1:m
            y[i] = y[i] + A[i, l] * b
        end
    end
    y
end
"`x' * y` (ddot)."
function _sqdot(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    s = 0.0
    @inbounds for i in eachindex(x)
        s = s + x[i] * y[i]
    end
    s
end
"`x' * A` as a vector (dgemv 'T')."
function _sqvt(x::AbstractVector{Float64}, A::AbstractMatrix{Float64})
    m, n = size(A)
    y = zeros(n)
    @inbounds for j in 1:n
        s = 0.0
        for i in 1:m
            s = s + x[i] * A[i, j]
        end
        y[j] = s
    end
    y
end
"`trace (M)`: sum (diag (M)), sequentially."
function _sqtrace(M::AbstractMatrix{Float64})
    s = 0.0
    for i in 1:min(size(M)...)
        s = s + M[i, i]
    end
    s
end
_sqT(A, B) = _sq(A, Matrix(transpose(B)))          # A * B'
_sqTN(A, B) = _sq(Matrix(transpose(A)), B)         # A' * B

# ------------------------------------------------------------------------------------------ the preprocessor's parameter derivatives
"""
The sections of a generated params-derivs file: the temporary-term lines and, per output (`rp`, `g1p`, `rpp`, `g1pp`, `g2p`,
`g3p`), its allocation and assignment lines.
"""
function _ad_split_generated(path::AbstractString)
    lines = endswith(path, ".m") ? _ad_matlab_lines(path) : readlines(path)
    temps = String[]
    secs = Dict{String,Vector{String}}()
    alloc = Dict{String,String}()
    cur = nothing
    for raw in lines
        l = strip(raw)
        (isempty(l) || startswith(l, "#") || startswith(l, "function ") || l == "@inbounds begin" || l == "end" || startswith(l, "return ")) && continue
        l = rstrip(l, ';')
        if (mt = match(r"^rp_i = fill\(NaN, (\d+)\)$", l)) !== nothing
            cur = "rp"; secs[cur] = String[]; alloc[cur] = "rp_i = fill(NaN, $(mt[1])); rp_j = fill(NaN, $(mt[1])); rp_v = fill(NaN, $(mt[1]))"
            continue
        elseif match(r"^rp_[jv] = fill\(NaN, \d+\)$", l) !== nothing
            continue
        elseif (mt = match(r"^rp = sparse\(rp_i, rp_j, rp_v, (\d+), (\d+)\)$", l)) !== nothing
            alloc["rp_dims"] = "$(mt[1]),$(mt[2])"
            continue
        elseif (mt = match(r"^(g1p|rpp|g1pp|g2p|g3p) = fill\(NaN, (\d+), ?(\d+)\)$", l)) !== nothing
            cur = mt[1]; secs[cur] = String[]; alloc[cur] = "$(mt[1]) = fill(NaN, $(mt[2]), $(mt[3]))"
            continue
        end
        if cur === nothing
            occursin(r"^T\[\d+\] = ", l) || throw(AnalyticDerivationError("unexpected line in $(basename(path)): $l"))
            push!(temps, l)
        else
            push!(secs[cur], l)
        end
    end
    temps, secs, alloc
end

"""
The lines of the MATLAB output `static_params_derivs.m` / `dynamic_params_derivs.m` as the Julia output would have them. It is what Octave
evaluates (its temporary terms are not quite those of the Julia output), and the preprocessor writes it for models with STEADY_STATE() too, for which the Julia
output does not exist: `ss_param_deriv(i, j)` is the derivative of a steady-state value.
"""
function _ad_matlab_lines(path::AbstractString)
    out = String[]
    for line in eachline(path)
        l = strip(line)
        (isempty(l) || startswith(l, "%") || startswith(l, "function ") || startswith(l, "if ") || l == "end" || occursin(r"^T\s*=\s*NaN", l)) && continue
        if (mt = match(r"^(rp_[ijv]) = NaN\((\d+), ?1\);$", l)) !== nothing
            push!(out, "$(mt[1]) = fill(NaN, $(mt[2]))"); continue
        elseif (mt = match(r"^(\w+) = NaN\((\d+), ?(\d+)\);$", l)) !== nothing
            push!(out, "$(mt[1]) = fill(NaN, $(mt[2]), $(mt[3]))"); continue
        elseif (mt = match(r"^rp = sparse\((.*)\);$", l)) !== nothing
            push!(out, "rp = sparse($(join(strip.(split(mt[1], ",")), ", ")))"); continue
        end
        mt = match(r"^(T|rp_[ijv]|g1p|rpp|g1pp|g2p|g3p)\((\d+)(?:, ?(\d+))?\) ?= ?(.*);$", l)
        mt === nothing && throw(AnalyticDerivationError("unexpected line in $(basename(path)): $l"))
        rhs = replace(mt[4], r"\b(y|x|params|T|steady_state)\((\d+)\)" => s"\1[\2]", r"\bss_param_deriv\((\d+), ?(\d+)\)" => s"ss_param_deriv[\1, \2]",
                      r"\bss_param_2nd_deriv\([^()]*\)" => "NaN", r"\bgetPowerDeriv\(" => "get_power_deriv(", "~=" => "!=")
        for f in eachmatch(r"\b([A-Za-z_]\w*)\s*\(", rhs)
            f.captures[1] in _OCTM_ALLOWED || throw(AnalyticDerivationError("$(basename(path)) calls $(f.captures[1])"))
        end
        push!(out, "$(mt[1])[$(mt[2])$(mt[3] === nothing ? "" : ", " * mt[3])] = $rhs")
    end
    out
end
"The generated file to use: the MATLAB output in Octave mode and where the model has STEADY_STATE(), the Julia output otherwise."
function _ad_generated_file(m::Model, kind::Symbol)
    name = kind === :static ? "static_params_derivs" : "dynamic_params_derivs"
    mfile = joinpath(dirname(m.json_dir), "octave_m", name * ".m")
    octave_exact() && isfile(mfile) && return mfile
    file = joinpath(dirname(m.json_dir), "julia", kind === :static ? "StaticParamsDerivs.jl" : "DynamicParamsDerivs.jl")
    isfile(file) && !occursin("ss_param_deriv", read(file, String)) && return file
    _ensure_octave_m(m)
    isfile(mfile) && return mfile
    throw(AnalyticDerivationError("the preprocessor wrote no parameter derivatives ($(basename(file)) is missing); Dynare needs static_params_derivs.m and dynamic_params_derivs.m (identification or analytic_derivation in the .mod file)"))
end

"""
A module next to the model's own whose code Julia interprets instead of compiling: the larger sections of the parameter derivatives (thousands of
scalar statements) are evaluated a few times per run in under a millisecond, but take seconds to compile. It sees every name of the model's module.
"""
function _ad_plain_module(mod::Module)
    nm = :__ad_plain
    Base.invokelatest(isdefined, mod, nm) && return Base.invokelatest(getfield, mod, nm)::Module
    p = Core.eval(mod, Expr(:module, true, nm, Expr(:block)))
    Core.eval(p, :(Base.Experimental.@compiler_options compile = min optimize = 0 infer = false))
    for n in names(mod; all=true, imported=true)
        (n in (nameof(mod), nm, :eval, :include) || startswith(String(n), "#") || !Base.invokelatest(isdefined, mod, n)) && continue
        Core.eval(p, Expr(:const, Expr(:(=), n, QuoteNode(Base.invokelatest(getfield, mod, n)))))
    end
    p
end
"""
Compile (once per model) the parts of the preprocessor's parameter derivatives that `which` names into the model's module:
functions `T = __ad_<kind>_T(y, x, params[, steady_state[, ss_param_deriv]])` and `__ad_<kind>_<sec>(T, y, x, params[, steady_state[, ss_param_deriv]])`
(the last argument with the MATLAB output). Returns them with the size of `rp` and whether they take `ss_param_deriv`.
"""
function _ad_param_fns(m::Model, kind::Symbol, sec::String)
    cache = get!(() -> Dict{Tuple{Symbol,String,Bool},Any}(), m.cache, :ad_param_fns)::Dict{Tuple{Symbol,String,Bool},Any}
    key = (kind, sec, octave_exact())
    haskey(cache, key) && (v = cache[key]; v isa Exception && throw(v); return v)
    try
        file = _ad_generated_file(m, kind)
        parsed = get!(() -> Dict{String,Any}(), m.cache, :ad_param_parsed)::Dict{String,Any}
        temps, secs, alloc = get!(() -> _ad_split_generated(file), parsed, file)
        fromm = endswith(file, ".m")
        fromm && sec in ("rpp", "g1pp") && occursin("ss_param_2nd_deriv(", replace(read(file, String), r"^(function|%).*$"m => "")) &&
            throw(AnalyticDerivationError("the model uses STEADY_STATE(): its second derivatives with respect to the parameters are not supported"))
        ssp = fromm && kind === :dynamic
        args = kind === :static ? "y, x, params" : ssp ? "y, x, params, steady_state, ss_param_deriv" : "y, x, params, steady_state"
        nT = isempty(temps) ? 0 : maximum(parse(Int, match(r"^T\[(\d+)\]", l)[1]) for l in temps)
        tname = Symbol(fromm ? "__adm_$(kind)_T" : "__ad_$(kind)_T")
        mod = m.fns.mod
        if !Base.invokelatest(isdefined, mod, tname)
            src = "function $tname($args)\nT = fill(NaN, $(max(nT, 1)))\n@inbounds begin\n" * join(temps, "\n") * "\nend\nreturn T\nend\n"
            Base.include_string(_matlab_comparisons, mod, src, "params_derivs_$(kind)_T.jl")
        end
        haskey(secs, sec) || throw(AnalyticDerivationError("the preprocessor's $(kind) parameter derivatives have no $sec"))
        fname = Symbol(fromm ? "__adm_$(kind)_$sec" : "__ad_$(kind)_$sec")
        outs = sec == "rp" ? "(rp_i, rp_j, rp_v)" : sec
        smod = sec in ("rp", "g1p") ? mod : _ad_plain_module(mod)            # rp and g1p are evaluated at every score of the optimiser
        if !Base.invokelatest(isdefined, smod, fname)                         # a later run of the same model finds them
            src = "function $fname(T, $args)\n" * alloc[sec] * "\n@inbounds begin\n" * join(secs[sec], "\n") * "\nend\nreturn $outs\nend\n"
            Base.include_string(_matlab_comparisons, smod, src, "params_derivs_$(kind)_$(sec).jl")
        end
        fT = Base.invokelatest(getfield, mod, tname)
        fS = Base.invokelatest(getfield, smod, fname)
        dims = sec == "rp" ? Tuple(parse.(Int, split(alloc["rp_dims"], ","))) : nothing
        cache[key] = (fT, fS, dims, ssp)
    catch e
        e isa AnalyticDerivationError || (e = AnalyticDerivationError("the preprocessor's parameter derivatives could not be compiled: " * sprint(showerror, e)))
        cache[key] = e
        throw(e)
    end
    cache[key]
end

"""
Evaluate one section of the generated parameter derivatives (Octave's scalar operations; a domain error gives NaN, as in MATLAB). `dys`: the derivative of the steady
state with respect to all parameters, for the values STEADY_STATE() brings in.
"""
function _ad_param_eval(m::Model, kind::Symbol, sec::String, args...; dys=zeros(0, 0))
    fT, fS, dims, ssp = _ad_param_fns(m, kind, sec)
    ssp && (args = (args..., dys))
    T = try
        Base.invokelatest(fT, args...)
    catch e
        e isa DomainError || rethrow()
        throw(AnalyticDerivationError("a parameter derivative of the model is complex at the steady state"))
    end
    out = Base.invokelatest(fS, T, args...)
    sec == "rp" ? (out..., dims) : out
end

"`rp` of the static or dynamic params-derivs file as a dense [eq x param] matrix (`sparse(rp_i, rp_j, rp_v)`: duplicates summed in order)."
function _ad_rp_dense(m::Model, kind::Symbol, args...)
    ri, rj, rv, dims = _ad_param_eval(m, kind, "rp", args...)
    R = zeros(dims...)
    for k in eachindex(ri)
        R[Int(ri[k]), Int(rj[k])] += rv[k]
    end
    R
end

# ------------------------------------------------------------------------------------------ Octave 8's qz, sylvester3
"`[Q, R] = qr (A)` of a square matrix (dgeqrf + dorgqr with Octave's workspace queries)."
function _ad_oqr(A::AbstractMatrix{Float64})
    n = size(A, 1)
    af = Matrix{Float64}(A)
    tau = zeros(max(1, n)); info = Ref{Int32}(0); wq = zeros(1)
    ccall(_rsym(:dgeqrf_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), n, n, af, max(1, n), tau, wq, -1, info)
    lw = max(1, Int(wq[1]))
    ccall(_rsym(:dgeqrf_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), n, n, af, max(1, n), tau, zeros(lw), lw, info)
    R = Matrix(UpperTriangular(af))
    q = copy(af)
    ccall(_rsym(:dorgqr_), Cvoid, (_BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), n, n, n, q, max(1, n), tau, wq, -1, info)
    lw = max(1, Int(wq[1]))
    ccall(_rsym(:dorgqr_), Cvoid, (_BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), n, n, n, q, max(1, n), tau, zeros(lw), lw, info)
    q, R
end

"""
    qz_octave8(A, B) -> (AA, BB, Q, Z)

`[AA, BB, Q, Z] = qz (A, B)` of Octave 8 (real QZ, no 'real' option): dggbal with job 'P', `[q, r] = qr (B)`, `A = q'*A`,
dgghrd and dhgeqz ('S', Q and Z accumulated from q and the identity), dggbak on Q and Z; Q is returned transposed
(`Q*A*Z = AA`).
"""
function qz_octave8(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    n = size(A, 1)
    aa = Matrix{Float64}(A); bb = Matrix{Float64}(B)
    ilo = Ref{Int32}(0); ihi = Ref{Int32}(0); info = Ref{Int32}(0)
    lscale = zeros(n); rscale = zeros(n)
    ccall(_rsym(:dggbal_), Cvoid, (Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Int32}, Csize_t),
          UInt8('P'), n, aa, n, bb, n, ilo, ihi, lscale, rscale, zeros(max(1, 6n)), info, 1)
    q, r = _ad_oqr(bb)
    aa = omtimes(q, aa; ta=true)
    bb = r
    QQ = copy(q); ZZ = Matrix{Float64}(I, n, n)
    ccall(_rsym(:dgghrd_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
          UInt8('V'), UInt8('V'), n, ilo, ihi, aa, n, bb, n, QQ, n, ZZ, n, info, 1, 1)
    ar = zeros(n); ai = zeros(n); be = zeros(n)
    ccall(_rsym(:dhgeqz_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, Ptr{Float64},
                                   Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t, Csize_t),
          UInt8('S'), UInt8('V'), UInt8('V'), n, ilo, ihi, aa, n, bb, n, ar, ai, be, QQ, n, ZZ, n, zeros(max(1, n)), max(1, n), info, 1, 1, 1)
    info[] == 0 || throw(AnalyticDerivationError("qz: dhgeqz failed (info $(info[]))"))
    for (side, M) in (('L', QQ), ('R', ZZ))
        ccall(_rsym(:dggbak_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
              UInt8('P'), UInt8(side), n, ilo, ihi, lscale, rscale, n, M, n, info, 1, 1)
    end
    aa, bb, Matrix(transpose(QQ)), ZZ
end

"The operations of the derivatives: Octave's in Octave mode, Julia's otherwise."
struct _ADOps
    oct::Bool
end
_ad_ops() = _ADOps(octave_exact())
_mul(o::_ADOps, A, B) = o.oct ? _sq(A, B) : A * B
_mulT(o::_ADOps, A, B) = o.oct ? _sqT(A, B) : A * B'          # A * B'
_ldiv(o::_ADOps, A, B) = o.oct ? omldivide(Matrix{Float64}(A), B) : Matrix{Float64}(A) \ B
_inv(o::_ADOps, A) = o.oct ? oinv(Matrix{Float64}(A)) : inv(Matrix{Float64}(A))
function _schur(o::_ADOps, A)
    o.oct && return oschur(Matrix{Float64}(A))
    F = schur(Matrix{Float64}(A))
    F.Z, F.T
end
function _qz(o::_ADOps, A, B)
    o.oct && return qz_octave8(Matrix{Float64}(A), Matrix{Float64}(B))
    F = schur(Matrix{Float64}(A), Matrix{Float64}(B))         # A = Q S Z', B = Q T Z'
    F.S, F.T, Matrix(F.Q'), F.Z
end
# max(max(abs(X))) of Octave (NaN ignored; NaN when all are NaN)
function _omaxabs(X)
    e = NaN
    for v in X
        a = abs(v)
        isnan(a) && continue
        (isnan(e) || a > e) && (e = a)
    end
    isempty(X) ? NaN : e
end

"""
    sylvester3(o, a, b, c, d) -> x

`sylvester3.m`: `a*x + b*x*c = d` for each page of `d` (n x m x p), Octave < 9 branch (`qz` without 'real').
"""
function _ad_sylvester3(o::_ADOps, a, b, c, d::Array{Float64,3})
    n, m, p = size(a, 1), size(c, 1), size(d, 3)
    x = zeros(n, m, p)
    if n == 1
        for j in 1:p
            den = a[1] .* ones(1, m) .+ _mul(o, b, c)
            x[:, :, j] = d[:, :, j] ./ den
        end
        return x
    end
    if m == 1
        for j in 1:p
            x[:, :, j] = _ldiv(o, a + c[1] .* b, d[:, :, j])
        end
        return x
    end
    u, t = _schur(o, c)
    aa, bb, qq, zz = _qz(o, a, b)
    d = copy(d)
    for j in 1:p
        d[:, :, j] = _mul(o, _mul(o, qq, d[:, :, j]), u)
    end
    i = 1
    cc = zeros(n, 1, p)
    c1 = zeros(n, 1, p)
    sq(X) = reshape(X, size(X, 1), size(X, 3))                  # squeeze of an n x 1 x p array
    while i < m
        if t[i+1, i] == 0
            if i == 1
                cc = zeros(n, 1, p)
            else
                for j in 1:p
                    cc[:, :, j] = _mul(o, bb, _mul(o, x[:, 1:i-1, j], t[1:i-1, i:i]))
                end
            end
            x[:, i, :] = _ldiv(o, aa + bb .* t[i, i], sq(d[:, i:i, :] - cc))
            i += 1
        else
            if i == n
                cc = zeros(n, 1, p); c1 = zeros(n, 1, p)
            else
                for j in 1:p
                    cc[:, :, j] = _mul(o, bb, _mul(o, x[:, 1:i-1, j], t[1:i-1, i:i]))
                    c1[:, :, j] = _mul(o, bb, _mul(o, x[:, 1:i-1, j], t[1:i-1, i+1:i+1]))
                end
            end
            bigmat = [aa+bb.*t[i, i] bb.*t[i+1, i]; bb.*t[i, i+1] aa+bb.*t[i+1, i+1]]
            z = _ldiv(o, bigmat, sq(cat(d[:, i:i, :] - cc, d[:, i+1:i+1, :] - c1; dims=1)))
            x[:, i, :] = z[1:n, :]
            x[:, i+1, :] = z[n+1:end, :]
            i += 2
        end
    end
    if i == m
        for j in 1:p
            cc[:, :, j] = _mul(o, bb, _mul(o, x[:, 1:m-1, j], t[1:m-1, m:m]))
        end
        x[:, m, :] = _ldiv(o, aa + bb .* t[m, m], sq(d[:, m:m, :] - cc))
    end
    for j in 1:p
        x[:, :, j] = _mulT(o, _mul(o, zz, x[:, :, j]), u)
    end
    x
end

"`sylvester3a.m`: fixed-point refinement of `sylvester3`'s solution. Returns `(x0, flag)`."
function _ad_sylvester3a(o::_ADOps, x0::Array{Float64,3}, a, b, c, dd::Array{Float64,3})
    a_1 = _inv(o, a)
    b = _mul(o, a_1, b)
    flag = 0
    x0 = copy(x0)
    for j in 1:size(dd, 3)
        d = _mul(o, a_1, dd[:, :, j])
        e = 1.0
        it = 1
        while e > 1e-8 && it < 500                 # all(e > 1e-8): false for NaN
            x = d - _mul(o, _mul(o, b, x0[:, :, j]), c)
            e = _omaxabs(x - x0[:, :, j])
            x0[:, :, j] = x
            it += 1
        end
        it == 500 && (flag = 1)
    end
    x0, flag
end

# ------------------------------------------------------------------------------------------ get_perturbation_params_derivs (order 1)
"Legacy (lead_lag_incidence order, then exogenous) column of each column of the new layout [y(-1); y; y(+1); x] (0 when absent)."
function _ad_legacy_cols(m::Model)
    lli = m.lead_lag_incidence
    n = m.n_endo
    yy0 = count(!=(0), lli)
    leg = zeros(Int, 3n + m.n_exo)
    for c in 1:3, v in 1:n
        lli[v, c] != 0 && (leg[(c-1)*n+v] = lli[v, c])
    end
    for e in 1:m.n_exo
        leg[3n+e] = yy0 + e
    end
    leg
end

"""
    _ad_perturbation_params_derivs(m, ys, params, ghx, ghu, Sigma_e, Corr, indpmodel, indpstderr, indpcorr; d2flag=false)

`get_perturbation_params_derivs.m` at order 1 with `analytic_derivation_mode = 0` (1-based indices; `indpcorr` pairs). `ghx`,
`ghu`: Dynare's `dr.ghx`, `dr.ghu` (decision-rule order). `fd = (dys, dg1)`: mode -2, the derivatives of the steady state [endo x all parameters] and
of g1 [endo x legacy columns x modparam] by finite differences (`_ad_finite_differences`). Returns a NamedTuple with Octave's layouts: `dYss` [endo x modparam]
(DR order), `dghx` [endo x nspred x totparam], `dghu`, `dOm` [endo x endo x totparam], `dSigma_e`, and the intermediates.
"""
function _ad_perturbation_params_derivs(m::Model, ys::AbstractVector, params::AbstractVector, ghx::AbstractMatrix, ghu::AbstractMatrix,
                                       Sigma_e::AbstractMatrix, Corr::AbstractMatrix, indpmodel::Vector{Int}, indpstderr::Vector{Int},
                                       indpcorr::Vector{Tuple{Int,Int}}; o::_ADOps=_ad_ops(), fixed_cov=Tuple{Int,Int}[], fd=nothing)
    n_exo_det(m) > 0 && throw(AnalyticDerivationError("get_perturbation_params_derivs: not compatible with deterministic exogenous variables, please declare as endogenous."))
    lli = m.lead_lag_incidence
    n, nexo = m.n_endo, m.n_exo
    ys = Vector{Float64}(ys); params = Vector{Float64}(params)
    ghx = Matrix{Float64}(ghx); ghu = Matrix{Float64}(ghu); Sigma_e = Matrix{Float64}(Sigma_e)
    order_var, _, cnt = dr_ordering(lli)
    nstatic, npred, nboth, nfwrd = cnt.nstatic, cnt.npred, cnt.nboth, cnt.nfwrd
    nspred = npred + nboth
    nsfwrd = nboth + nfwrd
    param_nbr = length(params)
    modparam_nbr, stderrparam_nbr, corrparam_nbr = length(indpmodel), length(indpstderr), length(indpcorr)
    totparam_nbr = modparam_nbr + stderrparam_nbr + corrparam_nbr
    idx_states = nstatic .+ (1:nspred)
    yy0_nbr = nspred + n + nsfwrd
    yy0ex0_nbr = yy0_nbr + nexo
    # kyy0 = nonzeros(lead_lag_incidence(:,order_var)'): Dynare's lli is 3 x n, its transpose (JDyn's n x 3 layout) is walked column
    # by column (all lags in DR order, then all currents, then all leads)
    kyy0 = Int[v for v in vec(lli[order_var, :]) if v != 0]
    klag, kcurr, klead = lli[order_var, 1], lli[order_var, 2], lli[order_var, 3]
    leg = _ad_legacy_cols(m)
    x = Vector{Float64}(exo_steady(m))
    # static model: dys = -g1_static \ rp_static (implicit function theorem)
    g1_static = static_jac(m, ys, x, params)
    rp_static = fd === nothing ? _ad_rp_dense(m, :static, ys, x, params) : zeros(n, param_nbr)
    size(rp_static, 1) == n || throw(AnalyticDerivationError("static parameter derivatives: $(size(rp_static, 1)) equations for $n variables"))
    dys = if fd !== nothing                       # analytic_derivation_mode = -2: finite differences of the steady state and of g1
        fd.dys
    elseif o.oct
        r = osparse_mldivide(sparse(-g1_static), rp_static)
        r isa AbstractVector ? reshape(r, :, 1) : Matrix{Float64}(r)
    else
        (-g1_static) \ rp_static
    end
    any(isnan, dys) && throw(AnalyticDerivationError("the derivative of the steady state is NaN (non-stationary variables: get_perturbation_params_derivs's Schur branch is not supported)"))
    # dynamic model at the steady state: g1 (legacy layout), g2 (legacy, both triangles), g1p (legacy)
    y3n = repeat(ys, 3)
    J = dynamic_jac(m, y3n, x, params, ys)
    newcols = [findfirst(==(l), leg) for l in 1:yy0ex0_nbr]
    g1 = J[:, newcols]
    rows2, cols2, vals2 = dynamic_sparse_derivs(m, 2, y3n, x, params, ys)
    g1p_t = fd === nothing ? _ad_param_eval(m, :dynamic, "g1p", y3n, x, params, ys; dys=dys) : zeros(0, 4)
    g1p = zeros(n, yy0ex0_nbr, param_nbr)
    for r in axes(g1p_t, 1)
        g1p[Int(g1p_t[r, 1]), leg[Int(g1p_t[r, 2])], Int(g1p_t[r, 3])] = g1p_t[r, 4]
    end
    # dyy0 = dys(I,:), [I,~] = find(lead_lag_incidence'): the variables of the lli numbers 1, 2, ... in order
    Ivar = zeros(Int, yy0_nbr)
    for c in 1:3, v in 1:n
        lli[v, c] != 0 && (Ivar[lli[v, c]] = v)
    end
    dyy0 = dys[Ivar, :]
    # part (2) of dg1: per equation j and legacy column i, tmp_g2(is) * dyy0(JJ(is),:): Octave's full * sparse product sums the
    # non-zeros of each column of the sparse factor in row order (ascending JJ), from zero
    byrow = Dict{Tuple{Int,Int},Vector{Tuple{Int,Float64}}}()
    for k in eachindex(rows2)
        v = vals2[k]
        v == 0 && continue                                         # sparse() keeps no zeros
        l1, l2 = leg[cols2[k, 1]], leg[cols2[k, 2]]
        push!(get!(() -> Tuple{Int,Float64}[], byrow, (rows2[k], l2)), (l1, v))
        l1 != l2 && push!(get!(() -> Tuple{Int,Float64}[], byrow, (rows2[k], l1)), (l2, v))
    end
    dg1 = zeros(n, yy0ex0_nbr, param_nbr)
    for ((r, i), lst) in byrow
        lst = sort([t for t in lst if t[1] <= yy0_nbr]; by=first)
        isempty(lst) && continue
        for p in 1:param_nbr
            s = 0.0
            for (jj, v) in lst
                w = dyy0[jj, p]
                w != 0.0 && (s = s + v * w)
            end
            dg1[r, i, p] = s
        end
    end
    dg1 = g1p + dg1
    dg1 = fd === nothing ? dg1[:, :, indpmodel] : fd.dg1
    # dSigma_e
    dSigma_e = zeros(nexo, nexo, totparam_nbr)
    isdiag_ = !any(Sigma_e[i, j] != 0 for i in 1:nexo for j in 1:nexo if i != j)
    for (jp, k) in enumerate(indpstderr)
        dSigma_e[k, k, jp] = 2 * sqrt(Sigma_e[k, k])
        if !isdiag_
            for kk in 1:nexo
                kk == k && continue
                # a calibrated covariance that set_all_parameters keeps constant (corrected Dynare, ad-calibrated-shock-covariance)
                ((k, kk) in fixed_cov || (kk, k) in fixed_cov) && continue
                dSigma_e[k, kk, jp] = Corr[k, kk] * sqrt(Sigma_e[kk, kk])
                dSigma_e[kk, k, jp] = dSigma_e[k, kk, jp]
            end
        end
    end
    for (jp, (k1, k2)) in enumerate(indpcorr)
        dSigma_e[k1, k2, stderrparam_nbr+jp] = sqrt(Sigma_e[k1, k1]) * sqrt(Sigma_e[k2, k2])
        dSigma_e[k2, k1, stderrparam_nbr+jp] = dSigma_e[k1, k2, stderrparam_nbr+jp]
    end
    # analytic_derivation_mode 0: generalized Sylvester equation for dghx
    cur = findall(!=(0), kcurr)
    lead = findall(!=(0), klead)
    A = zeros(n, n)
    A[:, cur] = g1[:, kcurr[cur]]
    A[:, idx_states] = A[:, idx_states] + _mul(o, g1[:, klead[lead]], ghx[lead, :])
    B = zeros(n, n)
    B[:, nstatic+npred+1:end] = g1[:, klead[lead]]
    zx = vcat(Matrix{Float64}(I, nspred, nspred), ghx[cur, :], _mul(o, ghx[lead, :], ghx[idx_states, :]), zeros(nexo, nspred))
    dRHSx = zeros(n, nspred, modparam_nbr)
    for jp in 1:modparam_nbr
        dRHSx[:, :, jp] = _mul(o, -dg1[:, kyy0, jp], zx[1:yy0_nbr, :])
    end
    dghx = _ad_sylvester3(o, A, B, ghx[idx_states, :], dRHSx)
    flag, icount = 1, 0
    while flag != 0 && icount < 4
        dghx, flag = _ad_sylvester3a(o, dghx, A, B, ghx[idx_states, :], dRHSx)
        icount += 1
    end
    dOm = zeros(n, n, totparam_nbr)
    dghu = zeros(n, nexo, modparam_nbr)
    dA = zeros(n, n, modparam_nbr)
    dA[:, cur, :] = dg1[:, kcurr[cur], :]
    invA = _inv(o, A)
    off = stderrparam_nbr + corrparam_nbr
    for jp in 1:modparam_nbr
        dA[:, idx_states, jp] = dA[:, idx_states, jp] + _mul(o, dg1[:, klead[lead], jp], ghx[lead, :]) + _mul(o, g1[:, klead[lead]], dghx[lead, :, jp])
        dghu[:, :, jp] = _mul(o, -invA, dg1[:, yy0_nbr+1:end, jp] + _mul(o, dA[:, :, jp], ghu))
        dOm[:, :, off+jp] = _mulT(o, _mul(o, dghu[:, :, jp], Sigma_e), ghu) + _mulT(o, _mul(o, ghu, Sigma_e), dghu[:, :, jp])
    end
    for jp in 1:stderrparam_nbr
        dOm[:, :, jp] = _mulT(o, _mul(o, ghu, dSigma_e[:, :, jp]), ghu)
    end
    for jp in 1:corrparam_nbr
        dOm[:, :, stderrparam_nbr+jp] = _mulT(o, _mul(o, ghu, dSigma_e[:, :, stderrparam_nbr+jp]), ghu)
    end
    (dYss=dys[order_var, indpmodel], dghx=cat(zeros(n, nspred, off), dghx; dims=3), dghu=cat(zeros(n, nexo, off), dghu; dims=3),
     dOm=dOm, dSigma_e=dSigma_e, dg1=dg1, dys=dys, g1=g1, g1_static=g1_static, rp_static=rp_static, A=A, B=B, dA=dA, invA=invA,
     nstatic=nstatic, nspred=nspred, order_var=order_var, g1p=g1p)
end

# ------------------------------------------------------------------------------------------ compute_analytic_derivation_info
"""
The calibrated shock covariances whose derivative is zero (corrected Dynare): with estimated shock correlations set_all_parameters.m keeps
them constant, while get_perturbation_params_derivs.m differentiates Sigma_e at constant correlations (ad-calibrated-shock-covariance).
"""
function _ad_fixed_cov(est::Estimation, bug::Bool)
    isempty(est.calibrated_cov) && return Tuple{Int,Int}[]
    any(kk in pr for (_, kk, _) in est.groups.vx for pr in est.calibrated_cov) || return Tuple{Int,Int}[]
    dynare_bug("ad-calibrated-shock-covariance", bug) ? Tuple{Int,Int}[] : est.calibrated_cov
end

"""
`compute_analytic_derivation_info` of dsge_likelihood.m (first derivatives): `DT`, `DOm`, `DP` (vectors of k matrices, mm x mm),
`DYss` (mm x k), `DH` (k matrices, pp x pp), estimation order [stderr shocks, stderr measurement errors, corr shocks, corr
measurement errors, model parameters]. `T`: the Kalman transition matrix; `Pstar`: the initial covariance of the filter (lik_init 1);
`Q`, `Hm`: M_.Sigma_e and M_.H at theta.
"""
function _ad_derivative_info(est::Estimation, theta::AbstractVector, ys, params, ghx, ghu, T, Pstar, Q, Hm; o::_ADOps=_ad_ops(),
                             bug::Bool=false)
    m = est.model
    g = est.groups
    nvx, nvn, ncx, ncn, npar = length(g.vx), length(g.vn), length(g.cx), length(g.cn), length(g.p)
    k = nvx + nvn + ncx + ncn + npar
    indexo = Int[kk for (_, kk, _) in g.vx]
    indparam = Int[kk for (_, kk, _) in g.p]
    indpcorr = Tuple{Int,Int}[(Int(pr[1]), Int(pr[2])) for (_, pr, _) in g.cx]
    C = copy(est.corr0)
    off0 = nvx + nvn
    for (i, (_, (k1, k2), _)) in enumerate(g.cx)
        C[k1, k2] = C[k2, k1] = theta[off0+i]
    end
    fixcov = _ad_fixed_cov(est, bug)
    D = _ad_perturbation_params_derivs(m, ys, params, ghx, ghu, Q, C, indparam, indexo, indpcorr; o=o, fixed_cov=fixcov)
    n = m.n_endo
    iv = sort(invperm(D.order_var)[est.restrict])                 # dr.restrict_var_list (DR positions, ascending)
    nd = size(D.dghx, 3)
    mm = length(iv)
    pos = zeros(Int, n); pos[iv] = 1:mm
    # DT(:,nstatic+(1:nspred),:) = dghx, restricted to iv
    DT_d = [zeros(mm, mm) for _ in 1:nd]
    for j in 1:nd, (cj, col) in enumerate(D.nstatic .+ (1:D.nspred))
        pos[col] == 0 && continue
        for (ri, r) in enumerate(iv)
            DT_d[j][ri, pos[col]] = D.dghx[r, cj, j]
        end
    end
    DOm_d = [D.dOm[iv, iv, j] for j in 1:nd]
    offset = nvx + nvn + ncx + ncn
    DT = [zeros(mm, mm) for _ in 1:k]
    DOm = [zeros(mm, mm) for _ in 1:k]
    for i in 1:nvx
        DT[i] = DT_d[i]; DOm[i] = DOm_d[i]
    end
    for i in 1:ncx
        DT[nvx+nvn+i] = DT_d[nvx+i]; DOm[nvx+nvn+i] = DOm_d[nvx+i]
    end
    for j in 1:npar
        DT[offset+j] = DT_d[nvx+ncx+j]; DOm[offset+j] = DOm_d[nvx+ncx+j]
    end
    DYss = hcat(zeros(mm, offset), D.dYss[iv, :])
    pp = size(Hm, 1)
    DH = [zeros(pp, pp) for _ in 1:k]
    DP = [zeros(mm, mm) for _ in 1:k]
    lik_init = est.options["lik_init"]
    qz, ct = est.options["qz_criterium"], est.options["lyapunov_complex_threshold"]
    lyap(b) = o.oct ? lyapunov_symm_octave(T, b; qz_criterium=qz, lyapunov_complex_threshold=ct) :
                      lyapunov_symm(T, b; qz_criterium=qz, complex_threshold=ct)[1]
    if lik_init == 1
        for i in 1:nvx
            DP[i] = lyap(DOm[i])
        end
    end
    off = nvx
    for (i, (_, kk, _)) in enumerate(g.vn)
        sigma_k = sqrt(Hm[kk, kk])
        DH[i+off][kk, :] = Hm[kk, :] ./ sigma_k
        DH[i+off][:, kk] = Hm[:, kk] ./ sigma_k
        DH[i+off][kk, kk] = 2 * sigma_k
        # calibrated covariances of the measurement errors stay constant (set_all_parameters.m): their derivative is zero;
        # Dynare differentiates them as if the correlation were constant
        if any(((k1, k2),) -> kk in (k1, k2), est.calibrated_cov_ME) && !dynare_bug("ad-measurement-error-score", bug)
            for (k1, k2) in est.calibrated_cov_ME
                kk in (k1, k2) && (DH[i+off][k1, k2] = DH[i+off][k2, k1] = 0.0)
            end
        end
    end
    off += nvn
    for i in 1:ncx
        lik_init == 1 && (DP[i+off] = lyap(DOm[i+off]))
    end
    off += ncx
    for (i, (_, (k1, k2), _)) in enumerate(g.cn)
        dHij = sqrt(Hm[k1, k1]) * sqrt(Hm[k2, k2])
        DH[i+off][k1, k2] = dHij
        DH[i+off][k2, k1] = dHij
    end
    off += ncn
    if lik_init == 1
        for j in 1:npar
            Dj = DT[j+off]
            b = _mulT(o, _mul(o, Dj, Pstar), T) + _mulT(o, _mul(o, T, Pstar), Dj) + DOm[j+off]
            DP[j+off] = lyap(b)
        end
    elseif lik_init == 2 && est.options["Harvey_scale_factor"] == 0 && !dynare_bug("ad-initial-covariance", bug)
        # Pstar = T*0*T' + R*Q*R' = Om: its derivative is DOm (Dynare keeps DP at zero)
        for j in 1:k
            DP[j] = copy(DOm[j])
        end
    end
    (k=k, DT=DT, DYss=DYss, DOm=DOm, DH=DH, DP=DP, mm=mm, pp=pp, derivs=D)
end

# ------------------------------------------------------------------------------------------ kalman_filter.m + computeDLIK.m
"computeDKalman of computeDLIK.m (Z an index vector): DK, DF and the new DP for every parameter."
function _ad_dkalman(T, DT, DOm, P, DP, DH, z, iF, K)
    k = length(DT)
    Pz = P[z, :]
    tmp = P - _sq(K, Pz)
    DF = Vector{Matrix{Float64}}(undef, k); DK = Vector{Matrix{Float64}}(undef, k); DP1 = Vector{Matrix{Float64}}(undef, k)
    PZc = P[:, z]
    for ii in 1:k
        DF[ii] = DP[ii][z, z] + DH[ii]
        DiF = _sq(_sq(-iF, DF[ii]), iF)
        DK[ii] = _sq(DP[ii][:, z], iF) + _sq(PZc, DiF)
        Dtmp = DP[ii] - _sq(DK[ii], Pz) - _sq(K, DP[ii][z, :])
        DP1[ii] = _sqT(_sq(DT[ii], tmp), T) + _sqT(_sq(T, Dtmp), T) + _sqT(_sq(T, tmp), DT[ii]) + DOm[ii]
    end
    DK, DF, DP1
end

"The part of computeDLIK.m after DK and DF (full_Hess false): returns the new `Da` and the score of the period."
function _ad_dlik_period(k, tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF)
    DL = zeros(k)
    Dan = similar(Da)
    for ii in 1:k
        Dv = -Da[z, ii] - DYss[z, ii]
        dtmp = Da[:, ii] + _sq(DK[ii], v) + _sq(K, Dv)
        Dan[:, ii] = _sq(DT[ii], tmp) + _sq(T, dtmp)
        iFDF = _sq(iF, DF[ii])
        DL[ii] = _sqtrace(iFDF) + _sqdot(_sqvt(2 .* Dv, iF), v) - _sqdot(_sqvt(v, _sq(iFDF, iF)), v)
    end
    Dan, DL
end

"""
`kalman_filter.m` with `analytic_derivation` (`computeDLIK.m`, then `kalman_filter_ss.m`): returns `(ok, DLIK, dlik)`, `dlik` the
(periods x k) scores of each period. `ss_bug`: reproduce Dynare's accumulation of the presample periods' scores in the steady-state part.
"""
function _ad_multivariate_filter(Y, a, P, T, QQ, H, z, D; kalman_tol, riccati_tol, presample, rescale, ss_bug=false)
    pp, smpl = size(Y)
    k = D.k
    DT, DYss, DOm, DH = D.DT, D.DYss, D.DOm, D.DH
    DP = [copy(x) for x in D.DP]
    mm = size(T, 1)
    Da = zeros(mm, k)
    DLIK = zeros(k)
    dlik = zeros(smpl, k)
    oldK = nothing
    notsteady = true
    t = 1
    K = iF = DK = DF = nothing
    a = Vector{Float64}(a); P = Matrix{Float64}(P)
    while notsteady && t <= smpl
        v = Y[:, t] - a[z]
        F = P[z, z] + H
        res = _forecast_error_inverse(F, kalman_tol, rescale)
        res === nothing && return false, DLIK, dlik
        iF = res[2]
        K = _sq(P[:, z], iF)
        Ptmp = _sqT(_sq(T, P - _sq(K, P[z, :])), T) + QQ
        tmp = a + _sq(K, v)
        DK, DF, DP = _ad_dkalman(T, DT, DOm, P, DP, DH, z, iF, K)
        Da, DLt = _ad_dlik_period(k, tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF)
        t > presample && (DLIK = DLIK + DLt)
        dlik[t, :] = DLt
        a = _sq(T, tmp)
        P = Ptmp
        Kv = vec(K)
        notsteady = oldK === nothing || _omaxabs(Kv - oldK) > riccati_tol
        oldK = Kv
        t += 1
    end
    DLIK = DLIK / 2
    dlik = dlik / 2
    if t <= smpl                                          # kalman_filter_ss.m
        DL2 = zeros(k)
        for s in t:smpl
            v = Y[:, s] - a[z]
            tmp = a + _sq(K, v)
            Da, DLt = _ad_dlik_period(k, tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF)
            (s > presample || dynare_bug("ad-presample-score", ss_bug)) && (DL2 = DL2 + DLt)
            dlik[s, :] = DLt / 2
            a = _sq(T, tmp)
        end
        DLIK = DLIK + DL2 / 2
    end
    true, DLIK, dlik
end

# ------------------------------------------------------------------------------------------ univariate_kalman_filter.m
"""
`univariate_kalman_filter.m` with `analytic_derivation` (`univariate_computeDLIK.m`, `univariate_computeDstate.m`, then
`univariate_kalman_filter_ss.m`). `Z`: index vector (`Zmat === nothing`) or the rows of the selection matrix `Zmat` (augmented
state); `DHu` (pp x k). Returns `(ok, DLIK, dlik)`; `ok` false when a forecast-error variance is negative (Dynare's NaN likelihood).
"""
function _ad_univariate_filter(Y, a, P, T, QQ, H1, z, Zmat, D, DHu; kalman_tol, riccati_tol, presample, ss_bug=false,
                               data_index=nothing, no_more_missing::Int=1)
    pp, smpl = size(Y)
    k = D.k
    mm = size(T, 1)
    DT, DYss, DOm = D.DT, D.DYss, D.DOm
    DP = [copy(x) for x in D.DP]
    Da = zeros(mm, k)
    DLIK = zeros(k)
    dlik = zeros(smpl, k)
    DDK = [zeros(mm, k) for _ in 1:pp]
    DDF = zeros(pp, k)
    K = fill(NaN, mm, pp)
    oldK = fill(Inf, mm * pp)
    notsteady = true
    t = 1
    a = Vector{Float64}(a); P = Matrix{Float64}(P)
    zf = Zmat !== nothing
    function obs(PM, i)
        if zf
            zr = Zmat[i, :]
            pe = Y[i, t] - _sqdot(zr, a)
            PZ = _sq(PM, zr)
            Fi = _sqdot(zr, PZ) + H1[i]
        else
            zr = z[i]
            pe = Y[i, t] - a[zr]
            PZ = PM[:, zr]
            Fi = PZ[zr] + H1[i]
        end
        zr, pe, PZ, Fi
    end
    dv(zr) = zf ? (-_sqvt(zr, Da) - _sqvt(zr, DYss)) : (-Da[zr, :] - DYss[zr, :])
    score(DF, Dv, Fi, pe) = DF ./ Fi .+ ((2 .* Dv) ./ Fi) .* pe .- (_opow2(pe) / _opow2(Fi)) .* DF
    while notsteady && t <= smpl
        P = (P + P') / 2
        for (n, i) in enumerate(data_index === nothing ? (1:pp) : data_index[t])      # n: position among the observations of the period
            zr, pe, PZ, Fi = obs(P, i)
            if Fi > kalman_tol
                Ki = PZ / Fi
                t >= no_more_missing && (K[:, n] = Ki)
                Dv = dv(zr)
                DF = zeros(k); DK = zeros(mm, k)
                for j in 1:k
                    if zf
                        DF[j] = _sqdot(_sqvt(zr, DP[j]), zr) + DHu[i, j]          # Z*DP(:,:,j)*Z' = (Z*DP)*Z'
                        DK[:, j] = _sq(DP[j], zr) ./ Fi - (PZ .* DF[j]) ./ _opow2(Fi)
                    else
                        DF[j] = DP[j][zr, zr] + DHu[i, j]
                    end
                end
                if !zf
                    F2 = _opow2(Fi)
                    for j in 1:k
                        DK[:, j] = DP[j][:, zr] ./ Fi - (PZ .* DF[j]) ./ F2
                    end
                end
                DDK[n] = DK; DDF[n, :] = DF
                DLt = score(DF, Dv, Fi, pe)
                t > presample && (DLIK = DLIK + DLt)
                dlik[t, :] = dlik[t, :] + DLt
                Da = Da + DK .* pe + Ki * Dv'
                for j in 1:k
                    DPz = zf ? _sq(DP[j], zr) : DP[j][:, zr]
                    DP[j] = DP[j] - DPz * Ki' - PZ * DK[:, j]'
                end
                a = a + Ki .* pe
                P = P - PZ * Ki'
                P = (P + P') / 2
            elseif Fi < 0
                return false, DLIK, dlik
            end
        end
        # univariate_computeDstate (notsteady)
        Da1 = similar(Da)
        DP1 = Vector{Matrix{Float64}}(undef, k)
        for j in 1:k
            Da1[:, j] = _sq(T, Da[:, j]) + _sq(DT[j], a)
            DP1[j] = _sqT(_sq(T, DP[j]), T) + _sqT(_sq(DT[j], P), T) + _sqT(_sq(T, P), DT[j])
        end
        DP = [DP1[j] + DOm[j] for j in 1:k]
        Da = Da1
        a = _sq(T, a)
        P = _sqT(_sq(T, P), T) + QQ
        if t >= no_more_missing
            Kv = vec(K)
            notsteady = _omaxabs(Kv - oldK) > riccati_tol       # NaN entries are ignored; all NaN: false
            oldK = copy(Kv)                # K is filled in place: keep a copy
        end
        t += 1
    end
    DLIK = DLIK / 2
    dlik = dlik / 2
    if t <= smpl                                          # univariate_kalman_filter_ss.m
        DL2 = zeros(k)
        while t <= smpl
            PP = P
            dl_t = zeros(k)
            for i in 1:pp
                zr, pe, PPZ, Fi = obs(PP, i)
                if Fi > kalman_tol
                    Ki = PPZ / Fi
                    a = a + Ki .* pe
                    PP = PP - PPZ * Ki'
                    DK, DF = DDK[i], DDF[i, :]
                    Dv = dv(zr)
                    DLt = score(DF, Dv, Fi, pe)
                    Da = Da + DK .* pe + Ki * Dv'
                    (t > presample || dynare_bug("ad-presample-score", ss_bug)) && (DL2 = DL2 + DLt)
                    dl_t = dl_t + DLt
                end
            end
            Da1 = similar(Da)
            for j in 1:k
                Da1[:, j] = _sq(T, Da[:, j]) + _sq(DT[j], a)
            end
            Da = Da1
            a = _sq(T, a)
            dlik[t, :] = dl_t / 2
            t += 1
        end
        DLIK = DLIK + DL2 / 2
    end
    true, DLIK, dlik
end

# ------------------------------------------------------------------------------------------ priordens.m derivatives
# Octave's x.^2 / x.^3 of a vector with two or more elements is x.*x / x.*x.*x (elem_xpow's special cases); a scalar (one prior
# of the shape) uses the C library's pow.
_ad_pow(x::Float64, p::Int, vec::Bool) = vec ? (p == 2 ? x * x : p == 3 ? x * x * x : _gpow(x, Float64(p))) : _gpow(x, Float64(p))

"""
    _ad_dlogprior(prior, x; second=false) -> (dlprior, d2lprior)

The derivatives of the log prior density (`[~, dlprior, d2lprior] = priordens(...)`), elementwise as lpdfgbeta.m, lpdfgam.m,
lpdfnorm.m, lpdfig1.m, lpdfig2.m and lpdfgweibull.m compute them (uniform: 0). Elements outside the support: -Inf (as the densities).
"""
function _ad_dlogprior(p::Prior, x::AbstractVector; second::Bool=false)
    n = length(x)
    d1 = zeros(n); d2 = zeros(n)
    for sh in (1, 2, 3, 4, 5, 6, 8)
        ids = findall(==(sh), p.shape)
        isempty(ids) && continue
        if sh == 3
            vecb = length(ids) > 1
            for i in ids
                a, b = p.p6[i], p.p7[i]
                d1[i] = -(1 / b) * ((x[i] - a) / b)
                second && (d2[i] = -_ad_pow(1 / b, 2, vecb))
            end
            continue
        elseif sh == 5
            continue
        end
        # the elements inside the support (idx): x(idx) is a vector when there are two or more
        inside = Int[]
        for i in ids
            xi, p3, p4 = x[i], p.p3[i], p.p4[i]
            ok = sh == 1 ? (xi - p3 > 0 && xi - p4 < 0) : sh == 8 ? (xi - p3 >= 0) : (xi - p3 > 0)
            ok ? push!(inside, i) : (d1[i] = sh == 8 ? NaN : -Inf; d2[i] = sh == 8 ? NaN : -Inf)
        end
        isv = length(inside) > 1
        for i in inside
            xi, p3, p4, a, b = x[i], p.p3[i], p.p4[i], p.p6[i], p.p7[i]
            if sh == 1
                d1[i] = (a - 1) / (xi - p3) - (b - 1) / (p4 - xi)
                second && (d2[i] = -(a - 1) / _ad_pow(xi - p3, 2, isv) - (b - 1) / _ad_pow(p4 - xi, 2, isv))
            elseif sh == 2
                z = xi - p3
                d1[i] = (a - 1) / z - 1 / b
                second && (d2[i] = -(a - 1) / _ad_pow(z, 2, isv))
            elseif sh == 4
                z = xi - p3                                  # s = p6, nu = p7
                d1[i] = -(b + 1) / z + a / _ad_pow(z, 3, isv)
                second && (d2[i] = (b + 1) / _ad_pow(z, 2, isv) - 3 * a / _ad_pow(z, 4, isv))
            elseif sh == 6
                z = xi - p3
                d1[i] = -0.5 * (b + 2) / z + 0.5 * a / _ad_pow(z, 2, isv)
                second && (d2[i] = 0.5 * (b + 2) / _ad_pow(z, 2, isv) - a / _ad_pow(z, 3, isv))
            elseif sh == 8
                x0 = xi - p3
                x1 = x0 / b
                x2 = _gpow(x1, a)
                (abs(a - 1) < 1e-12 && x0 < 1e-12) && (d1[i] = NaN; d2[i] = NaN; continue)    # jdx: removed from idx
                x3 = (a - 1) / x0
                x4 = a * x2 / x1 / b
                d1[i] = x3 - x4
                second && (d2[i] = -x3 / x0 - (a - 1) * x4 / x1 / b)
            end
        end
    end
    d1, d2
end

# ------------------------------------------------------------------------------------------ the score of dsge_likelihood
"""
Dynare's refusals of `analytic_derivation` (dynare_estimation_init.m, dsge_likelihood.m, dsge_conditional_likelihood_1.m) and JDyn's
refusals of what Dynare cannot do or does wrongly (an `AnalyticDerivationError`).
"""
function _ad_check_options(est::Estimation)
    _mom_problem(est) === nothing || return nothing                 # GMM's analytic Jacobian (src/mom.jl)
    o = est.options
    _est_flag(o["loglinear"]) && throw(EstimationError("The analytic_derivation and loglinear options are not compatible"))
    _est_flag(get(o, "endogenous_prior", false)) && throw(EstimationError("The analytic_derivation and endogenous_prior options are not compatible"))
    Int(o["kalman_algo"]) == 5 && throw(EstimationError("analytic derivation is incompatible with pruned skewed Kalman filter"))
    Int(o["lik_init"]) == 3 && throw(EstimationError("analytic derivation is incompatible with diffuse filter"))
    _est_flag(get(o, "fast_kalman_filter", false)) && throw(EstimationError("estimation option conflict: analytic_derivation isn't available for fast_kalman_filter"))
    _est_flag(get(o, "heteroskedastic_filter", false)) && throw(EstimationError("estimation option conflict: analytic_derivation isn't available for heteroskedastic_filter"))
    _est_flag(get(o, "conditional_likelihood", false)) && throw(EstimationError("The analytic_derivation and conditional_likelihood are not compatible!"))
    haskey(o, "nl") && throw(AnalyticDerivationError("order 2 (nonlinear filters) is not supported (Dynare's analytic derivatives are those of the first-order Kalman filter)"))
    dsge_var_active(est) && throw(AnalyticDerivationError("dsge_var: Dynare's dsge_var_likelihood has no analytic score"))
    get(o, "occbin", nothing) === nothing || throw(AnalyticDerivationError("OccBin's likelihood has no analytic score"))
    Int(o["lik_init"]) == 4 && throw(AnalyticDerivationError("lik_init=4 is refused: the initial covariance (the solution of the " *
        "Riccati equation) depends on the parameters and Dynare 7.2's score leaves that derivative out, so it is not the gradient of the " *
        "likelihood. Remove analytic_derivation (numerical derivatives) or use lik_init=1"))
    Int(o["lik_init"]) in (1, 2) || throw(AnalyticDerivationError("lik_init=$(o["lik_init"]) is not supported"))
    est.data_index === nothing || Int(o["kalman_algo"]) == 2 || throw(AnalyticDerivationError("missing observations (with a kalman_algo other than 2): Dynare's missing_observations_kalman_filter has no derivative recursion (Dynare stops with an indexing error)"))
    _trend_estimated(est) && throw(AnalyticDerivationError("observation_trends: Dynare ignores the dependence of the trends on the parameters (a wrong score)"))
    _ad_line_mode(est.model) == 0 || throw(AnalyticDerivationError("options_.analytic_derivation_mode = $(_ad_line_mode(est.model)) is set by a MATLAB line: the score of the likelihood is only available with mode 0"))
    est.prior_restrictions === nothing || throw(AnalyticDerivationError("a prior restrictions file: Dynare subtracts its value but not its derivative"))
    _ad_check_steady_state_params(est)
    nothing
end

"""
dynare_estimation_init.m (lines 437-455): with estimated parameters, Dynare evaluates the steady state at the estimated parameters times 1.01;
if the steady-state file or `steady_state_model` block changes a parameter value it prints "The derivatives of Jacobian and steady-state will be
computed numerically" and switches to `analytic_derivation_mode = -2` (numerical `dYss` and `dg1`). JDyn has no mode -2 yet: it refuses.
"""
function _ad_check_steady_state_params(est::Estimation)
    m = est.model
    isempty(est.groups.p) && return
    get!(m.cache, :ad_ss_params_checked) do
        (m.steady_state_fn !== nothing || m.steady_state_model !== nothing || m.steady_state_file !== nothing) || return true
        p = copy(m.params)
        for (_, k, _) in est.groups.p
            p[k] = m.params[k] * 1.01
        end
        chk = !(_est_flag(get(est.options, "diffuse_filter", false)) ||
                get(get(m.options, "steady", Dict{String,Any}()), "steadystate.nocheck", false) == true)
        _, p1 = steady_state(m; params=copy(p), check=chk)
        changed = [j for j in eachindex(p) if !(p1[j] == p[j])]          # NaN counts as changed: Dynare's any(find(params - M_local.params))
        isempty(changed) || throw(AnalyticDerivationError("the steady-state file changes the values of the parameters " *
            "$(join(m.param_names[changed], ", ")): Dynare then switches to analytic_derivation_mode = -2 (the derivatives of the Jacobian and of the steady state are " *
            "computed numerically), which JDyn has not ported yet; use a numerical gradient (mode_compute other than the gradient-based ones with analytic_derivation) or remove analytic_derivation"))
        true
    end
    nothing
end

_ad_bug(est::Estimation) = _model_replicate_bugs(est.model)

"""
    analytic_score(est, theta; hessian="") -> (grad, hess)

The gradient of the objective of `estimation` (minus the log posterior kernel) at `theta`, as `dsge_likelihood.m` returns it with
`options_.analytic_derivation` (DLIK - dlnprior'), and with `hessian="opg"` the outer product of the per-period scores
(`analytic_Hessian='opg'`, for newrat). The objective must be defined at `theta` (`_dsge_likelihood` returned info 0 there: the
filter it chose, `est.last_filter`, is used).
"""
function analytic_score(est::Estimation, theta::AbstractVector; hessian::AbstractString="", o::_ADOps=_ad_ops())
    _ad_check_options(est)
    opts = est.options
    theta = Vector{Float64}(theta)
    Q, Hm = covariances(est, theta)
    ys, G, Hs, params = solve(est, theta)
    r = est.restrict
    T, R, z = G[r, r], Hs[r, :], est.mf
    m = est.model
    a0 = get!(() -> !isempty(_statements_of(m, "filter_initial_state")), m.cache, :has_filter_initial_state)::Bool
    a0 && throw(AnalyticDerivationError("filter_initial_state is not supported"))
    order_var, state_var, _ = dr_ordering(m.lead_lag_incidence)
    ghx = G[order_var, state_var]
    ghu = Hs[order_var, :]
    Y = permutedims(est.data) .- ys[est.obs_decl]
    trend = _trend(est, params, est.nobs)                       # of no estimated parameter (`_ad_check_options`): no part in the score
    trend === nothing || (Y = Y .- trend)
    QQ = o.oct ? omtimes(omtimes(R, Q), R; tb=true) : R * Q * R'
    mm = size(T, 1); pp = length(z)
    lik_init = Int(opts["lik_init"])
    _est_flag(get(opts, "lyapunov_fp", false)) && throw(AnalyticDerivationError("analytic_derivation with lyapunov=fixed_point is not supported"))
    P0 = if lik_init == 1
        lyapunov_solver(T, R, Q, QQ; db=opts["lyapunov_db"], srs=opts["lyapunov_srs"], doubling_tol=opts["lyapunov_doubling_tol"],
                        qz_criterium=opts["qz_criterium"], lyapunov_complex_threshold=opts["lyapunov_complex_threshold"], oct=o.oct)
    else
        P = opts["Harvey_scale_factor"] * Matrix{Float64}(I, mm, mm)
        opts["Harvey_scale_factor"] == 0 ? T * P * T' + QQ : P
    end
    bug = _ad_bug(est)
    D = _ad_derivative_info(est, theta, ys, params, ghx, ghu, T, P0, Q, Hm; o=o, bug=bug)
    k = D.k
    pre = Int(opts["presample"])
    kt, rt = opts["kalman_tol"], opts["riccati_tol"]
    a = zeros(mm)
    if startswith(est.last_filter, "multivariate")
        ok, DLIK, dlik = _ad_multivariate_filter(Y, a, P0, T, QQ, Hm, z, D; kalman_tol=kt, riccati_tol=rt, presample=pre,
                                                 rescale=_est_flag(opts["rescale_prediction_error_covariance"]), ss_bug=bug)
        ok || throw(AnalyticDerivationError("the multivariate filter found a singular forecast-error covariance during the score"))
    else
        correlated = !all(abs.(Hm - Diagonal(diag(Hm))) .< 1e-14)
        if !isempty(est.groups.cn) && !correlated && !dynare_bug("ad-univariate-correlation", bug)
            correlated = true
        end
        if !correlated
            DHu = zeros(pp, k)
            for j in 1:k, i in 1:pp
                DHu[i, j] = D.DH[j][i, i]
            end
            ok, DLIK, dlik = _ad_univariate_filter(Y, a, P0, T, QQ, diag(Hm), z, nothing, D, DHu; kalman_tol=kt, riccati_tol=rt,
                                                   presample=pre, ss_bug=bug, data_index=est.data_index, no_more_missing=est.no_more_missing)
        else
            Z, Te, Qe, Re, Pe, _ = _expand_for_univariate(T, R, Q, P0, nothing, _measurement_matrix(est, mm), Hm)
            QQe = o.oct ? omtimes(omtimes(Re, Qe), Re; tb=true) : Re * Qe * Re'
            n2 = mm + pp
            pad(M, B) = (X = zeros(n2, n2); X[1:mm, 1:mm] = M; X[mm+1:end, mm+1:end] = B; X)
            Da = (k=k, DT=[pad(D.DT[j], zeros(pp, pp)) for j in 1:k], DYss=vcat(D.DYss, zeros(pp, k)),
                  DOm=[pad(D.DOm[j], D.DH[j]) for j in 1:k], DP=[pad(D.DP[j], D.DH[j]) for j in 1:k])
            ok, DLIK, dlik = _ad_univariate_filter(Y, zeros(n2), Pe, Te, QQe, zeros(pp), z, Z, Da, zeros(pp, k); kalman_tol=kt,
                                                   riccati_tol=rt, presample=pre, ss_bug=bug, data_index=est.data_index, no_more_missing=est.no_more_missing)
        end
        ok || throw(AnalyticDerivationError("the univariate filter found a negative forecast-error variance during the score"))
    end
    dlnprior, d2lnprior = _ad_dlogprior(est.prior, theta)
    grad = DLIK - dlnprior
    hess = nothing
    if hessian == "opg"
        dl = vcat(reshape(-dlnprior, 1, :), dlik[pre+1:end, :])
        hess = _sqTN(dl, dl)
    elseif !isempty(hessian)
        throw(AnalyticDerivationError("analytic_Hessian='$hessian' is not supported here"))
    end
    grad, hess
end

"""
    objective_score(est, theta; hessian="") -> (fval, info, penalty, grad, hess)

`dsge_likelihood` called with five outputs and `options_.analytic_derivation`: the objective as `_dsge_likelihood`, the analytic
gradient (where the objective is not defined, Dynare's placeholder: NaN after a bound or definiteness failure, ones after a failure of
the steady state or of the solution) and the Hessian of `analytic_Hessian` (`"opg"`; else `nothing`).
"""
function objective_score(est::Estimation, theta::AbstractVector; hessian::AbstractString="")
    P = _mom_problem(est)
    P === nothing || return mom_score(est, P, theta)
    r = _dsge_likelihood(est, theta)
    code = r[2]
    if code != 0
        # dsge_likelihood.m: DLIK = NaN(1,n) from the start (bounds, definiteness, the filters), ones(n,1) when dynare_resolve fails
        nan_codes = (40, 41, 42, 43, 44, 45, 46, 47, 50, 51, 55, 72)
        g = code in nan_codes ? fill(NaN, length(theta)) : ones(length(theta))
        return r[1], code, r[3], g, nothing
    end
    grad, hess = analytic_score(est, theta; hessian=hessian)
    r[1], 0, r[3], grad, hess
end

"options_.analytic_derivation_mode as MATLAB lines set it (0: Dynare's default)."
_ad_line_mode(m::Model) = (v = _field_at(m.matlab_options, ["analytic_derivation_mode"]); v === missing ? 0 : Int(scalar(v, "options_.analytic_derivation_mode")))

# ------------------------------------------------------------------------------------------ osr/objective.m, analytic branch
"""
`osr/objective.m` with `options_.analytic_derivation` (order 1, optim_weights): `get_perturbation_params_derivs` for the OSR
parameters, `pruned_SS.pruned_state_space_system(M_, options_, dr, i_var, 0, 0, 1)` at order 1 and the loss `weights(:)'*vx(:)`
with `vx = Var_y + E_y*E_y'` and its gradient `sum(weights(:).*dE_yy(:,jp))`, statement for statement. Returns `(loss, df)`.
"""
function _osr_analytic(pr, dr, p; o::_ADOps=_ad_ops())
    m = pr.m
    Sigma = Matrix{Float64}(m.Sigma_e)
    ghx, ghu = Matrix{Float64}(dr["ghx"]), Matrix{Float64}(dr["ghu"])
    nexo = m.n_exo
    D = _ad_perturbation_params_derivs(m, dr["ys"], p, ghx, ghu, Sigma, Matrix{Float64}(I, nexo, nexo), pr.i_params, Int[],
                                       Tuple{Int,Int}[]; o=o)
    order_var = Int.(dr["order_var"])
    _, _, cnt = dr_ordering(m.lead_lag_incidence)
    ns, nsp = cnt.nstatic, cnt.npred + cnt.nboth
    indx = ns .+ (1:nsp)
    inv = zeros(Int, m.n_endo); inv[order_var] = 1:m.n_endo
    indy = inv[pr.i_var]
    A, B, C, Dm = ghx[indx, :], ghu[indx, :], ghx[indy, :], ghu[indy, :]
    npar = length(pr.i_params)
    dA = [D.dghx[indx, :, j] for j in 1:npar]; dB = [D.dghu[indx, :, j] for j in 1:npar]
    dC = [D.dghx[indy, :, j] for j in 1:npar]; dD = [D.dghu[indy, :, j] for j in 1:npar]
    dV = [D.dSigma_e[:, :, j] for j in 1:npar]
    lyap(b) = o.oct ? lyapunov_symm_octave_xu(A, b; qz_criterium=pr.qz) : lyapunov_symm(A, b; qz_criterium=pr.qz)
    Var_z, u = lyap(_mulT(o, _mul(o, B, Sigma), B))
    size(u, 2) > 0 && throw(OSRError("OSR(analytic_derivation): the model has unit roots (pruned_state_space_system's non-stationary variables are not supported)"))
    dVar_z = Vector{Matrix{Float64}}(undef, npar)
    for j in 1:npar
        dOm_z = _mulT(o, _mul(o, dB[j], Sigma), B) + _mulT(o, _mul(o, B, Sigma), dB[j])
        dVar_z[j] = lyap(_mulT(o, _mul(o, dA[j], Var_z), A) + _mulT(o, _mul(o, A, Var_z), dA[j]) + dOm_z)[1]
    end
    Var_y = _mulT(o, _mul(o, C, Var_z), C) + _mulT(o, _mul(o, Dm, Sigma), Dm)
    Var_y[abs.(Var_y) .< 1e-12] .= 0
    ny = length(indy)
    dVar_y = Vector{Matrix{Float64}}(undef, npar)
    for j in 1:npar
        t = _mulT(o, _mul(o, dC[j], Var_z), C) + _mulT(o, _mul(o, C, dVar_z[j]), C) + _mulT(o, _mul(o, C, Var_z), dC[j]) +
            _mulT(o, _mul(o, dD[j], Sigma), Dm) + _mulT(o, _mul(o, Dm, dV[j]), Dm) + _mulT(o, _mul(o, Dm, Sigma), dD[j])
        t[abs.(t) .< 1e-12] .= 0
        dVar_y[j] = t
    end
    Yss = Vector{Float64}(dr["ys"])[order_var]
    E_z = zeros(nsp)
    E_y = Yss[indy] + _mul(o, C, E_z) + zeros(ny)
    vx = Var_y + E_y * E_y'                                  # E_y*E_y': dsyrk with one column, single products
    nz = pr.W .!= 0
    w = pr.W[nz]
    loss = 0.0
    for (wi, vi) in zip(w, vx[nz])
        loss = loss + wi * vi
    end
    df = fill(NaN, npar)
    for j in 1:npar
        dE_y = ((_mul(o, dC[j], E_z) + _mul(o, C, zeros(nsp))) + zeros(ny)) + D.dYss[indy, j]
        dE_yy = (dVar_y[j] + dE_y * E_y') + E_y * dE_y'
        s = 0.0
        for (wi, mi) in zip(w, dE_yy[nz])
            s = s + wi * mi
        end
        df[j] = s
    end
    loss, df
end

# ------------------------------------------------------------------------------------------ second derivatives (analytic_Hessian = 'full')
"Static second derivatives (build_two_dim_hessian of static_g2): dense [eq x n^2], column (var1-1)*n + var2, both triangles."
function _ad_static_g2(m::Model, ys, x, params)
    fTT = model_function(m.fns, Symbol("SparseStaticG2TT!"))
    fG = model_function(m.fns, Symbol("SparseStaticG2!"))
    idx = _idx_matrix(get_or(m.raw, "static_g2_sparse_indices", []), 3)
    st = Int.(get_or(m.raw, "static_tmp_nbr", [0, 0, 0, 0]))
    T = zeros(max(sum(st[1:min(3, length(st))]), 1))
    v = zeros(size(idx, 1))
    try
        Base.invokelatest(fTT, T, Vector{Float64}(ys), Vector{Float64}(x), Vector{Float64}(params))
        Base.invokelatest(fG, T, v, Vector{Float64}(ys), Vector{Float64}(x), Vector{Float64}(params))
    catch e
        e isa DomainError || rethrow()
        fill!(v, NaN)
    end
    n = m.n_endo
    G = zeros(n, n * n)
    for k in axes(idx, 1)
        eq, v1, v2 = idx[k, 1], idx[k, 2] - 1, idx[k, 3] - 1
        G[eq, v1*n+v2+1] = v[k]
        v1 != v2 && (G[eq, v2*n+v1+1] = v[k])
    end
    G
end

"Dynamic third derivatives in the legacy layout, unfolded (legacy_dynamic_g3 + unfold_g3): dense [eq x ny^3], column 1 + l1 + ny*(l2 + ny*l3)."
function _ad_dynamic_g3(m::Model, y3n, x, params, ys, leg, ny)
    rows3, cols3, vals3 = dynamic_sparse_derivs(m, 3, y3n, x, params, ys)
    n = m.n_endo
    G = zeros(n, ny^3)
    for k in eachindex(rows3)
        v = vals3[k]
        v == 0 && continue
        l = sort([leg[cols3[k, 1]] - 1, leg[cols3[k, 2]] - 1, leg[cols3[k, 3]] - 1])
        for p in unique(collect(permutations3(l)))
            G[rows3[k], 1+p[1]+ny*(p[2]+ny*p[3])] += v          # sparse(): duplicates summed
        end
    end
    G
end
permutations3(l) = ((l[1], l[2], l[3]), (l[1], l[3], l[2]), (l[2], l[1], l[3]), (l[2], l[3], l[1]), (l[3], l[1], l[2]), (l[3], l[2], l[1]))

"dyn_vech: the upper triangle, column by column."
function _vech(M::AbstractMatrix)
    n = size(M, 1)
    out = Vector{Float64}(undef, n * (n + 1) ÷ 2)
    b = 0
    for c in 1:n, r in 1:c
        b += 1
        out[b] = M[r, c]
    end
    out
end
"dyn_unvech."
function _unvech(v::AbstractVector)
    m = length(v)
    n = round(Int, (sqrt(1 + 8m) - 1) / 2)
    M = zeros(n, n)
    b = 0
    for c in 1:n, r in 1:c
        b += 1
        M[r, c] = v[b]
        M[c, r] = v[b]
    end
    M
end

"""
The second-order part of `get_perturbation_params_derivs.m` (`d2flag`, analytic_derivation_mode 0, order 1): `d2Yss`
[endo x modparam x modparam] (DR order), `d2KalmanA` [endo^2 x totparam*(totparam+1)/2], `d2Om` [vech x same], each column a
pair (i <= j) in the order j = 1.., i = 1..j. `D` is the first-order result of `_ad_perturbation_params_derivs` for the same point.
`numerical = (d2Yss, d2g1)` (mode -2): finite differences of the steady state (DR order) and the list of the non-zero ones of the dynamic Jacobian.
"""
function _ad_perturbation_params_derivs2(m::Model, ys, params, ghx, ghu, Sigma_e, Corr, indpmodel::Vector{Int}, indpstderr::Vector{Int},
                                        indpcorr::Vector{Tuple{Int,Int}}, D; o::_ADOps=_ad_ops(), fixed_cov=Tuple{Int,Int}[], numerical=nothing)
    lli = m.lead_lag_incidence
    n, nexo = m.n_endo, m.n_exo
    ys = Vector{Float64}(ys); params = Vector{Float64}(params)
    ghx = Matrix{Float64}(ghx); ghu = Matrix{Float64}(ghu); Sigma_e = Matrix{Float64}(Sigma_e)
    order_var, _, cnt = dr_ordering(lli)
    nstatic, npred, nboth, nfwrd = cnt.nstatic, cnt.npred, cnt.nboth, cnt.nfwrd
    nspred = npred + nboth
    nsfwrd = nboth + nfwrd
    P = length(params)
    modparam_nbr, stderrparam_nbr, corrparam_nbr = length(indpmodel), length(indpstderr), length(indpcorr)
    totparam_nbr = modparam_nbr + stderrparam_nbr + corrparam_nbr
    offset = stderrparam_nbr + corrparam_nbr
    idx_states = nstatic .+ (1:nspred)
    yy0_nbr = nspred + n + nsfwrd
    ny = yy0_nbr + nexo
    klag, kcurr, klead = lli[order_var, 1], lli[order_var, 2], lli[order_var, 3]
    leg = _ad_legacy_cols(m)
    x = Vector{Float64}(exo_steady(m))
    g1_static, dys, g1 = D.g1_static, D.dys, D.g1
    d2g1 = Vector{NTuple{5,Float64}}()
    d2ys = g2_static = nothing
    if numerical !== nothing
        append!(d2g1, numerical.d2g1)
    else
        # ---- d2ys (Ratto and Iskrev 2012, equation 15)
        g2_static = _ad_static_g2(m, ys, x, params)
        g1p_t = _ad_param_eval(m, :static, "g1p", ys, x, params)
        g1p_static = zeros(n, n, P)
        for r in axes(g1p_t, 1)
            g1p_static[Int(g1p_t[r, 1]), Int(g1p_t[r, 2]), Int(g1p_t[r, 3])] = g1p_t[r, 4]
        end
        rpp_t = _ad_param_eval(m, :static, "rpp", ys, x, params)
        rpp_static = zeros(n, P, P)
        for r in axes(rpp_t, 1)
            e, p1, p2 = Int(rpp_t[r, 1]), Int(rpp_t[r, 2]), Int(rpp_t[r, 3])
            rpp_static[e, p1, p2] = rpp_t[r, 4]
            rpp_static[e, p2, p1] = rpp_t[r, 4]
        end
        msolve(B) = o.oct ? (r = osparse_mldivide(sparse(-g1_static), B); r isa AbstractVector ? reshape(r, :, 1) : Matrix{Float64}(r)) :
                            (-g1_static) \ B
        d2ys = zeros(n, P, P)
        if all(iszero, g2_static)
            for j in 1:P
                d2ys[:, :, j] = msolve(rpp_static[:, :, j])
            end
        else
            gam = zeros(n, P, P)
            for j in 1:n
                tmp = _sq(Matrix(transpose(g1p_static[j, :, :])), dys)
                G2j = reshape(g2_static[j, :], n, n)
                gam[j, :, :] = _sq(Matrix(transpose(_sq(G2j, dys))), dys) + tmp + Matrix(transpose(tmp))
            end
            for j in 1:P
                d2ys[:, :, j] = msolve(rpp_static[:, :, j] + gam[:, :, j])
            end
        end
        any(isnan, d2ys) && throw(AnalyticDerivationError("the second derivative of the steady state is NaN (non-stationary variables are not supported)"))
        # ---- dynamic: g2 (legacy, both triangles), g3 (legacy, unfolded), g1pp and g2p (legacy, symmetric entries appended)
        y3n = repeat(ys, 3)
        rows2, cols2, vals2 = dynamic_sparse_derivs(m, 2, y3n, x, params, ys)
        g2 = zeros(n, ny * ny)
        for k in eachindex(rows2)
            l1, l2 = leg[cols2[k, 1]] - 1, leg[cols2[k, 2]] - 1
            g2[rows2[k], l1*ny+l2+1] = vals2[k]
            l1 != l2 && (g2[rows2[k], l2*ny+l1+1] = vals2[k])
        end
        g3 = _ad_dynamic_g3(m, y3n, x, params, ys, leg, ny)
        g1pp_t = _ad_param_eval(m, :dynamic, "g1pp", y3n, x, params, ys; dys=dys)
        g1pp = Matrix{Float64}(g1pp_t)
        g1pp[:, 2] = [leg[Int(c)] for c in g1pp[:, 2]]
        g1pp = vcat(g1pp, [g1pp[r, [1, 2, 4, 3, 5]]' for r in axes(g1pp, 1) if g1pp[r, 3] != g1pp[r, 4]]...)
        g2p_t = _ad_param_eval(m, :dynamic, "g2p", y3n, x, params, ys; dys=dys)
        g2p = Matrix{Float64}(g2p_t)
        g2p[:, 2] = [leg[Int(c)] for c in g2p[:, 2]]
        g2p[:, 3] = [leg[Int(c)] for c in g2p[:, 3]]
        g2p = vcat(g2p, [g2p[r, [1, 3, 2, 4, 5]]' for r in axes(g2p, 1) if g2p[r, 2] != g2p[r, 3]]...)
        Ivar = zeros(Int, yy0_nbr)
        for c in 1:3, v in 1:n
            lli[v, c] != 0 && (Ivar[lli[v, c]] = v)
        end
        dyy0ex0 = vcat(dys[Ivar, :], zeros(nexo, P))
        # ---- d2g1 (Ratto and Iskrev 2012, formula 16): five parts
        g3_tmp = reshape(g3, n * ny * ny, ny)
        part4_left = _sq(g3_tmp, dyy0ex0)                            # (eq, l1, l2) x param
        d2ysI = reshape(d2ys[Ivar, :, :], yy0_nbr, P * P)
                d2g1_cols = Dict{Tuple{Int,Int},Vector{Tuple{Int,Float64}}}()     # (eq, col) -> [(linear modparam pair, value)]
        lin = LinearIndices((modparam_nbr, modparam_nbr))
        for j in 1:n
            part5 = _sq(reshape(g2[j, :], ny, ny)[:, 1:yy0_nbr], d2ysI)          # ny x P^2
            for i in 1:ny
                rows4 = [(j - 1) + n * (i - 1) + n * ny * (k - 1) + 1 for k in 1:ny]
                p4 = _sq(Matrix(transpose(part4_left[rows4, :])), dyy0ex0)
                h2 = zeros(ny, P)
                for r in axes(g2p, 1)
                    (Int(g2p[r, 1]) == j && Int(g2p[r, 2]) == i) && (h2[Int(g2p[r, 3]), Int(g2p[r, 4])] = g2p[r, 5])
                end
                p23 = _sq(Matrix(transpose(h2)), dyy0ex0)
                p1 = zeros(P, P)
                for r in axes(g1pp, 1)
                    (Int(g1pp[r, 1]) == j && Int(g1pp[r, 2]) == i) && (p1[Int(g1pp[r, 3]), Int(g1pp[r, 4])] = g1pp[r, 5])
                end
                tmp = p1 + p23 + Matrix(transpose(p23)) + p4 + reshape(part5[i, :], P, P)
                tmp = tmp[indpmodel, indpmodel]
                any(!iszero, tmp) || continue
                for c in 1:modparam_nbr, r in 1:c
                    tmp[r, c] != 0 && push!(get!(() -> Tuple{Int,Float64}[], d2g1_cols, (j, i)), (lin[r, c], tmp[r, c]))
                end
            end
        end
        # find(d2g1_full): column-major, by modparam pair, then by (eq, col) = sub2ind([endo ny], eq, col)
        ents = Tuple{Int,Int,Int,Float64}[]                          # (pair, rowlin, ...)
        for ((j, i), lst) in d2g1_cols, (pl, v) in lst
            push!(ents, (pl, (i - 1) * n + j, 0, v))
        end
        sort!(ents; by=e -> (e[1], e[2]))
        for (pl, rl, _, v) in ents
            ig2, ig1 = divrem(rl - 1, n) .+ (1, 1)
            ip2, ip1 = divrem(pl - 1, modparam_nbr) .+ (1, 1)
            push!(d2g1, (ig1, ig2, ip1, ip2, v))
        end
    end
    # ---- d2Sigma_e: (stderr x stderr) and (stderr x corr); then the upper-triangle pairs in (j, i <= j) order
    tp = totparam_nbr
    d2S_full = Dict{Int,Matrix{Float64}}()
    getS(idx) = get!(() -> zeros(nexo, nexo), d2S_full, idx)
    isdiag_ = !any(Sigma_e[a, b] != 0 for a in 1:nexo for b in 1:nexo if a != b)
    for jp in 1:stderrparam_nbr, ip in 1:jp
        L = (jp - 1) * tp + ip
        if jp == ip
            getS(L)[indpstderr[jp], indpstderr[jp]] = 2
        elseif !isdiag_ && !((indpstderr[jp], indpstderr[ip]) in fixed_cov || (indpstderr[ip], indpstderr[jp]) in fixed_cov)
            S = getS(L)
            S[indpstderr[jp], indpstderr[ip]] = Corr[indpstderr[jp], indpstderr[ip]]
            S[indpstderr[ip], indpstderr[jp]] = Corr[indpstderr[jp], indpstderr[ip]]
        end
    end
    for jp in 1:stderrparam_nbr, ip in 1:corrparam_nbr
        L = (stderrparam_nbr + ip - 1) * tp + jp
        c1, c2 = indpcorr[ip]
        if indpstderr[jp] == c1
            S = getS(L); S[indpstderr[jp], c2] = sqrt(Sigma_e[c2, c2]); S[c2, indpstderr[jp]] = sqrt(Sigma_e[c2, c2])
        end
        if indpstderr[jp] == c2
            S = getS(L); S[indpstderr[jp], c1] = sqrt(Sigma_e[c1, c1]); S[c1, indpstderr[jp]] = sqrt(Sigma_e[c1, c1])
        end
    end
    d2Sig(j, i) = get(d2S_full, (j - 1) * tp + i, nothing)       # pair (i <= j)
    # ---- GAM matrices (Villemot 2011)
    cur = findall(!=(0), kcurr); lead = findall(!=(0), klead); lag = findall(!=(0), klag)
    GAM1 = zeros(n, n); GAM1[:, lead] = -g1[:, klead[lead]]
    GAM0 = zeros(n, n); GAM0[:, cur] = g1[:, kcurr[cur]]
    dg1 = D.dg1
    dGAM1 = zeros(n, n, modparam_nbr); dGAM1[:, lead, :] = -dg1[:, klead[lead], :]
    dGAM0 = zeros(n, n, modparam_nbr); dGAM0[:, cur, :] = dg1[:, kcurr[cur], :]
    function d2GAM(cols, posof, neg, mrows, ncols_)
        out = Dict{Tuple{Int,Int},Matrix{Float64}}()
        for (e, c, p1, p2, v) in d2g1
            k = findfirst(==(c), cols)
            k === nothing && continue
            M = get!(() -> zeros(mrows, ncols_), out, (Int(p1), Int(p2)))
            M[Int(e), posof[k]] = neg ? -v : v                      # g22(sub2ind(...)) = ...: the last row wins
        end
        out
    end
    d2GAM1 = d2GAM(klead[lead], lead, true, n, n)
    d2GAM0 = d2GAM(kcurr[cur], cur, false, n, n)
    d2GAM2 = d2GAM(klag[lag], lag, true, n, n)
    d2GAM3 = d2GAM(collect(yy0_nbr .+ (1:nexo)), collect(1:nexo), true, n, nexo)
    g2nd(dict, i, j, mr, nc) = get(dict, (i, j), zeros(mr, nc))
    KalmanA = zeros(n, n); KalmanA[:, idx_states] = ghx
    KalmanB = ghu
    dghx_m = D.dghx[:, :, offset+1:end]; dghu_m = D.dghu[:, :, offset+1:end]
    dKalmanA = zeros(n, n, modparam_nbr); dKalmanA[:, idx_states, :] = dghx_m
    MM = GAM0 - _mul(o, GAM1, KalmanA)
    invMM = _inv(o, MM)
    modparam_nbr2 = modparam_nbr * (modparam_nbr + 1) ÷ 2
    bsize = floor(Int, sqrt(modparam_nbr2))
    x2x = zeros(n * n, modparam_nbr2)
    QQ = zeros(n, n, bsize)
    jcount = 0; cumjcount = 0
    for i in 1:modparam_nbr, j in 1:i
        elem1 = g2nd(d2GAM0, j, i, n, n) - _mul(o, g2nd(d2GAM1, j, i, n, n), KalmanA)
        elem1 = g2nd(d2GAM2, j, i, n, n) - _mul(o, elem1, KalmanA)
        elemj0 = dGAM0[:, :, j] - _mul(o, dGAM1[:, :, j], KalmanA)
        elemi0 = dGAM0[:, :, i] - _mul(o, dGAM1[:, :, i], KalmanA)
        elem2 = _mul(o, -elemj0, dKalmanA[:, :, i]) - _mul(o, elemi0, dKalmanA[:, :, j])
        elem2 = elem2 + _mul(o, _mul(o, dGAM1[:, :, j], dKalmanA[:, :, i]) + _mul(o, dGAM1[:, :, i], dKalmanA[:, :, j]), KalmanA)
        elem2 = elem2 + _mul(o, GAM1, _mul(o, dKalmanA[:, :, i], dKalmanA[:, :, j]) + _mul(o, dKalmanA[:, :, j], dKalmanA[:, :, i]))
        jcount += 1
        QQ[:, :, jcount] = elem1 + elem2
        if jcount == bsize || j * i == modparam_nbr^2
            j * i == modparam_nbr^2 && (QQ = QQ[:, :, 1:jcount])
            xx2 = _ad_sylvester3(o, MM, -GAM1, KalmanA, QQ)
            flag, ic = 1, 0
            while flag != 0 && ic < 4
                xx2, flag = _ad_sylvester3a(o, xx2, MM, -GAM1, KalmanA, QQ)
                ic += 1
            end
            x2x[:, cumjcount+1:cumjcount+jcount] = reshape(xx2, n * n, jcount)
            cumjcount += jcount
            jcount = 0
        end
    end
    tot2 = tp * (tp + 1) ÷ 2
    d2KalmanA = zeros(n * n, tot2)
    d2Om = zeros(n * (n + 1) ÷ 2, tot2)
    dSigma_e = D.dSigma_e
    jcount = 0; icount = 0
    for j in 1:tp, i in 1:j
        jcount += 1
        if j <= offset
            S = d2Sig(j, i)
            S === nothing && (S = zeros(nexo, nexo))
            d2Om[:, jcount] = _vech(_mulT(o, _mul(o, KalmanB, S), KalmanB))
        else
            jind = j - offset; iind = i - offset
            if i <= offset
                y = _mulT(o, _mul(o, dghu_m[:, :, jind], dSigma_e[:, :, i]), KalmanB) + _mulT(o, _mul(o, KalmanB, dSigma_e[:, :, i]), dghu_m[:, :, jind])
                d2Om[:, jcount] = _vech(y)
            else
                icount += 1
                dKalmanAj = reshape(x2x[:, icount], n, n)
                elem1 = g2nd(d2GAM0, iind, jind, n, n) - _mul(o, g2nd(d2GAM1, iind, jind, n, n), KalmanA)
                elem1 = elem1 - (_mul(o, dGAM1[:, :, jind], dKalmanA[:, :, iind]) + _mul(o, dGAM1[:, :, iind], dKalmanA[:, :, jind]))
                elemj0 = dGAM0[:, :, jind] - _mul(o, dGAM1[:, :, jind], KalmanA) - _mul(o, GAM1, dKalmanA[:, :, jind])
                elemi0 = dGAM0[:, :, iind] - _mul(o, dGAM1[:, :, iind], KalmanA) - _mul(o, GAM1, dKalmanA[:, :, iind])
                elem0 = _mul(o, elemj0, dghu_m[:, :, iind]) + _mul(o, elemi0, dghu_m[:, :, jind])
                y = _mul(o, invMM, g2nd(d2GAM3, iind, jind, n, nexo) - elem0 - _mul(o, elem1 - _mul(o, GAM1, dKalmanAj), KalmanB))
                y = _mulT(o, _mul(o, y, Sigma_e), KalmanB) + _mulT(o, _mul(o, KalmanB, Sigma_e), y) +
                    _mulT(o, _mul(o, dghu_m[:, :, jind], Sigma_e), dghu_m[:, :, iind]) + _mulT(o, _mul(o, dghu_m[:, :, iind], Sigma_e), dghu_m[:, :, jind])
                d2KalmanA[:, jcount] = vec(dKalmanAj)
                d2Om[:, jcount] = _vech(y)
            end
        end
    end
    (d2Yss=numerical === nothing ? d2ys[order_var, indpmodel, indpmodel] : numerical.d2Yss, d2KalmanA=d2KalmanA, d2Om=d2Om, d2ys=d2ys, g2_static=g2_static, d2g1=d2g1, x2x=x2x)
end

# ------------------------------------------------------------------------------------------ compute_analytic_derivation_info, full_Hess
"""
The second-derivative part of `compute_analytic_derivation_info` (`analytic_Hessian = 'full'`): `D2T` [mm^2 x k(k+1)/2],
`D2Om` and `D2P` [vech(mm) x k(k+1)/2], `D2Yss` [mm x k x k], `D2H` [pp x pp x k x k], in the estimation's parameter order.
`D` is the first-order info (`_ad_derivative_info`), `D2` the result of `_ad_perturbation_params_derivs2`.
"""
function _ad_derivative_info2(est::Estimation, D, D2, T, Pstar, Hm; o::_ADOps=_ad_ops())
    g = est.groups
    nvx, nvn, ncx, ncn, npar = length(g.vx), length(g.vn), length(g.cx), length(g.cn), length(g.p)
    k = D.k
    m = est.model
    n = m.n_endo
    iv = sort(invperm(D.derivs.order_var)[est.restrict])
    mm = length(iv)
    indD2T = vec(LinearIndices((n, n))[iv, iv])
    vpos = _unvech(collect(1.0:n*(n+1)÷2))
    indD2Om = round.(Int, _vech(vpos[iv, iv]))
    D2T0 = D2.d2KalmanA[indD2T, :]
    D2Om0 = D2.d2Om[indD2Om, :]
    D2Yss0 = D2.d2Yss[iv, :, :]
    offset = nvx + nvn + ncx + ncn
    n_ins = nvn + ncn
    ncols = k * (k + 1) ÷ 2
    if n_ins > 0
        tder = nvx + ncx + npar
        e2d = zeros(Int, k)
        e2d[1:nvx] = 1:nvx
        e2d[nvx+nvn+1:nvx+nvn+ncx] = nvx+1:nvx+ncx
        e2d[offset+1:end] = nvx+ncx+1:tder
        D2T = zeros(mm * mm, ncols); D2Om = zeros(size(D2Om0, 1), ncols)
        jc = 0
        for ii in 1:k, jj in 1:ii
            jc += 1
            di, dj = e2d[ii], e2d[jj]
            if di > 0 && dj > 0
                dl, ds = max(di, dj), min(di, dj)
                jd = dl * (dl - 1) ÷ 2 + ds
                D2T[:, jc] = D2T0[:, jd]; D2Om[:, jc] = D2Om0[:, jd]
            end
        end
    else
        D2T, D2Om = D2T0, D2Om0
    end
    D2Yss = zeros(mm, k, k)
    D2Yss[:, offset+1:end, offset+1:end] = D2Yss0
    pp = size(Hm, 1)
    D2H = zeros(pp, pp, k, k)
    D2P = zeros(size(D2Om))
    lik_init = est.options["lik_init"]
    qz, ct = est.options["qz_criterium"], est.options["lyapunov_complex_threshold"]
    lyap(b) = o.oct ? lyapunov_symm_octave(T, b; qz_criterium=qz, lyapunov_complex_threshold=ct) :
                      lyapunov_symm(T, b; qz_criterium=qz, complex_threshold=ct)[1]
    DT, DP = D.DT, D.DP
    jcount = 0
    if lik_init == 1
        for i in 1:nvx, j in 1:i
            jcount += 1
            D2P[:, jcount] = _vech(lyap(_unvech(D2Om[:, jcount])))
        end
    end
    off = nvx
    for (i, (_, kk, _)) in enumerate(g.vn)
        sigma_k = sqrt(Hm[kk, kk])
        D2H[kk, kk, i+off, i+off] = 2
        for j in 1:i+off
            jcount += 1
            if j > nvx && j <= nvx + nvn && j != i + off
                kj = g.vn[j-nvx][2]
                if kj != kk
                    sigma_kj = sqrt(Hm[kj, kj])
                    cv = Hm[kk, kj] / (sigma_k * sigma_kj)
                    D2H[kk, kj, i+off, j] = cv; D2H[kj, kk, i+off, j] = cv
                    D2H[kk, kj, j, i+off] = cv; D2H[kj, kk, j, i+off] = cv
                end
            end
        end
    end
    off += nvn
    for i in 1:ncx
        DPi = DP[i+off]
        for j in 1:i+off
            jcount += 1
            D2Omij = _unvech(D2Om[:, jcount])
            if any(!iszero, D2Omij) && lik_init == 1
                DTj = DT[j]
                tmpv = _mulT(o, _mul(o, DTj, DPi), T) + _mulT(o, _mul(o, T, DPi), DTj) + D2Omij
                D2P[:, jcount] = _vech(lyap(tmpv))
            end
        end
    end
    off += ncx
    for (i, (_, (k1, k2), _)) in enumerate(g.cn)
        for j in 1:i+off
            jcount += 1
            if j > nvx && j <= nvx + nvn
                kj = g.vn[j-nvx][2]
                if kj == k1
                    D2H[k1, k2, j, i+off] = sqrt(Hm[k2, k2])
                    D2H[k2, k1, j, i+off] = D2H[k1, k2, j, i+off]; D2H[k1, k2, i+off, j] = D2H[k1, k2, j, i+off]; D2H[k2, k1, i+off, j] = D2H[k1, k2, j, i+off]
                end
                if kj == k2
                    D2H[k1, k2, j, i+off] = D2H[k1, k2, j, i+off] + sqrt(Hm[k1, k1])
                    D2H[k2, k1, j, i+off] = D2H[k1, k2, j, i+off]; D2H[k1, k2, i+off, j] = D2H[k1, k2, j, i+off]; D2H[k2, k1, i+off, j] = D2H[k1, k2, j, i+off]
                end
            end
        end
    end
    off += ncn
    if lik_init == 1
        for j in 1:npar
            DTj = DT[j+off]; DPj = DP[j+off]
            for i in 1:j+off
                jcount += 1
                DTi = DT[i]; DPi = DP[i]
                D2Tij = reshape(D2T[:, jcount], mm, mm)
                D2Omij = _unvech(D2Om[:, jcount])
                tmp = _mulT(o, _mul(o, D2Tij, Pstar), T) + _mulT(o, _mul(o, T, Pstar), D2Tij) + _mulT(o, _mul(o, DTi, DPj), T) +
                      _mulT(o, _mul(o, DTj, DPi), T) + _mulT(o, _mul(o, T, DPj), DTi) + _mulT(o, _mul(o, T, DPi), DTj) +
                      _mulT(o, _mul(o, DTi, Pstar), DTj) + _mulT(o, _mul(o, DTj, Pstar), DTi) + D2Omij
                D2P[:, jcount] = _vech(lyap(tmp))
            end
        end
    end
    (D2T=D2T, D2Yss=D2Yss, D2Om=D2Om, D2H=D2H, D2P=D2P)
end

# ------------------------------------------------------------------------------------------ the filters with the full Hessian
"computeD2Kalman of computeDLIK.m (Z an index vector): D2K, D2F (k x k arrays of matrices) and the new D2P (vech columns)."
function _ad_d2kalman(A, dA, d2A, d2Om, P0, dP0, d2P1, DH, D2H, z, iF, K0, dK0)
    k = length(dA)
    ns, no = size(K0)
    tmp = P0 - _sq(K0, P0[z, :])
    d2K = Matrix{Matrix{Float64}}(undef, k, k); d2S = Matrix{Matrix{Float64}}(undef, k, k)
    d2P1 = copy(d2P1)
    P0z = P0[:, z]; P0r = P0[z, :]
    jcount = 0
    for ii in 1:k
        dAi = dA[ii]
        dFi = dP0[ii][z, z] + DH[ii]
        diFi = _sq(_sq(-iF, dFi), iF)
        dKi = dK0[ii]
        for jj in 1:ii
            jcount += 1
            dAj = dA[jj]
            dFj = dP0[jj][z, z] + DH[jj]
            diFj = _sq(_sq(-iF, dFj), iF)
            dKj = dK0[jj]
            d2Aij = reshape(d2A[:, jcount], ns, ns)
            d2Pij = _unvech(d2P1[:, jcount])
            d2Omij = _unvech(d2Om[:, jcount])
            d2Fij = d2Pij[z, z] + D2H[:, :, jj, ii]
            d2iF = _sq(_sq(-diFi, dFj), iF) - _sq(_sq(iF, d2Fij), iF) - _sq(_sq(iF, dFj), diFi)
            d2Kij = _sq(d2Pij[:, z], iF) + _sq(P0z, d2iF) + _sq(dP0[jj][:, z], diFi) + _sq(dP0[ii][:, z], diFj)
            d2KCP = _sq(d2Kij, P0r) + _sq(K0, d2Pij[z, :]) + _sq(dKi, dP0[jj][z, :]) + _sq(dKj, dP0[ii][z, :])
            dtmpi = dP0[ii] - _sq(dK0[ii], P0r) - _sq(K0, dP0[ii][z, :])
            dtmpj = dP0[jj] - _sq(dK0[jj], P0r) - _sq(K0, dP0[jj][z, :])
            d2tmp = d2Pij - d2KCP
            d2AtmpA = _sqT(_sq(d2Aij, tmp), A) + _sqT(_sq(A, d2tmp), A) + _sqT(_sq(A, tmp), d2Aij) + _sqT(_sq(dAi, dtmpj), A) +
                      _sqT(_sq(dAj, dtmpi), A) + _sqT(_sq(A, dtmpj), dAi) + _sqT(_sq(A, dtmpi), dAj) + _sqT(_sq(dAi, tmp), dAj) +
                      _sqT(_sq(dAj, tmp), dAi)
            d2K[ii, jj] = d2Kij; d2K[jj, ii] = d2Kij
            d2P1[:, jcount] = _vech(d2AtmpA + d2Omij)
            d2S[ii, jj] = d2Fij; d2S[jj, ii] = d2Fij
        end
    end
    d2K, d2S, d2P1
end

"getHesst_ij of computeDLIK.m."
function _ad_hesst_ij(e, dei, dej, d2eij, iS, diSi, diSj, d2iSij, dSj, d2Sij)
    _sqtrace(_sq(diSi, dSj) + _sq(iS, d2Sij)) + _sqdot(_sqvt(e, d2iSij), e) +
        2 * (((_sqdot(_sqvt(dei, diSj), e) + _sqdot(_sqvt(dei, iS), dej)) + _sqdot(_sqvt(e, diSi), dej)) + _sqdot(_sqvt(e, iS), d2eij))
end

"""
computeDLIK.m with `full_Hess` (Z an index vector): the new `Da`, `D2a` (mm x k x k), the score and the lower triangle of the
Hessian term of the period. `DK`, `DF`, `D2K`, `D2F` are those of the period (or of the last non-steady period).
"""
function _ad_dlik_period_full(k, tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF, D2a, D2Yss, D2T, D2K, D2F)
    mm = size(T, 1)
    Dv = zeros(length(v), k)
    for ii in 1:k
        Dv[:, ii] = -Da[z, ii] - DYss[z, ii]
    end
    Hesst = zeros(k, k)
    DL = zeros(k)
    dtmp = zeros(size(Da))
    Dan = copy(Da)
    D2a = copy(D2a)
    jcount = 0
    for ii in 1:k
        dKi = DK[ii]
        dtmp[:, ii] = Da[:, ii] + _sq(dKi, v) + _sq(K, Dv[:, ii])
        diFi = _sq(_sq(-iF, DF[ii]), iF)
        for jj in 1:ii
            jcount += 1
            dFj = DF[jj]
            diFj = _sq(_sq(-iF, DF[jj]), iF)
            dKj = DK[jj]
            d2Kij = D2K[jj, ii]
            d2Fij = D2F[jj, ii]
            d2iFij = _sq(_sq(-diFi, dFj), iF) - _sq(_sq(iF, d2Fij), iF) - _sq(_sq(iF, dFj), diFi)
            d2vij = -D2Yss[z, jj, ii] - D2a[z, jj, ii]
            d2tmpij = D2a[:, jj, ii] + _sq(d2Kij, v) + _sq(dKj, Dv[:, ii]) + _sq(dKi, Dv[:, jj]) + _sq(K, d2vij)
            D2a[:, jj, ii] = _sq(reshape(D2T[:, jcount], mm, mm), tmp) + _sq(DT[jj], dtmp[:, ii]) + _sq(DT[ii], dtmp[:, jj]) + _sq(T, d2tmpij)
            D2a[:, ii, jj] = D2a[:, jj, ii]
            Hesst[ii, jj] = _ad_hesst_ij(v, Dv[:, ii], Dv[:, jj], d2vij, iF, diFi, diFj, d2iFij, dFj, d2Fij)
        end
        Dan[:, ii] = _sq(DT[ii], tmp) + _sq(T, dtmp[:, ii])
        iFDF = _sq(iF, DF[ii])
        DL[ii] = _sqtrace(iFDF) + _sqdot(_sqvt(2 .* Dv[:, ii], iF), v) - _sqdot(_sqvt(v, _sq(iFDF, iF)), v)
    end
    Dan, D2a, DL, Hesst
end

"Hess + tril(Hess,-1)'."
function _ad_symtril(H)
    H = copy(H)
    k = size(H, 1)
    for j in 1:k, i in j+1:k
        H[j, i] = H[j, i] + H[i, j]
    end
    H
end

"""
`kalman_filter.m` + `kalman_filter_ss.m` with `analytic_Hessian = 'full'`: `(ok, DLIK, Hess)` as kalman_filter returns them
(`Hess` is minus half the sum of the Hessian terms, symmetrised from the lower triangle).
"""
function _ad_multivariate_filter_full(Y, a, P, T, QQ, H, z, D, D2; kalman_tol, riccati_tol, presample, rescale, ss_bug=false)
    pp, smpl = size(Y)
    k = D.k
    DT, DYss, DOm, DH = D.DT, D.DYss, D.DOm, D.DH
    D2T, D2Yss, D2Om, D2H = D2.D2T, D2.D2Yss, D2.D2Om, D2.D2H
    DP = [copy(x) for x in D.DP]
    D2P = copy(D2.D2P)
    mm = size(T, 1)
    Da = zeros(mm, k); D2a = zeros(mm, k, k)
    DLIK = zeros(k); Hess = zeros(k, k)
    oldK = nothing
    notsteady = true
    t = 1
    K = iF = DK = DF = D2K = D2F = nothing
    a = Vector{Float64}(a); P = Matrix{Float64}(P)
    while notsteady && t <= smpl
        v = Y[:, t] - a[z]
        F = P[z, z] + H
        res = _forecast_error_inverse(F, kalman_tol, rescale)
        res === nothing && return false, DLIK, Hess
        iF = res[2]
        K = _sq(P[:, z], iF)
        Ptmp = _sqT(_sq(T, P - _sq(K, P[z, :])), T) + QQ
        tmp = a + _sq(K, v)
        DK, DF, DP1 = _ad_dkalman(T, DT, DOm, P, DP, DH, z, iF, K)
        D2K, D2F, D2P = _ad_d2kalman(T, DT, D2T, D2Om, P, DP, D2P, DH, D2H, z, iF, K, DK)
        DP = DP1
        Da, D2a, DLt, Ht = _ad_dlik_period_full(k, tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF, D2a, D2Yss, D2T, D2K, D2F)
        if t > presample
            DLIK = DLIK + DLt
            Hess = Hess + Ht
        end
        a = _sq(T, tmp)
        P = Ptmp
        Kv = vec(K)
        notsteady = oldK === nothing || _omaxabs(Kv - oldK) > riccati_tol
        oldK = Kv
        t += 1
    end
    DLIK = DLIK / 2
    Hess = _ad_symtril(Hess)
    Hess = -Hess / 2
    if t <= smpl                                          # kalman_filter_ss.m
        DL2 = zeros(k); H2 = zeros(k, k)
        for s in t:smpl
            v = Y[:, s] - a[z]
            tmp = a + _sq(K, v)
            Da, D2a, DLt, Ht = _ad_dlik_period_full(k, tmp, z, v, T, K, iF, Da, DYss, DT, DK, DF, D2a, D2Yss, D2T, D2K, D2F)
            if s > presample || dynare_bug("ad-presample-score", ss_bug)
                DL2 = DL2 + DLt
                H2 = H2 + Ht
            end
            a = _sq(T, tmp)
        end
        DLIK = DLIK + DL2 / 2
        H2 = _ad_symtril(H2)
        Hess = Hess + (-H2 / 2)
    end
    true, DLIK, Hess
end

"""
`univariate_kalman_filter.m` + `univariate_kalman_filter_ss.m` with `analytic_Hessian = 'full'` (univariate_computeDLIK.m and
univariate_computeDstate.m with the second derivatives): `(ok, DLIK, Hess)`. `D2Hu` is pp x k x k.
"""
function _ad_univariate_filter_full(Y, a, P, T, QQ, H1, z, Zmat, D, DHu, D2, D2Hu; kalman_tol, riccati_tol, presample, ss_bug=false,
                                    data_index=nothing, no_more_missing::Int=1)
    pp, smpl = size(Y)
    k = D.k
    mm = size(T, 1)
    DT, DYss, DOm = D.DT, D.DYss, D.DOm
    D2T, D2Yss, D2Om = D2.D2T, D2.D2Yss, D2.D2Om
    DP = [copy(x) for x in D.DP]
    D2P = copy(D2.D2P)
    Da = zeros(mm, k); D2a = zeros(mm, k, k)
    DLIK = zeros(k); Hess = zeros(k, k)
    DDK = [zeros(mm, k) for _ in 1:pp]; DDF = zeros(pp, k)
    DD2K = [zeros(mm, k, k) for _ in 1:pp]; DD2F = zeros(pp, k, k)
    K = fill(NaN, mm, pp)
    oldK = fill(Inf, mm * pp)
    notsteady = true
    t = 1
    a = Vector{Float64}(a); P = Matrix{Float64}(P)
    zf = Zmat !== nothing
    F2(F) = _opow2(F); F3(F) = _gpow(F, 3.0)
    # univariate_computeDLIK with full_Hess: returns (DLt, Hesst) and updates Da, D2a, DP, D2P (notsteady) in the closure's state
    function dlik!(n, i, zr, v, Ki, PZ, F, ns::Bool)
        if ns
            Dv = zf ? (-_sqvt(zr, Da) - _sqvt(zr, DYss)) : (-Da[zr, :] - DYss[zr, :])
            DF = zeros(k); DK = zeros(mm, k)
            if zf
                for j in 1:k
                    DF[j] = _sqdot(_sqvt(zr, DP[j]), zr) + DHu[i, j]
                    DK[:, j] = _sq(DP[j], zr) ./ F - (PZ .* DF[j]) ./ F2(F)
                end
            else
                for j in 1:k
                    DF[j] = DP[j][zr, zr] + DHu[i, j]
                end
                for j in 1:k
                    DK[:, j] = DP[j][:, zr] ./ F - (PZ .* DF[j]) ./ F2(F)
                end
            end
            D2F = zeros(k, k); D2K = zeros(mm, k, k); D2v = zeros(k, k)
            jcount = 0
            if zf
                for j in 1:k
                    for ii in 1:k
                        D2v[ii, j] = -_sqdot(zr, D2a[:, ii, j]) - _sqdot(zr, D2Yss[:, ii, j])
                    end
                    for ii in 1:j
                        jcount += 1
                        tmpM = _unvech(D2P[:, jcount])
                        D2F[j, ii] = _sqdot(_sqvt(zr, tmpM), zr) + D2Hu[i, j, ii]
                        D2F[ii, j] = D2F[j, ii]
                        D2K[:, j, ii] = _sq(tmpM, zr) ./ F - (_sq(DP[j], zr) .* DF[ii]) ./ F2(F) - (_sq(DP[ii], zr) .* DF[j]) ./ F2(F) -
                                        (PZ .* D2F[j, ii]) ./ F2(F) + (((2 .* PZ) ./ F3(F)) .* DF[ii]) .* DF[j]
                        D2K[:, ii, j] = D2K[:, j, ii]
                    end
                end
            else
                for j in 1:k, ii in 1:k
                    D2v[ii, j] = -D2a[zr, ii, j] - D2Yss[zr, ii, j]
                end
                for j in 1:k, ii in 1:j
                    jcount += 1
                    tmpM = _unvech(D2P[:, jcount])
                    D2F[j, ii] = tmpM[zr, zr] + D2Hu[i, j, ii]
                    D2F[ii, j] = D2F[j, ii]
                    D2K[:, ii, j] = tmpM[:, zr] ./ F
                    D2K[:, ii, j] = D2K[:, ii, j] - (PZ .* D2F[j, ii]) ./ F2(F) - (DP[ii][:, zr] .* DF[j]) ./ F2(F) -
                                    (DP[j][:, zr] .* DF[ii]) ./ F2(F) + (((2 / F3(F)) .* PZ) .* DF[ii]) .* DF[j]
                    D2K[:, j, ii] = D2K[:, ii, j]
                end
            end
            DD2K[n] = D2K; DD2F[n, :, :] = D2F
            DDK[n] = DK; DDF[n, :] = DF
        else
            DK = DDK[n]; DF = DDF[n, :]
            D2K = DD2K[n]; D2F = DD2F[n, :, :]
            Dv = zf ? (-_sqvt(zr, Da) - _sqvt(zr, DYss)) : (-Da[zr, :] - DYss[zr, :])
            D2v = zeros(k, k)
            for j in 1:k, ii in 1:k
                D2v[ii, j] = zf ? (-_sqdot(zr, D2a[:, ii, j]) - _sqdot(zr, D2Yss[:, ii, j])) : (-D2a[zr, ii, j] - D2Yss[zr, ii, j])
            end
        end
        DLt = DF ./ F .+ ((2 .* Dv) ./ F) .* v .- (_opow2(v) / F2(F)) .* DF
        DFDF = DF * DF'
        Ht = D2F ./ F - (1 / F2(F)) .* DFDF + ((2 .* D2v) ./ F) .* v + (2 .* (Dv * Dv')) ./ F - ((2 .* (DF * Dv')) .* v) ./ F2(F) -
             (_opow2(v) / F2(F)) .* D2F - ((2 * v) / F2(F)) .* (Dv * DF') + ((2 * _opow2(v)) / F3(F)) .* DFDF
        Danew = Da + DK .* v + Ki * Dv'
        D2a = D2a + D2K .* v
        for j in 1:k, ii in 1:j
            D2a[:, j, ii] = D2a[:, j, ii] + DK[:, ii] .* Dv[j] + DK[:, j] .* Dv[ii] + Ki .* D2v[j, ii]
            D2a[:, ii, j] = D2a[:, j, ii]
        end
        if ns
            DPZ = [zf ? _sq(DP[j], zr) : DP[j][:, zr] for j in 1:k]
            DP1 = [DP[j] - DPZ[j] * Ki' - PZ * DK[:, j]' for j in 1:k]
            jcount = 0
            for j in 1:k, ii in 1:j
                jcount += 1
                tmpM = _unvech(D2P[:, jcount])
                D2PZ = zf ? _sq(tmpM, zr) : tmpM[:, zr]
                tmpM = tmpM - D2PZ * Ki' - DPZ[j] * DK[:, ii]' - DPZ[ii] * DK[:, j]' - PZ * D2K[:, j, ii]'
                D2P[:, jcount] = _vech(tmpM)
            end
            DP = DP1
        end
        Da = Danew
        DLt, Ht
    end
    function obs(PM, i, tt)
        if zf
            zr = Zmat[i, :]
            pe = Y[i, tt] - _sqdot(zr, a)
            PZ = _sq(PM, zr)
            Fi = _sqdot(zr, PZ) + H1[i]
        else
            zr = z[i]
            pe = Y[i, tt] - a[zr]
            PZ = PM[:, zr]
            Fi = PZ[zr] + H1[i]
        end
        zr, pe, PZ, Fi
    end
    # univariate_computeDstate with the second derivatives
    function dstate!(ns::Bool)
        Da1 = similar(Da)
        for j in 1:k
            Da1[:, j] = _sq(T, Da[:, j]) + _sq(DT[j], a)
        end
        D2an = copy(D2a)
        jcount = 0
        D2Pn = copy(D2P)
        for j in 1:k, ii in 1:j
            jcount += 1
            D2an[:, j, ii] = _sq(DT[ii], Da[:, j]) + _sq(DT[j], Da[:, ii]) + _sq(T, D2a[:, j, ii]) + _sq(reshape(D2T[:, jcount], mm, mm), a)
            D2an[:, ii, j] = D2an[:, j, ii]
            if ns
                tmpM = _unvech(D2P[:, jcount])
                D2Tj = reshape(D2T[:, jcount], mm, mm)
                tmpM = _sqT(_sq(T, tmpM), T) + _sqT(_sq(DT[ii], DP[j]), T) + _sqT(_sq(T, DP[j]), DT[ii]) +
                       _sqT(_sq(DT[j], DP[ii]), T) + _sqT(_sq(T, DP[ii]), DT[j]) +
                       _sqT(_sq(DT[j], P), DT[ii]) + _sqT(_sq(DT[ii], P), DT[j]) +
                       _sqT(_sq(D2Tj, P), T) + _sqT(_sq(T, P), D2Tj) + _unvech(D2Om[:, jcount])
                D2Pn[:, jcount] = _vech(tmpM)
            end
        end
        if ns
            DP1 = [_sqT(_sq(T, DP[j]), T) + _sqT(_sq(DT[j], P), T) + _sqT(_sq(T, P), DT[j]) for j in 1:k]
            DP = [DP1[j] + DOm[j] for j in 1:k]
            D2P = D2Pn
        end
        Da = Da1
        D2a = D2an
        nothing
    end
    while notsteady && t <= smpl
        P = (P + P') / 2
        for (n, i) in enumerate(data_index === nothing ? (1:pp) : data_index[t])      # n: position among the observations of the period
            zr, pe, PZ, Fi = obs(P, i, t)
            if Fi > kalman_tol
                Ki = PZ / Fi
                t >= no_more_missing && (K[:, n] = Ki)
                DLt, Ht = dlik!(n, i, zr, pe, Ki, PZ, Fi, true)
                if t > presample
                    DLIK = DLIK + DLt
                    Hess = Hess + Ht
                end
                a = a + Ki .* pe
                P = P - PZ * Ki'
                P = (P + P') / 2
            elseif Fi < 0
                return false, DLIK, Hess
            end
        end
        dstate!(true)
        a = _sq(T, a)
        P = _sqT(_sq(T, P), T) + QQ
        if t >= no_more_missing
            Kv = vec(K)
            notsteady = _omaxabs(Kv - oldK) > riccati_tol
            oldK = copy(Kv)                # K is filled in place: keep a copy
        end
        t += 1
    end
    DLIK = DLIK / 2
    Hess = -Hess / 2
    if t <= smpl
        DL2 = zeros(k); H2 = zeros(k, k)
        while t <= smpl
            PP = P
            for i in 1:pp
                zr, pe, PPZ, Fi = obs(PP, i, t)
                if Fi > kalman_tol
                    Ki = PPZ / Fi
                    a = a + Ki .* pe
                    PP = PP - PPZ * Ki'
                    DLt, Ht = dlik!(i, i, zr, pe, Ki, PPZ, Fi, false)
                    if t > presample || dynare_bug("ad-presample-score", ss_bug)
                        DL2 = DL2 + DLt
                        H2 = H2 + Ht
                    end
                end
            end
            dstate!(false)
            a = _sq(T, a)
            t += 1
        end
        DLIK = DLIK + DL2 / 2
        Hess = Hess + (-H2 / 2)
    end
    true, DLIK, Hess
end

"""
    analytic_hessian_full(est, theta) -> Matrix

The Hessian of the objective at `theta` as `dsge_likelihood.m` returns it with `analytic_Hessian = 'full'` (what
dynare_estimation_1.m takes after the optimiser with `analytic_derivation`): the second derivatives of the solution
(get_perturbation_params_derivs's d2flag part), of the initial covariance (compute_analytic_derivation_info) and of the filter
(computeD2Kalman / univariate_computeDLIK), minus the second derivatives of the log prior. The objective must be defined at `theta`.
"""
function analytic_hessian_full(est::Estimation, theta::AbstractVector; o::_ADOps=_ad_ops())
    _ad_check_options(est)
    r = _dsge_likelihood(est, theta)
    r[2] == 0 || throw(AnalyticDerivationError("the objective is not defined at the mode (info $(r[2])): no analytic Hessian"))
    opts = est.options
    theta = Vector{Float64}(theta)
    Q, Hm = covariances(est, theta)
    ys, G, Hs, params = solve(est, theta)
    r_ = est.restrict
    T, R, z = G[r_, r_], Hs[r_, :], est.mf
    m = est.model
    order_var, state_var, _ = dr_ordering(m.lead_lag_incidence)
    ghx = G[order_var, state_var]
    ghu = Hs[order_var, :]
    Y = permutedims(est.data) .- ys[est.obs_decl]
    trend = _trend(est, params, est.nobs)                       # of no estimated parameter (`_ad_check_options`): no part in the score
    trend === nothing || (Y = Y .- trend)
    QQ = o.oct ? omtimes(omtimes(R, Q), R; tb=true) : R * Q * R'
    mm = size(T, 1); pp = length(z)
    lik_init = Int(opts["lik_init"])
    _est_flag(get(opts, "lyapunov_fp", false)) && throw(AnalyticDerivationError("analytic_derivation with lyapunov=fixed_point is not supported"))
    P0 = if lik_init == 1
        lyapunov_solver(T, R, Q, QQ; db=opts["lyapunov_db"], srs=opts["lyapunov_srs"], doubling_tol=opts["lyapunov_doubling_tol"],
                        qz_criterium=opts["qz_criterium"], lyapunov_complex_threshold=opts["lyapunov_complex_threshold"], oct=o.oct)
    else
        P = opts["Harvey_scale_factor"] * Matrix{Float64}(I, mm, mm)
        opts["Harvey_scale_factor"] == 0 ? T * P * T' + QQ : P
    end
    bug = _ad_bug(est)
    D = _ad_derivative_info(est, theta, ys, params, ghx, ghu, T, P0, Q, Hm; o=o, bug=bug)
    g = est.groups
    C = copy(est.corr0)
    for (i, (_, (k1, k2), _)) in enumerate(g.cx)
        C[k1, k2] = C[k2, k1] = theta[length(g.vx)+length(g.vn)+i]
    end
    PD2 = _ad_perturbation_params_derivs2(m, ys, params, ghx, ghu, Q, C, Int[kk for (_, kk, _) in g.p], Int[kk for (_, kk, _) in g.vx],
                                          Tuple{Int,Int}[(Int(pr[1]), Int(pr[2])) for (_, pr, _) in g.cx], D.derivs; o=o,
                                          fixed_cov=_ad_fixed_cov(est, bug))
    D2 = _ad_derivative_info2(est, D, PD2, T, P0, Hm; o=o)
    k = D.k
    pre = Int(opts["presample"])
    kt, rt = opts["kalman_tol"], opts["riccati_tol"]
    a = zeros(mm)
    if startswith(est.last_filter, "multivariate")
        ok, _, Hess = _ad_multivariate_filter_full(Y, a, P0, T, QQ, Hm, z, D, D2; kalman_tol=kt, riccati_tol=rt, presample=pre,
                                                   rescale=_est_flag(opts["rescale_prediction_error_covariance"]), ss_bug=bug)
        ok || throw(AnalyticDerivationError("the multivariate filter found a singular forecast-error covariance during the Hessian"))
    else
        correlated = !all(abs.(Hm - Diagonal(diag(Hm))) .< 1e-14)
        if !isempty(g.cn) && !correlated && !dynare_bug("ad-univariate-correlation", bug)
            correlated = true
        end
        if !correlated
            DHu = zeros(pp, k); D2Hu = zeros(pp, k, k)
            for j in 1:k, i in 1:pp
                DHu[i, j] = D.DH[j][i, i]
            end
            for i in 1:pp
                D2Hu[i, :, :] = D2.D2H[i, i, :, :]
            end
            ok, _, Hess = _ad_univariate_filter_full(Y, a, P0, T, QQ, diag(Hm), z, nothing, D, DHu, D2, D2Hu; kalman_tol=kt,
                                                     riccati_tol=rt, presample=pre, ss_bug=bug, data_index=est.data_index, no_more_missing=est.no_more_missing)
        else
            Z, Te, Qe, Re, Pe, _ = _expand_for_univariate(T, R, Q, P0, nothing, _measurement_matrix(est, mm), Hm)
            QQe = o.oct ? omtimes(omtimes(Re, Qe), Re; tb=true) : Re * Qe * Re'
            n2 = mm + pp
            pad(M, B) = (X = zeros(n2, n2); X[1:mm, 1:mm] = M; X[mm+1:end, mm+1:end] = B; X)
            Du = (k=k, DT=[pad(D.DT[j], zeros(pp, pp)) for j in 1:k], DYss=vcat(D.DYss, zeros(pp, k)),
                  DOm=[pad(D.DOm[j], D.DH[j]) for j in 1:k], DP=[pad(D.DP[j], D.DH[j]) for j in 1:k])
            ncols = size(D2.D2T, 2)
            aug = vec([(c - 1) * n2 + r for r in 1:mm, c in 1:mm])
            D2Ta = zeros(n2 * n2, ncols); D2Ta[aug, :] = D2.D2T
            D2Ya = zeros(n2, k, k); D2Ya[1:mm, :, :] = D2.D2Yss
            vp = _unvech(collect(1.0:n2*(n2+1)÷2))
            orig = round.(Int, _vech(vp[1:mm, 1:mm])); hv = round.(Int, _vech(vp[mm+1:end, mm+1:end]))
            D2Oa = zeros(n2 * (n2 + 1) ÷ 2, ncols); D2Oa[orig, :] = D2.D2Om
            D2Pa = zeros(n2 * (n2 + 1) ÷ 2, ncols); D2Pa[orig, :] = D2.D2P
            jc = 0
            for ii in 1:k, jj in 1:ii
                jc += 1
                Hij = D2.D2H[:, :, jj, ii]
                if any(!iszero, Hij)
                    D2Oa[hv, jc] = _vech(Hij); D2Pa[hv, jc] = _vech(Hij)
                end
            end
            D2u = (D2T=D2Ta, D2Yss=D2Ya, D2Om=D2Oa, D2P=D2Pa)
            ok, _, Hess = _ad_univariate_filter_full(Y, zeros(n2), Pe, Te, QQe, zeros(pp), z, Z, Du, zeros(pp, k), D2u, zeros(pp, k, k);
                                                     kalman_tol=kt, riccati_tol=rt, presample=pre, ss_bug=bug, data_index=est.data_index,
                                                     no_more_missing=est.no_more_missing)
        end
        ok || throw(AnalyticDerivationError("the univariate filter found a negative forecast-error variance during the Hessian"))
    end
    Hess = -Hess
    _, d2lnprior = _ad_dlogprior(est.prior, theta; second=true)
    Hess - Matrix(Diagonal(d2lnprior))
end

# ------------------------------------------------------------------------------------------ fmincon (optim 1.6.2), lm_feasible backend
# Dynare's mode_compute = 1 under Octave with analytic_derivation: dynare_minimize_objective.m replaces the options by
# optimset('GradObj','on','TolX',1e-7) (then optim_opt), so fmincon (optim package 1.6.2) runs its default backend
# __lm_feasible__ (Levenberg-Marquardt / BFGS with Bard's pivoting for the active bound constraints, TolFun 1e-6, MaxIter 20)
# with the analytic gradient. Ported from fmincon.m, private/__lm_feasible__.m, cpiv_bard.m and gjp.m (Copyright (C) 2009-2018
# Olaf Till and others, GPL-3.0-or-later) for bound constraints only; Octave's operations in Octave mode.

"`gjp.m`: Gauss-Jordan pivot of `m` on element (k, l)."
function _gjp(m::Matrix{Float64}, k::Int, l::Int=k)
    m = copy(m)
    p = m[k, l]
    p == 0 && throw(EstimationError("fmincon (cpiv_bard): pivot is zero"))
    cols = [j for j in axes(m, 2) if j != l]
    rows = [i for i in axes(m, 1) if i != k]
    m[k, cols] = m[k, cols] ./ p
    m[rows, cols] = m[rows, cols] - m[rows, l] * m[k, cols]'          # outer product: single products
    m[rows, l] = -m[rows, l] ./ p
    m[k, l] = 1 / p
    m
end

"`cpiv_bard.m` (`incl` a logical vector): returns (lb, idx, ridx, m)."
function _cpiv_bard(v::Vector{Float64}, m::Matrix{Float64}, incl::AbstractVector{Bool})
    n = length(v)
    inc = findall(incl)
    nincl = setdiff(1:n, inc)
    sgn = ones(n)
    if length(inc) == n
        sgn = -sgn
        m = _ad_inv_lm(m)
        m = hcat(m, _sq(m, v))
    else
        m = hcat(m, v)
        for id in inc
            sgn[id] = -sgn[id]
            m = _gjp(m, id)
        end
    end
    nz = eps()
    nl = 100 * n
    ready = isempty(nincl)
    while !ready && nl > 0
        vals = sgn[nincl] .* m[nincl, end]
        vm, idm = findmin(vals)
        if vm >= -nz
            ready = true
        else
            idm = nincl[idm]
            sgn[idm] = -sgn[idm]
            m = _gjp(m, idm)
            nl -= 1
        end
    end
    ready || throw(EstimationError("fmincon (cpiv_bard): not successful"))
    idx = sgn .< 0
    lb = -m[idx, end]
    ridx = .!idx .& (abs.(m[:, end]) .<= nz)
    lb, idx, ridx, m
end
_ad_inv_lm(m) = octave_exact() ? oinv(Matrix{Float64}(m)) : inv(Matrix{Float64}(m))

"Octave's `[V, L] = eig (M)` of a real matrix, real parts: dsyev for an exactly symmetric M, else dgeevx with balancing."
function _oeig_real(M::Matrix{Float64}; force::Bool=false)
    n = size(M, 1)
    if !(force || octave_exact()) || !ref_available()
        F = issymmetric(M) ? eigen(Symmetric(M)) : eigen(M)
        return real.(F.values), real.(F.vectors)
    end
    if M == M'
        A = copy(M); w = zeros(n); info = Ref{Int32}(0); wq = zeros(1)
        ccall(_rsym(:dsyev_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
              UInt8('V'), UInt8('U'), n, A, n, w, wq, -1, info, 1, 1)
        lw = max(1, Int(wq[1]))
        ccall(_rsym(:dsyev_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
              UInt8('V'), UInt8('U'), n, A, n, w, zeros(lw), lw, info, 1, 1)
        info[] == 0 || throw(EstimationError("fmincon: eig failed"))
        return w, A
    end
    A = copy(M); wr = zeros(n); wi = zeros(n); vl = zeros(1, 1); vr = zeros(n, n)
    ilo = Ref{Int32}(0); ihi = Ref{Int32}(0); scale = zeros(n); abnrm = Ref(0.0); rce = zeros(n); rcv = zeros(n)
    iwork = zeros(Int32, max(1, 2n - 2)); info = Ref{Int32}(0); wq = zeros(1)
    dgeevx(work, lw) = ccall(_rsym(:dgeevx_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, _BI, Ptr{Float64}, _BI, Ptr{Float64},
                                                      Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32}, Ptr{Float64},
                                                      Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}, Ptr{Int32},
                                                      Csize_t, Csize_t, Csize_t, Csize_t),
                             UInt8('B'), UInt8('N'), UInt8('V'), UInt8('N'), n, A, n, wr, wi, vl, 1, vr, n, ilo, ihi,
                             scale, abnrm, rce, rcv, work, lw, iwork, info, 1, 1, 1, 1)
    dgeevx(wq, -1)
    lw = max(1, Int(wq[1]))
    dgeevx(zeros(lw), lw)
    info[] == 0 || throw(EstimationError("fmincon: eig failed"))
    V = copy(vr)
    j = 1
    while j <= n                       # a complex pair: v_j = vr(:,j) + i vr(:,j+1), v_{j+1} its conjugate; real parts
        if wi[j] != 0 && j < n
            V[:, j+1] = vr[:, j]
            j += 2
        else
            j += 1
        end
    end
    wr, V
end

"""
    fmincon_lm_feasible(f, g, x0, lb, ub; ftol=1e-6, maxiter=20) -> (p, objf, cvg, niter, nobjf)

The optim package's `fmincon(f, x0, [], [], [], [], lb, ub, [], optimset('GradObj','on', ...))` with its default backend
`__lm_feasible__` (bound constraints only, the bounds' finite entries as linear constraints, lower first). `f(p)` the objective,
`g(p)` its gradient.
"""
function fmincon_lm_feasible(f, g, x0::AbstractVector, lbound::AbstractVector, ubound::AbstractVector; ftol::Real=1e-6, maxiter=nothing)
    oct = octave_exact()
    mul(A, B) = oct ? _sq(Matrix{Float64}(A), B) : A * B
    pin = Vector{Float64}(x0)
    n = length(pin)
    lbound = Vector{Float64}(lbound); ubound = Vector{Float64}(ubound)
    any(lbound .> ubound) && throw(EstimationError("fmincon: some lower bounds larger than upper bounds"))
    lidx = findall(!=(-Inf), lbound); uidx = findall(!=(Inf), ubound)
    E = Matrix{Float64}(I, n, n)
    mc = hcat(E[:, lidx], -E[:, uidx])                    # mc' * p + vc >= 0
    vc = vcat(-lbound[lidx], ubound[uidx])
    n_lcstr = length(vc)
    eq_idx = falses(n_lcstr)
    niter = maxiter === nothing ? 20 : Int(maxiter)
    any((pin .< lbound) .| (pin .> ubound)) && throw(EstimationError("fmincon: Initial parameters violate constraints."))
    fixed = lbound .== ubound
    all(fixed) && throw(EstimationError("fmincon: no free parameters"))
    nz = 200 * eps()
    small = sqrt(eps())
    p = copy(pin); pbest = copy(pin)
    vf = fbest = Float64(f(pin))
    it = 0; nobjf = 1; done = false
    ll = 1.0
    ltab = [0.1, 1, 1e2, 1e4, 1e6]
    chgprev = fill(Inf, n)
    df = Float64[]
    c_act = falses(n_lcstr)
    A = Matrix{Float64}(I, n, n); bfgsA = copy(A)
    chg = zeros(n); lb = Float64[]; bidx = falses(0)
    cvg = 0
    skipped = false
    vf_chg = NaN
    dca = zeros(n, 0); dcat = zeros(0, n); a_eq_idx = falses(0)
    l = ll
    while !done
        it += 1
        old_df = df
        df = Vector{Float64}(vec(g(p)))
        v_cstr = n_lcstr > 0 ? (oct ? _sqvt(p, mc) : mc' * p) + vc : Float64[]
        old_c_act = c_act; old_dca = dca
        c_act = (v_cstr .< nz) .| eq_idx
        if any(c_act)
            dcat = Matrix(mc[:, c_act]'); dcat[:, fixed] .= 0
            dca = Matrix(dcat')
            a_eq_idx = eq_idx[c_act]
        else
            dca = zeros(n, 0)
        end
        if it > 1 && any(!=(0), chg)
            y = df - old_df                                   # dch = 0: linear constraints have constant derivatives
            sAs = oct ? _sqdot(_sqvt(chg, bfgsA), chg) : dot(chg, bfgsA * chg)
            cy = oct ? _sqdot(chg, y) : dot(chg, y)
            if cy >= 0.2 * sAs
                th = 1.0
            else
                nom1 = 0.8 * sAs
                den1 = sAs - cy
                abs(den1) < nom1 * small && (cvg = -4; break)
                th = nom1 / den1
            end
            Ac = mul(bfgsA, chg)
            r = th .* y .+ (1 - th) .* Ac
            nom2 = r * r'; nom3 = Ac * Ac'
            den2 = oct ? _sqdot(chg, r) : dot(chg, r)
            (all(abs(den2) .< nom2 .* small) || all(abs(sAs) .< nom3 .* small)) && (cvg = -4; break)
            bfgsA = bfgsA + (nom2 ./ den2 - nom3 ./ sAs)
            it > 2 && (A = bfgsA)
        end
        Binv = diag(A)
        zi = Binv .== 0
        Binv[.!zi] = 1 ./ sqrt.(abs.(Binv[.!zi]))
        Binv[zi] .= 1
        M = (Binv .* A) .* Binv'                              # diag * A * diag: one product per element, left to right
        L, V = _oeig_real(Matrix{Float64}(M))
        nminL = -minimum(L) * 1.1 / ltab[1]
        G = Binv .* V
        fgoal = vf - (abs(vf) + sqrt(eps())) * ftol
        for lt in ltab
            ll = max(ll, nminL)
            l = max(1e-7, ll * lt)
            R = mul(G .* (1 ./ (L .+ l))', Matrix(G'))
            if any(c_act)
                tp = mul(dcat, R)
                lb, bidx, ridx, _ = _cpiv_bard(-mul(tp, df), mul(tp, dca), a_eq_idx)
                chg = mul(R, mul(dca[:, bidx], lb) - df)
                c_inact = .!c_act
            else
                chg = mul(-R, df)
                lb = Float64[]; bidx = falses(0)
                c_inact = trues(n_lcstr)
            end
            k = 1.0
            mcit = Matrix(mc[:, c_inact]'); vci = vc[c_inact]
            hstep = size(mcit, 1) > 0 ? mul(mcit, chg) : Float64[]
            idx = hstep .< 0
            if any(idx)
                k = min(1.0, minimum(-(vci[idx] + mul(mcit[idx, :], p)) ./ hstep[idx]))
            end
            chg = k .* chg
            aprec = zeros(n)                                  # fract_prec 0: aprec = 0 .* (abs(pbest) + 0)
            if any(abs.(chg) .> 0.1 .* aprec)
                skipped = false
                p_chg = p + chg
                li = p_chg .< lbound; ui = p_chg .> ubound
                p_chg[li] = lbound[li]; p_chg[ui] = ubound[ui]
                chg[li] = p_chg[li] - p[li]; chg[ui] = p_chg[ui] - p[ui]
                vf_chg = Float64(f(p_chg))
                nobjf += 1
                vf_chg < fbest && (pbest = p_chg; fbest = vf_chg)
                if vf_chg < fgoal
                    p = p_chg; vf = vf_chg
                    break
                end
            else
                skipped = true
                break
            end
        end
        ll = l
        aprec = zeros(n)
        if skipped
            cvg = 2; done = true
        elseif vf_chg >= fgoal
            cvg = 3; done = true
        elseif all(abs.(chg) .<= aprec) && all(abs.(chgprev) .<= aprec)
            cvg = 2; done = true
        elseif it == niter
            cvg = 0; done = true
        else
            chgprev = chg
        end
    end
    pbest, fbest, cvg, it, nobjf
end
