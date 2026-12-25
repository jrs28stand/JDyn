# Octave mode (`octave_exact()`, src/reflapack.jl): the pieces of Dynare 7.2's dsge_likelihood that are ported statement for statement
# with Octave's operators, so that the likelihood is Dynare's under Octave 8.4 bit for bit (given the same model functions; see
# _octave_model_functions in src/model.jl).
#   solve_linear_re_octave   stochastic_solver/dyn_first_order_solver.m (QZ branch, Dynare's mjdgges) and the purely backward branch
#                            of stochastic_solvers.m
#   lyapunov_symm_octave     matrix_solver/lyapunov_symm.m (method 0)
#   kalman_filter_octave     kalman/likelihood/kalman_filter.m + kalman_filter_ss.m (no missing observations, Zflag = 0)
# Follows pydyn's perturbation.solve_first_order_octave and kalman.lyapunov_symm_octave (GPL-3.0-or-later).

const _OCT_STRUCT = Dict{Any,Any}()

"The index sets of dyn_first_order_solver.m (its persistent variables) for a lead/lag incidence (n x 3: lag, current, lead)."
function _octave_structure(lli::AbstractMatrix{<:Integer}, k::Int)
    key = (Matrix{Int}(lli), k)
    st = get(_OCT_STRUCT, key, nothing)
    st === nothing || return st
    n = size(lli, 1)
    lag = lli[:, 1] .> 0; cur = lli[:, 2] .> 0; lead = lli[:, 3] .> 0
    idx = collect(1:n)
    static, pred, both, fwrd = idx[.!lag .& .!lead], idx[lag .& .!lead], idx[lag .& lead], idx[.!lag .& lead]
    ov = vcat(static, pred, both, fwrd)
    ns, npred, nboth, nfwrd = length(static), length(pred), length(both), length(fwrd)
    nspred, nsfwrd, ndyn = npred + nboth, nboth + nfwrd, n - ns
    nd = npred + nfwrd + 2nboth
    cur_ov = cur[ov]
    cols_b = findall(cur_ov)
    n_current = length(cols_b)
    index_s = nspred .+ (1:ns)
    npred0 = count(cur[pred])
    index_0m = nspred + ns .+ (1:npred0)
    nfwrd0 = count(cur[sort(vcat(both, fwrd))])
    index_0p = nspred + ns + npred0 .+ (1:nfwrd0)
    index_m = collect(1:nspred)
    index_p = nspred + n_current .+ (1:nsfwrd)
    index_c = nspred .+ (1:n_current)
    row_indx = ns .+ (1:ndyn)
    index_d = vcat(index_0m, index_p)
    index_d1 = vcat(findall(cur_ov[ns+1:ns+npred]), nspred .+ (1:nsfwrd))
    index_d2 = npred .+ (1:nboth)
    index_e = vcat(index_m, index_0p)
    index_e1 = vcat(1:nspred, nspred .+ findall(cur_ov[ns+npred+1:ns+npred+nsfwrd]))
    index_e2 = nspred .+ (1:nboth)
    innov = nspred + n_current + nsfwrd .+ (1:k)
    st = (ov=ov, ns=ns, npred=npred, nboth=nboth, nfwrd=nfwrd, nspred=nspred, nsfwrd=nsfwrd, ndyn=ndyn, nd=nd, cols_b=cols_b,
          n_current=n_current, index_0m=collect(index_0m), index_0p=collect(index_0p), index_s=collect(index_s), index_m=index_m, index_p=collect(index_p), index_c=collect(index_c), innov=collect(innov),
          jcols=(ov[ns+1:ns+nspred], ov[cols_b], ov[ns+npred+1:end]), row_indx=collect(row_indx), index_d=index_d, index_d1=index_d1,
          index_d2=collect(index_d2), index_e=index_e, index_e1=collect(index_e1), index_e2=collect(index_e2))
    length(_OCT_STRUCT) > 64 && empty!(_OCT_STRUCT)
    _OCT_STRUCT[key] = st
end

"""
    solve_linear_re_octave(fm, f0, fp, fu, lli; qz_criterium, qz_zero_threshold) -> (G, H, eig, extra)

`dyn_first_order_solver.m` statement for statement with Octave's operators (same outputs as `solve_linear_re`).
"""
function solve_linear_re_octave(fm, f0, fp, fu, lli::AbstractMatrix{<:Integer}; qz_criterium=QZ_CRITERIUM, qz_zero_threshold=QZ_ZERO_THRESHOLD)
    n, k = size(f0, 1), size(fu, 2)
    S = _octave_structure(lli, k)
    ov, ns, npred, nboth, nfwrd = S.ov, S.ns, S.npred, S.nboth, S.nfwrd
    nspred, nsfwrd, ndyn, nd = S.nspred, S.nsfwrd, S.ndyn, S.nd
    sv = ov[ns+1:ns+nspred]
    G = zeros(n, n); H = zeros(n, k)
    if !any(lli[:, 3] .> 0)
        # stochastic_solvers.m, purely backward model at order 1: ghx = -b \ g1(:, states), ghu = -b \ g1(:, shocks)
        b = Matrix{Float64}(f0[:, ov[S.cols_b]])
        Gs = nspred > 0 ? omldivide(-b, Matrix{Float64}(fm[:, sv])) : zeros(n, 0)
        Hs = k > 0 ? omldivide(-b, Matrix{Float64}(fu)) : zeros(n, 0)
        G[ov, sv] = Gs; H[ov, :] = Hs
        A = nspred > 0 ? Gs[ns+1:ns+nspred, :] : zeros(0, 0)
        eig = ComplexF64.(isempty(A) ? ComplexF64[] : eigvals(A))
        edim = count(abs.(eig) .> qz_criterium)
        if edim > 0
            temp = sort(abs.(eig))[nd-edim+1:nd] .- 1 .- qz_criterium
            throw(BlanchardKahnError("Blanchard-Kahn conditions not satisfied: $edim explosive roots in a purely backward model", sum(abs2, temp), eig))
        end
        return G, H, eig, (gx=zeros(0, nspred), hx=A, sdim=nd - edim, edim=edim, nd=nd, full_rank=true, backward=true)
    end
    c1, c2, c3 = S.jcols
    jac = hcat(fm[:, c1], f0[:, c2], fp[:, c3], fu)
    all(isfinite, jac) || throw(BlanchardKahnError("the Jacobian of the dynamic model contains NaN or Inf"))
    Q = nothing
    if ns > 0
        Q = oqr_q(jac[:, S.index_s])
        aa = omtimes(Q, jac; ta=true)
    else
        aa = jac
    end
    A = aa[:, S.index_m]
    B = zeros(n, n); B[:, S.cols_b] = aa[:, S.index_c]
    C = aa[:, S.index_p]
    D = zeros(nd, nd); E = zeros(nd, nd)
    D[1:ndyn, S.index_d1] = aa[S.row_indx, S.index_d]
    for r in 1:nboth; D[ndyn+r, S.index_d2[r]] = 1.0; end
    E[1:ndyn, S.index_e1] = -aa[S.row_indx, S.index_e]
    for r in 1:nboth; E[ndyn+r, S.index_e2[r]] = 1.0; end
    if nd > 0
        ss, tt, w, sdim, eig, info1 = omjdgges(E, D, Float64(qz_criterium), Float64(qz_zero_threshold))
        if info1 != 0
            info1 == -30 && throw(BlanchardKahnError("one of the generalised eigenvalues is close to 0/0 (the model has a singularity: Dynare's error 7)"))
            throw(BlanchardKahnError("generalised Schur decomposition failed (LAPACK dgges info=$info1, n=$nd)"))
        end
    else
        ss = tt = w = zeros(0, 0); sdim = 0; eig = ComplexF64[]
    end
    nba = nd - sdim
    if nba != nsfwrd
        kind = nba < nsfwrd ? "indeterminacy" : "no stable solution"
        temp = sort(abs.(eig))
        temp = (nba > nsfwrd ? temp[nd-nba+1:nd-nsfwrd] : temp[nd-nsfwrd+1:nd-nba]) .- 1 .- qz_criterium
        pen = isempty(temp) ? 0.0 : omtimes(reshape(temp, 1, :), reshape(temp, :, 1))[1]
        throw(BlanchardKahnError("Blanchard-Kahn conditions not satisfied ($kind): $nba unstable roots for $nsfwrd forward-looking variables", pen, eig))
    end
    st = 1:nspred; ex = nspred+1:nd
    Z = permutedims(w)
    Z11, Z21, Z22 = Z[st, st], Z[ex, st], Z[ex, ex]
    full_rank = true
    if nsfwrd > 0
        minus_gx = omldivide(Z22, Z21)
        rc = orcond(Z22)
        rc < 1e-9 && throw(BlanchardKahnError("rank condition not satisfied", rc > 0 ? -_mlog(rc) : Inf, ComplexF64.(eig)))
        gx = -minus_gx
    else
        gx = zeros(0, nspred)
    end
    if nspred > 0
        hx1 = permutedims(omldivide_upper_trans(tt[st, st], Z11))
        hx2 = permutedims(omldivide(Z11, permutedims(ss[st, st])))
        hx = omtimes(hx1, hx2)
    else
        hx = zeros(0, 0)
    end
    ghx = vcat(hx, gx[nboth+1:end, :])
    if ns > 0
        temp = omtimes(omtimes(-C[1:ns, :], gx), hx)
        b10, b11 = B[1:ns, 1:ns], B[1:ns, ns+1:end]
        temp = temp - A[1:ns, :]
        temp = omldivide(b10, temp - omtimes(b11, ghx))
        ghx = vcat(temp, ghx)
    end
    A_ = hcat(B[:, 1:ns], omtimes(C, gx) + B[:, ns+1:ns+nspred], B[:, ns+nspred+1:end])
    if k > 0
        fu_ = ns > 0 ? omtimes(Q, jac[:, S.innov]; ta=true) : jac[:, S.innov]
        H[ov, :] = omldivide(-A_, fu_)
    end
    G[ov, sv] = ghx
    eigv = Vector{ComplexF64}(eig)
    G, H, eigv, (gx=Matrix{Float64}(gx), hx=Matrix{Float64}(hx), sdim=sdim, edim=length(eigv) - sdim, nd=nd, full_rank=full_rank, backward=false)
end

"""
    lyapunov_symm_octave(a, b; qz_criterium, lyapunov_complex_threshold) -> x

`lyapunov_symm.m` (method 0) with Octave's operators: x = a x a' + b for the stationary part (the unit roots, |eig| > 2 - qz_criterium,
are ordered first by ordschur and left out, as Dynare does).
"""
lyapunov_symm_octave(a::AbstractMatrix{Float64}, b::AbstractMatrix{Float64}; qz_criterium=1 + 1e-6, lyapunov_complex_threshold=1e-15) =
    first(lyapunov_symm_octave_xu(a, b; qz_criterium=qz_criterium, lyapunov_complex_threshold=lyapunov_complex_threshold))

"`[x, u] = lyapunov_symm(...)` (method 0) in Octave mode: `u` holds the Schur vectors of the unit roots (`U(:,1:k)`)."
function lyapunov_symm_octave_xu(a::AbstractMatrix{Float64}, b::AbstractMatrix{Float64}; qz_criterium=1 + 1e-6, lyapunov_complex_threshold=1e-15)
    size(a, 1) == 1 && return fill(b[1] / (1 - a[1] * a[1]), 1, 1), zeros(1, 0)
    U, T = oschur(a)
    e1 = abs.(oordeig(T)) .> 2 - qz_criterium
    k = count(e1)
    n = length(e1) - k
    if k > 0
        U, T = oordschur(U, T, e1)
        T = T[k+1:end, k+1:end]
    end
    U2 = U[:, k+1:end]
    B = omtimes(omtimes(U2, b; ta=true), U2)
    x = zeros(n, n)
    i = n
    ocol(v) = reshape(v, :, 1)
    while i >= 2
        if abs(T[i, i-1]) < lyapunov_complex_threshold
            if i == n
                c = zeros(n)
            else
                c = vec(omtimes(T[1:i, :], omtimes(x[:, i+1:end], ocol(T[i, i+1:end])))) +
                    vec(omtimes(T[i, i] .* T[1:i, i+1:end], ocol(x[i+1:end, i])))
            end
            q = Matrix{Float64}(I, i, i) - T[1:i, 1:i] .* T[i, i]
            x[1:i, i] = omldivide(q, B[1:i, i] + c[1:i])
            x[i, 1:i-1] = x[1:i-1, i]
            i -= 1
        else
            if i == n
                c = zeros(n); c1 = zeros(n)
            else
                c = vec(omtimes(T[1:i, :], omtimes(x[:, i+1:end], ocol(T[i, i+1:end])))) +
                    vec(omtimes(T[i, i] .* T[1:i, i+1:end], ocol(x[i+1:end, i]))) +
                    vec(omtimes(T[i, i-1] .* T[1:i, i+1:end], ocol(x[i+1:end, i-1])))
                c1 = vec(omtimes(T[1:i, :], omtimes(x[:, i+1:end], ocol(T[i-1, i+1:end])))) +
                     vec(omtimes(T[i-1, i-1] .* T[1:i, i+1:end], ocol(x[i+1:end, i-1]))) +
                     vec(omtimes(T[i-1, i] .* T[1:i, i+1:end], ocol(x[i+1:end, i])))
            end
            Ii = Matrix{Float64}(I, i, i)
            q = [Ii-T[1:i, 1:i].*T[i, i] -T[1:i, 1:i].*T[i, i-1]; -T[1:i, 1:i].*T[i-1, i] Ii-T[1:i, 1:i].*T[i-1, i-1]]
            z = omldivide(q, vcat(B[1:i, i] + c[1:i], B[1:i, i-1] + c1[1:i]))
            x[1:i, i] = z[1:i]
            x[1:i, i-1] = z[i+1:end]
            x[i, 1:i-1] = x[1:i-1, i]
            x[i-1, 1:i-2] = x[1:i-2, i-1]
            i -= 2
        end
    end
    if i == 1
        c = omtimes(reshape(T[1, :], 1, :), omtimes(x[:, 2:end], ocol(T[1, 2:end])))[1] +
            omtimes(T[1, 1] .* reshape(T[1, 2:end], 1, :), ocol(x[2:end, 1]))[1]
        x[1, 1] = (B[1, 1] + c) / (1 - T[1, 1] * T[1, 1])
    end
    omtimes(omtimes(U2, x), U2; tb=true), U[:, 1:k]
end

# ------------------------------------------------------------------------------------------ the model's .m functions
# The preprocessor's Julia output and its MATLAB output differ in their temporary terms (the MATLAB printer inlines more of them and
# writes a product of two products without parentheses, e.g. (y(16)*y(33)*y(32)*y(16)*y(33)*y(32)), which Octave evaluates left to
# right), so their values differ in the last bits. In Octave mode the MATLAB output is translated to Julia and replaces the
# dynamic and static residual and Jacobian functions, so that the model's derivatives are Dynare's under Octave bit for bit.
const _OCTAVE_M_FILES = ["dynamic_resid_tt.m", "dynamic_resid.m", "dynamic_g1_tt.m", "dynamic_g1.m",
                         "static_resid_tt.m", "static_resid.m", "static_g1_tt.m", "static_g1.m"]

"Preprocess `modfile` again with the default (MATLAB) output and keep its model .m files in <name>/model/octave_m (Octave mode)."
function _octave_m_prepare(exe, modfile, extra_args, jd)
    name = splitext(basename(modfile))[1]
    dest = joinpath(dirname(jd), "octave_m")
    rm(dest; recursive=true, force=true)
    tmp = mktempdir()
    try
        expanded = joinpath(tmp, name * ".mod")
        proc = run(pipeline(ignorestatus(Cmd(`$exe $(basename(modfile)) savemacro=$expanded onlymacro $extra_args`; dir=dirname(modfile)));
                            stdout=devnull, stderr=devnull))
        (proc.exitcode == 0 && isfile(expanded)) || return
        src = read(expanded, String)
        src = replace(src, r"\bmodel\s*\(([^()]*)\)" => m -> begin
            inner = join(filter(o -> strip(o) != "use_dll", split(match(r"\(([^()]*)\)", m).captures[1], ",")), ",")
            isempty(strip(inner)) ? "model" : "model($inner)"
        end)
        src = replace(src, r"(--\+\s*options:[^\n]*?)\buse_dll\b" => s"\1")
        write(expanded, src)
        proc = run(pipeline(ignorestatus(Cmd(`$exe $(name).mod nolog $(_args_after_macros(extra_args, modfile, tmp))`; dir=tmp)); stdout=devnull, stderr=devnull))
        proc.exitcode == 0 || return
        mkpath(dest)
        for f in vcat(_OCTAVE_M_FILES, ["steadystate.m", "set_auxiliary_variables.m", "static_params_derivs.m", "dynamic_params_derivs.m"])
            p = joinpath(tmp, "+" * name, f)
            isfile(p) && cp(p, joinpath(dest, f))
        end
    catch e
        @debug "Octave mode: no MATLAB model files" e
    finally
        rm(tmp; recursive=true, force=true)
    end
    nothing
end

const _OCTM_ALLOWED = Set(["exp", "log", "log10", "sqrt", "abs", "sign", "max", "min", "get_power_deriv", "erf", "erfc", "__mnormcdf", "__mnormpdf",
                     "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "expm1", "log1p", "cbrt"])

"Translate the assignment lines of one generated .m file (`T(k) = ...;`, `residual(k) = ...;`, `g1_v(k)=...;`) to Julia; nothing if unsure."
function _octm_lines(path)
    isfile(path) || return nothing
    out = String[]
    for line in eachline(path)
        mt = match(r"^\s*(T|residual|g1_v)\((\d+)\)\s*=\s*(.*);\s*$", line)
        lhs = mt === nothing ? nothing : "$(mt.captures[1])[$(mt.captures[2])]"
        if mt === nothing
            # other assignments: the preprocessor's temporaries for long expressions (paren32_tmp_var_k) become locals; the
            # bookkeeping of the generated functions is skipped; anything else (external functions: TEF_0 = f(...), ...) cannot
            # be translated and the model keeps the functions of the Julia output
            ma = match(r"^\s*([A-Za-z_]\w*)\s*=\s*(.*);\s*$", line)
            ma === nothing && continue
            nm = ma.captures[1]
            nm in ("T_order", "T", "residual", "g1_v", "g1") && continue
            occursin(r"^paren\d+_tmp_var_\d+$", nm) || return nothing
            mt = ma; lhs = nm
            rhs = ma.captures[2]
        else
            rhs = mt.captures[3]
        end
        rhs = replace(rhs, r"\b(y|x|params|T|steady_state)\((\d+)\)" => s"\1[\2]")
        rhs = replace(rhs, r"\bgetPowerDeriv\(" => "get_power_deriv(", r"\bnormcdf\(" => "__mnormcdf(", r"\bnormpdf\(" => "__mnormpdf(",
                      "~=" => "!=")
        occursin(r"[~'\"{}.]\^|\.\*|\./|~", rhs) && return nothing
        for f in eachmatch(r"\b([A-Za-z_]\w*)\s*\(", rhs)
            f.captures[1] in _OCTM_ALLOWED || return nothing
        end
        occursin(r"\b(y|x|params|T|steady_state)\(", rhs) && return nothing
        push!(out, "$lhs = $rhs")
    end
    out
end

"Julia source of the eight model functions from the MATLAB output in `dir`, or nothing."
function _octave_m_source(dir)
    isdir(dir) || return nothing
    L = Dict(f => _octm_lines(joinpath(dir, f)) for f in _OCTAVE_M_FILES)
    any(isnothing, values(L)) && return nothing
    body(ls) = "@inbounds begin\n" * join(ls, "\n") * "\nend\n"
    io = IOBuffer()
    println(io, "__mnormcdf(x, mu=0.0, sigma=1.0) = 0.5 * erfc(-((x - mu) / sigma) / sqrt(2.0))")
    println(io, "__mnormpdf(x, mu=0.0, sigma=1.0) = normpdf(mu, sigma, x)")
    println(io, "function SparseDynamicResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})\n",
            body(L["dynamic_resid_tt.m"]), "return nothing\nend")
    println(io, "function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})\n",
            body(L["dynamic_resid.m"]), "return nothing\nend")
    println(io, "function SparseDynamicG1TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})\n",
            "SparseDynamicResidTT!(T, y, x, params, steady_state)\n", body(L["dynamic_g1_tt.m"]), "return nothing\nend")
    println(io, "function SparseDynamicG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})\n",
            body(L["dynamic_g1.m"]), "return nothing\nend")
    println(io, "function SparseStaticResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})\n",
            body(L["static_resid_tt.m"]), "return nothing\nend")
    println(io, "function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})\n",
            body(L["static_resid.m"]), "return nothing\nend")
    println(io, "function SparseStaticG1TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})\n",
            "SparseStaticResidTT!(T, y, x, params)\n", body(L["static_g1_tt.m"]), "return nothing\nend")
    println(io, "function SparseStaticG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})\n",
            body(L["static_g1.m"]), "return nothing\nend")
    String(take!(io))
end

# ------------------------------------------------------------------------------------------ complex values at Dynare's checkpoints (both modes)
# Where the steady state or the Jacobian is complex (a negative base with a fractional exponent, the log or square root of a negative number),
# Dynare under Octave goes on in complex arithmetic and rejects the point with a code and a penalty computed from the complex values
# (evaluate_steady_state_file.m: 19 with r'*r of the static residuals, 22, 23, 24; evaluate_steady_state.m: 21 with sum(imag(ys).^2), 22;
# stochastic_solvers.m: 10, 6 with sum(sum(imag(g1).^2)), 8; dsge_likelihood.m takes info(2) as the penalty). JDyn's ordinary evaluation stays
# real (NaN, no warning); at these checkpoints only (src/steady.jl `_dynare_ssm_steady`, src/perturbation.jl `first_order`) the model's MATLAB
# functions are evaluated again with `_OC` numbers, whose operations follow Octave 8.4 (xpow, libstdc++'s std::complex on GCC 13 with glibc's
# clog/cexp/cpow/csqrt, libgcc's __divdc3, narrowing to real when the imaginary part is zero). Solvers (steady-state search, perfect foresight)
# stay real; a block function (model(block)) that computes a complex number is refused (src/block_mfile.jl).
struct _OC <: Number
    re::Float64
    im::Float64
end
_ocn(re::Float64, im::Float64) = im == 0 ? re : _OC(re, im)          # Octave narrows a complex scalar with zero imaginary part
const _ONum = Union{Float64,_OC}
_ocre(x::Real) = Float64(x); _ocre(x::_OC) = x.re
_ocim(x::Real) = 0.0; _ocim(x::_OC) = x.im
_occ(x::_OC) = ComplexF64(x.re, x.im)
_occ(x::Float64) = ComplexF64(x, 0.0)
_ocfrom(z::ComplexF64) = _ocn(real(z), imag(z))

Base.:+(a::_OC, b::_OC) = _ocn(a.re + b.re, a.im + b.im)
Base.:+(a::_OC, b::Real) = _ocn(a.re + Float64(b), a.im)
Base.:+(a::Real, b::_OC) = _ocn(Float64(a) + b.re, b.im)
Base.:-(a::_OC) = _OC(-a.re, -a.im)
Base.:-(a::_OC, b::_OC) = _ocn(a.re - b.re, a.im - b.im)
Base.:-(a::_OC, b::Real) = _ocn(a.re - Float64(b), a.im)
Base.:-(a::Real, b::_OC) = _ocn(-b.re + Float64(a), -b.im)            # libstdc++: r = -y; r += x
Base.:*(a::_OC, b::_OC) = _ocn(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)   # __muldc3 for finite values
Base.:*(a::_OC, b::Real) = _ocn(a.re * Float64(b), a.im * Float64(b))
Base.:*(a::Real, b::_OC) = _ocn(b.re * Float64(a), b.im * Float64(a))
function _ocdivc(a::Float64, b::Float64, c::Float64, d::Float64)
    z = _ocdiv(a, b, c, d)
    _ocn(real(z), imag(z))
end
Base.:/(a::_OC, b::_OC) = _ocdivc(a.re, a.im, b.re, b.im)
Base.:/(a::_OC, b::Real) = _ocn(a.re / Float64(b), a.im / Float64(b))
Base.:/(a::Real, b::_OC) = _ocdivc(Float64(a), 0.0, b.re, b.im)
Base.abs(a::_OC) = ccall(:cabs, Float64, (ComplexF64,), _occ(a))
Base.isnan(a::_OC) = isnan(a.re) || isnan(a.im)
Base.isfinite(a::_OC) = isfinite(a.re) && isfinite(a.im)
Base.promote_rule(::Type{_OC}, ::Type{<:Real}) = _OC
Base.convert(::Type{_OC}, x::Real) = _OC(Float64(x), 0.0)
_occlog(z::ComplexF64) = ccall(:clog, ComplexF64, (ComplexF64,), z)
_occexp(z::ComplexF64) = ccall(:cexp, ComplexF64, (ComplexF64,), z)
_occpow(x::ComplexF64, y::ComplexF64) = ccall(:cpow, ComplexF64, (ComplexF64, ComplexF64), x, y)
_ocpolar(rho::Float64, theta::Float64) = _ocn(rho * ccall(:cos, Float64, (Float64,), theta), rho * ccall(:sin, Float64, (Float64,), theta))

"libstdc++'s pow(complex<double>, double)."
function _ocpow_cd(x::_ONum, y::Float64)
    (_ocim(x) == 0 && _ocre(x) > 0) && return _gpow(_ocre(x), y)
    t = _occlog(_occ(x))
    _ocpolar(_gexp(y * real(t)), y * imag(t))
end
"libstdc++'s pow(complex<double>, int) (repeated squaring; 1/... for a negative exponent)."
function _ocpow_ci(z::_OC, n::Int)
    u = UInt(abs(n))
    x = z
    y = isodd(u) ? x : _OC(1.0, 0.0)
    while (u >>= 1) != 0
        x = _OC(x.re * x.re - x.im * x.im, x.re * x.im + x.im * x.re)
        if isodd(u)
            y = y isa _OC ? _OC(y.re * x.re - y.im * x.im, y.re * x.im + y.im * x.re) : x
        end
    end
    n < 0 ? (1.0 / _ocn(y.re, y.im)) : _ocn(y.re, y.im)
end
"Octave's x^y of scalars (xpow): real^real (pow, or complex for a negative base and a fractional exponent), complex^real, ^complex."
function _ocpow(x::_ONum, y::_ONum)
    if x isa Float64 && y isa Float64
        (x < 0 && !isinteger(y)) || return _gpow(x, y)
        return _ocpow_cd(x, y)
    elseif x isa _OC && y isa Float64
        return isinteger(y) && abs(y) < 2^31 ? _ocpow_ci(x, Int(y)) : _ocpow_cd(x, y)
    elseif x isa Float64                                             # double ^ complex: libstdc++ pow(const T&, const complex<T>&)
        return x > 0 ? _ocpolar(_gpow(x, y.re), y.im * _glog(x)) : _ocfrom(_occpow(ComplexF64(x, 0.0), _occ(y)))
    end
    _ocfrom(_occpow(_occ(x), _occ(y)))
end
"Octave's log of a scalar: rc_log (log(-x) + i pi for x < 0), clog of a complex."
_oclog(x::Float64) = x < 0 ? _OC(_glog(-x), Float64(pi)) : _glog(x)
_oclog(x::_OC) = _ocfrom(_occlog(_occ(x)))
_ocexp(x::Float64) = _gexp(x)
_ocexp(x::_OC) = _ocfrom(_occexp(_occ(x)))
_ocsqrt(x::Float64) = x < 0 ? _OC(0.0, sqrt(-x)) : sqrt(x)
_ocsqrt(x::_OC) = _ocfrom(ccall(:csqrt, ComplexF64, (ComplexF64,), _occ(x)))

"Definitions of the evaluation module for complex values (the translated .m functions run there with `_OC` values)."
const _OC_DEFS = quote
    ^(x::Real, y::Real) = $(GlobalRef(@__MODULE__, :_ocpow))(Float64(x), Float64(y))
    ^(x, y) = $(GlobalRef(@__MODULE__, :_ocpow))(x isa Real ? Float64(x) : x, y isa Real ? Float64(y) : y)
    exp(x::Real) = $(GlobalRef(@__MODULE__, :_ocexp))(Float64(x))
    exp(x) = $(GlobalRef(@__MODULE__, :_ocexp))(x)
    log(x::Real) = $(GlobalRef(@__MODULE__, :_oclog))(Float64(x))
    log(x) = $(GlobalRef(@__MODULE__, :_oclog))(x)
    sqrt(x::Real) = $(GlobalRef(@__MODULE__, :_ocsqrt))(Float64(x))
    sqrt(x) = $(GlobalRef(@__MODULE__, :_ocsqrt))(x)
    function get_power_deriv(x, p, k)
        if abs(x) < 1e-12 && p >= 0 && k > p && abs(p - round(p)) < 1e-12
            return 0.0
        end
        dxp = x^(p - k)
        for i in 0:k-1
            dxp = dxp * (p - i)
        end
        dxp
    end
end

"Translate steadystate.m (assignments to ys_(k), params(k) and local variables only); nothing if it has anything else."
function _octm_steadystate_lines(path)
    isfile(path) || return nothing
    out = String[]
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, "%") || startswith(s, "function ") || s == "end" || s == "info = 0;") && continue
        mt = match(r"^(ys_|params)\((\d+)\)\s*=\s*(.*);$", s)
        lhs = nothing; rhs = nothing
        if mt !== nothing
            lhs = "$(mt.captures[1])[$(mt.captures[2])]"; rhs = mt.captures[3]
        else
            ml = match(r"^([A-Za-z]\w*)\s*=\s*(.*);$", s)
            ml === nothing && return nothing
            lhs = ml.captures[1]; rhs = ml.captures[2]
            lhs in ("ys_", "params", "exo_", "info") && return nothing
        end
        rhs = replace(rhs, r"\b(ys_|exo_|params)\((\d+)\)" => s"\1[\2]")
        occursin(r"[~'\"{}]|\.\^|\.\*|\./", rhs) && return nothing
        rhs = replace(rhs, r"\bgetPowerDeriv\(" => "get_power_deriv(", "~=" => "!=")
        for f in eachmatch(r"\b([A-Za-z_]\w*)\s*\(", rhs)
            f.captures[1] in _OCTM_ALLOWED || return nothing
        end
        push!(out, "$lhs = $rhs")
    end
    out
end

"""
The `_OC` evaluation module of a model in Octave mode (built once from <name>/model/octave_m): steady_state_c!(ys, exo, params),
set_aux_c!(y, x, params), static_resid_c(y, x, params), dynamic_g1_c(y, x, params, ss) (the nonzero values, in the order of the
sparse layout). nothing when a file is missing or not translatable.
"""
function _octave_complex_module(m::Model)
    get!(m.cache, :octave_complex_module) do
        dir = joinpath(dirname(m.json_dir), "octave_m")
        ss = _octm_steadystate_lines(joinpath(dir, "steadystate.m"))
        aux = _octm_aux_lines(joinpath(dir, "set_auxiliary_variables.m"))
        L = Dict(f => _octm_lines(joinpath(dir, f)) for f in _OCTAVE_M_FILES)
        (ss === nothing || aux === nothing || any(isnothing, values(L))) && return nothing
        g(ls) = join(ls, "\n")
        # the number of temporary terms (T[k]) the files use
        nT = 1
        for ls in values(L), l in ls, mt in eachmatch(r"\bT\[(\d+)\]", l)
            nT = max(nT, parse(Int, mt.captures[1]))
        end
        maxidx(ls, v) = maximum((parse(Int, mt.captures[1]) for l in ls for mt in eachmatch(Regex("^" * v * "\\[(\\d+)\\]"), l)); init=0)
        nres = maxidx(L["static_resid.m"], "residual"); ng1 = maxidx(L["dynamic_g1.m"], "g1_v")
        src = """
        function steady_state_c!(ys_, exo_, params)
        $(g(ss))
        return nothing
        end
        function set_aux_c!(y, x, params)
        $(g(aux))
        return nothing
        end
        function static_resid_c(y, x, params)
        T = Vector{Any}(fill(NaN, $nT)); residual = Vector{Any}(fill(NaN, $nres))
        $(g(L["static_resid_tt.m"]))
        $(g(L["static_resid.m"]))
        return residual
        end
        function dynamic_g1_c(y, x, params, steady_state)
        T = Vector{Any}(fill(NaN, $nT)); g1_v = Vector{Any}(fill(NaN, $ng1))
        $(g(L["dynamic_resid_tt.m"]))
        $(g(L["dynamic_g1_tt.m"]))
        $(g(L["dynamic_g1.m"]))
        return g1_v
        end
        """
        _model_cache_get!((:complex, _text_key([src]))) do          # the same model text: the functions compiled before
            mod = Module(gensym(:JDynOctC))
            Core.eval(mod, _OC_DEFS)
            try
                Base.include_string(_matlab_comparisons, mod, src, joinpath(dir, "complex.jl"))
                mod
            catch e
                @debug "Octave mode: complex evaluation module not built" e
                nothing
            end
        end
    end
end

"Translate set_auxiliary_variables.m (assignments `y(k)=...;`)."
function _octm_aux_lines(path)
    isfile(path) || return String[]
    out = String[]
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, "%") || startswith(s, "function ") || s == "end") && continue
        mt = match(r"^y\((\d+)\)\s*=\s*(.*);$", s)
        mt === nothing && return nothing
        rhs = replace(mt.captures[2], r"\b(y|x|params)\((\d+)\)" => s"\1[\2]")
        for f in eachmatch(r"\b([A-Za-z_]\w*)\s*\(", rhs)
            f.captures[1] in _OCTM_ALLOWED || return nothing
        end
        push!(out, "y[$(mt.captures[1])] = $rhs")
    end
    out
end

"""
    _ensure_octave_m(m) -> Bool

The model's MATLAB-output files (<name>/model/octave_m: the eight model functions, steadystate.m, set_auxiliary_variables.m, the parameter derivatives if any). Octave mode
makes them when the model is loaded; in the default mode they are made the first time a Dynare checkpoint needs Octave's complex
evaluation (one more run of the preprocessor, with the arguments of the first).
"""
function _ensure_octave_m(m::Model)
    dir = joinpath(dirname(m.json_dir), "octave_m")
    isdir(dir) && return true
    a = get(_PP_ARGS, m.json_dir, nothing)
    a === nothing && (a = get(_PP_ARGS, abspath(m.json_dir), nothing))
    a === nothing && return false
    try
        _octave_m_prepare(a[1], a[2], a[3], m.json_dir)
    catch e
        e isa InterruptException && rethrow()
        @debug "complex evaluation: no MATLAB model files" e
    end
    isdir(dir)
end

_ocvec(v) = Any[x isa Complex ? _ocn(Float64(real(x)), Float64(imag(x))) : Float64(x) for x in v]

"""
    _oc_call(m, fname, args...) -> result or nothing

A function of the model's complex evaluation module (Octave's scalar semantics, `_OC` values), or nothing when the module cannot be built
or the code calls something it does not evaluate in complex (a function of `_OCTM_ALLOWED` with a complex argument, an external
function): the caller then keeps its real verdict.
"""
function _oc_call(m::Model, fname::Symbol, args...)
    _ensure_octave_m(m) || return _OC_FAILED
    mod = _octave_complex_module(m)
    mod === nothing && return _OC_FAILED
    try
        return Base.invokelatest(Base.invokelatest(getfield, mod, fname), args...)
    catch e
        e isa InterruptException && rethrow()
        @debug "complex evaluation failed" fname e
        return _OC_FAILED
    end
end
const _OC_FAILED = :octave_complex_evaluation_failed

"steadystate.m (the steady_state_model block) and set_auxiliary_variables.m in complex: `(ys, params)` as `_OC`/Float64 values, or nothing."
function _oc_steady_state(m::Model, params::AbstractVector, x::AbstractVector, ys_init::AbstractVector)
    ys = _ocvec(ys_init); p = _ocvec(params); xx = _ocvec(x)
    _oc_call(m, :steady_state_c!, ys, xx, p) === _OC_FAILED && return nothing
    _oc_call(m, :set_aux_c!, ys, xx, p) === _OC_FAILED && return nothing
    ys, p
end

"static_resid.m in complex at `y` (real or complex values): the residuals as `_OC`/Float64 values, or nothing."
function _oc_static_resid(m::Model, y::AbstractVector, x::AbstractVector, params::AbstractVector)
    r = _oc_call(m, :static_resid_c, _ocvec(y), _ocvec(_xfull(m, x)), _ocvec(params))
    r === _OC_FAILED ? nothing : r
end

"dynamic_g1.m in complex at the steady state `ys`: the stored values (the order of the sparse layout, m.fns.g1_rows/g1_cols), or nothing."
function _oc_dynamic_g1(m::Model, ys::AbstractVector, params::AbstractVector)
    x = _xfull(m, exo_steady(m))
    y3 = vcat(ys, ys, ys)
    gv = _oc_call(m, :dynamic_g1_c, _ocvec(y3), _ocvec(x), _ocvec(params), _ocvec(ys))
    (gv === _OC_FAILED || length(gv) != length(m.fns.g1_rows)) && return nothing
    gv
end

"""
    _dynare_jacobian_check(m, ys, params, J) -> J

stochastic_solvers.m on a dynamic Jacobian that is not finite in real arithmetic (where Octave's is complex, JDyn's evaluation gives NaN):
the Jacobian as Octave computes it, then Dynare's tests in its order: Inf (info 10), complex with an imaginary part of at least 1e-15
(info 6, info(2) = sum(sum(imag(g1).^2)) over the sparse matrix, column by column), NaN (info 8). A complex Jacobian with smaller imaginary
parts is replaced by its real part, as Dynare does, and returned (dense, `dynamic_jac`'s layout). Without the complex evaluation: Dynare's
tests on the real values. Both modes.
"""
function _dynare_jacobian_check(m::Model, ys::AbstractVector, params::AbstractVector, J::AbstractMatrix)
    err(code, pen, what) = BlanchardKahnError("the Jacobian of the dynamic model $what (info $code)", Float64(pen), ComplexF64[], code)
    gv = _oc_dynamic_g1(m, ys, params)
    if gv === nothing
        any(isinf, J) && throw(err(10, NaN, "contains Inf"))
        throw(err(8, NaN, "contains NaN"))
    end
    any(v -> isinf(_ocre(v)) || isinf(_ocim(v)), gv) && throw(err(10, NaN, "contains Inf"))
    f = m.fns
    if any(v -> v isa _OC, gv)
        mxim = maximum(abs(_ocim(v)) for v in gv)
        if !(mxim < 1e-15)
            # sum(sum(imag(g1).^2)) of the sparse g1: column sums over the stored entries (column by column, rows ascending: the order of
            # the stored values), then the sum of the column sums
            cs = zeros(maximum(f.g1_cols; init=0))
            for k in eachindex(gv)
                im_ = _ocim(gv[k]); cs[f.g1_cols[k]] += im_ * im_
            end
            s = 0.0
            for c in cs
                s += c
            end
            throw(err(6, s, "is complex"))
        end
    end
    any(v -> isnan(_ocre(v)) || isnan(_ocim(v)), gv) && throw(err(8, NaN, "contains NaN"))
    Jr = zeros(size(J))
    for k in eachindex(gv)
        f.g1_cols[k] > size(Jr, 2) && continue
        Jr[f.g1_rows[k], f.g1_cols[k]] += _ocre(gv[k])
    end
    Jr
end

# ------------------------------------------------------------------------------------------ lyapunov_solver.m (db / srs)
"""
    disclyap_fast_octave(G, V, tol; max_iter=2000) -> (X, errorflag)

The doubling algorithm of Dynare's `disclyap_fast` MEX file (mex/sources/disclyap_fast/disclyap_fast.f08) with the reference BLAS the
file calls: `Ptmp = A0*P0` and `A1 = A0*A0` by dgemm, `P1 = P0 + Ptmp*A0'` by dgemm with beta = 1, `maxval(abs(P1-P0))` (NaN ignored,
as gfortran's maxval), the exit test `matd <= tol .or. iter == max_iter` after the first sweep, output `(P0+P0')/2`.
"""
function disclyap_fast_octave(G::AbstractMatrix{Float64}, V::AbstractMatrix{Float64}, tol::Real; max_iter::Int=2000)
    P0 = Matrix{Float64}(V); A0 = Matrix{Float64}(G)
    # buffers swapped each sweep (the same dgemm calls as `_rdgemm`/`_rdgemm_acc`, without their allocations)
    Ptmp = Matrix{Float64}(undef, size(A0, 1), size(P0, 2)); P1 = similar(P0); A1 = similar(A0)
    iter = 1
    while true
        _rdgemm!(Ptmp, 'N', 'N', A0, P0)
        copyto!(P1, P0); _rdgemm_acc!(P1, 'N', 'T', Ptmp, A0)
        _rdgemm!(A1, 'N', 'N', A0, A0)
        matd = -Inf; seen = false
        for k in eachindex(P1)
            d = abs(P1[k] - P0[k])
            isnan(d) && continue
            seen = true
            d > matd && (matd = d)
        end
        seen || (matd = NaN)
        P0, P1 = P1, P0; A0, A1 = A1, A0
        iter += 1
        (matd <= tol || iter == max_iter) && break
    end
    iter == max_iter && return fill(NaN, size(P0)), true
    (P0 .+ P0') ./ 2, false
end

"""
`lyapunov_solver.m` with `lyapunov_srs`: `chol_Q = R*chol(Q,'lower'); R_P = dlyapchol(T,chol_Q); P = R_P'*R_P` (the Octave control package's
dlyapchol is SLICOT's SB03OD). Octave stops where Q is not positive definite or the package is missing; so does this.
"""
function lyapunov_srs(T::AbstractMatrix{Float64}, R::AbstractMatrix{Float64}, Q::AbstractMatrix{Float64}; oct::Bool=octave_exact())
    Qm = Matrix{Float64}(Q)
    L = if ref_available()
        F, info = _rpotrf(Matrix(LowerTriangular(Qm)), 'L')
        info == 0 || throw(EstimationError("chol: input matrix must be positive definite (lyapunov=square_root_solver)"))
        Matrix(LowerTriangular(F))
    else
        C = cholesky(Symmetric(Qm, :L); check=false)
        issuccess(C) || throw(EstimationError("chol: input matrix must be positive definite (lyapunov=square_root_solver)"))
        Matrix(C.L)
    end
    chol_Q = oct ? omtimes(R, L) : R * L
    out = sb03od_discrete(T, chol_Q)
    out === nothing && throw(EstimationError("lyapunov=square_root_solver needs SLICOT's SB03OD (libslicot of Octave's control package) and the reference LAPACK; they were not found"))
    U, scale, info = out
    info == 0 || throw(EstimationError("dlyapchol: SB03OD returned info = $info"))
    scale < 1 && @warn "dlyapchol: solution scaled by $scale to prevent overflow"
    oct ? omtimes(U, U; ta=true, same=true) : U' * U
end

"""
Dynare's persistent variables of `lyapunov_symm.m` with `method = 3` (`X`, `method1`): the fixed-point iterate the last call left and whether
a call has fallen back to the Schur method. Dynare clears them when a run starts (`clear_persistent_variables`); here one per model run
(`model.cache[:lyapunov_fp]`, see `lyapunov_fp_state`).
"""
mutable struct LyapunovFPState
    X::Union{Nothing,Matrix{Float64}}
    method::Int
    last::Tuple{Int,Int,Float64}          # iterations, maximum allowed, final norm of the last call (diagnostics)
    calls::Vector{Int}                    # iterations of every call, in order (the sequence Octave's is compared with)
end
LyapunovFPState() = LyapunovFPState(nothing, 3, (0, 0, 0.0), Int[])
"Iterations of every fixed-point call of the process, in order (diagnostics: the sequence is compared with Octave's)."
const LYAPUNOV_FP_LOG = Int[]
"The persistent state of the model's run (a fresh one per `Model`, as `clear_persistent_variables` gives a run)."
lyapunov_fp_state(m) = get!(() -> LyapunovFPState(), m.cache, :lyapunov_fp)::LyapunovFPState

"""
`lyapunov_symm.m`, `method == 3`: fixed-point iterations `X = a*X*a' + b` from the persistent `X` (from `b` and at most 2000 iterations on the first
call or one with a matrix of another size, else at most 300), convergence test `max(sum(abs(X - X_old)))` (the 1-norm of the change). Returns the
solution, or `nothing` when the iterations do not converge (Dynare prints a message and switches to the Schur method for this and every later
call, which the caller then runs).
"""
function lyapunov_fixed_point!(st::LyapunovFPState, a::Matrix{Float64}, b::Matrix{Float64}; tol::Real, oct::Bool=octave_exact(), debug::Bool=false)
    st.method == 3 || return nothing
    X = st.X
    if X === nothing || max(size(X)...) != max(size(b)...)
        X, max_it = copy(b), 2000
    else
        max_it = 300
    end
    it, evol = 0, 100.0
    at = Matrix{Float64}(a')
    while evol > tol && it < max_it
        X_old = X
        X = oct ? omtimes(omtimes(a, X), at) .+ b : a * X * at .+ b
        evol = NaN
        for j in axes(X, 2)               # Octave: max(sum(abs(X - X_old))); sum runs sequentially down a column, max skips NaN
            c = 0.0
            for i in axes(X, 1)
                c += abs(X[i, j] - X_old[i, j])
            end
            (isnan(evol) || c > evol) && !isnan(c) && (evol = c)
        end
        it += 1
    end
    st.X = X
    st.last = (it, max_it, evol)
    push!(st.calls, it)
    length(LYAPUNOV_FP_LOG) < 100_000 && push!(LYAPUNOV_FP_LOG, it)
    debug && println("lyapunov_symm:: lyapunov fixed_point iterations=$it norm=$(evol)")
    if it >= max_it
        println("lyapunov_symm:: convergence not achieved in solution of Lyapunov equation after $it iterations, switching method from 3 to 0")
        st.method = 0
        return nothing
    end
    X
end

"""
    lyapunov_solver(T, R, Q, QQ; db, srs, doubling_tol, qz_criterium, lyapunov_complex_threshold, oct) -> P

`matrix_solver/lyapunov_solver.m` in the order Dynare tests the options: `lyapunov_db` (doubling, the Schur method when it fails),
`lyapunov_srs` (square root solver), else `lyapunov_symm.m`; with `fp` (`lyapunov_fp`, tolerance `fp_tol`) first the fixed point of
`lyapunov_fixed_point!` with the run's persistent `fp_state`. `QQ` is `R*Q*R'` as the caller formed it.
"""
function lyapunov_solver(T::AbstractMatrix{Float64}, R::AbstractMatrix{Float64}, Q::AbstractMatrix{Float64}, QQ::AbstractMatrix{Float64};
                         db::Bool=false, srs::Bool=false, doubling_tol::Real=1e-16, qz_criterium::Real, lyapunov_complex_threshold::Real=1e-15,
                         oct::Bool=octave_exact(), fp::Bool=false, fp_tol::Real=1e-10, fp_state=nothing)
    if fp
        fp_state === nothing && throw(EstimationError("lyapunov=fixed_point needs the persistent state of the run (internal error)"))
        X = lyapunov_fixed_point!(fp_state, Matrix{Float64}(T), Matrix{Float64}(QQ); tol=fp_tol, oct=oct)
        X === nothing || return X
    elseif db
        P, err = oct ? disclyap_fast_octave(T, QQ, doubling_tol) : disclyap_fast(T, QQ; tol=doubling_tol)
        err || return P
    elseif srs
        return lyapunov_srs(T, R, Q; oct=oct)
    end
    oct ? lyapunov_symm_octave(T, QQ; qz_criterium=qz_criterium, lyapunov_complex_threshold=lyapunov_complex_threshold) :
          lyapunov_symm(T, QQ; qz_criterium=qz_criterium, complex_threshold=lyapunov_complex_threshold)[1]
end


# ------------------------------------------------------------------------------------------ compute_Pinf_Pstar.m
"""
compute_Pinf_Pstar.m statement for statement in Octave's operations (Octave mode): schur (dgeesx), ordeig, ordschur (dtrsen),
products by xgemm with Octave's evaluation order ((A*B)*C, A*B' as dgemm with a transposed operand), `\\` by Octave's dense
dispatch, inv by Octave's inv, the vector norm of liboctave. Returns (Pstar, Pinf).
"""
function compute_Pinf_Pstar_octave(mf, T0full::AbstractMatrix{Float64}, Rfull::AbstractMatrix{Float64}, Q::AbstractMatrix{Float64},
                                   qz_criterium, restrict_columns=nothing)
    T = Matrix{Float64}(T0full); R = Matrix{Float64}(Rfull); Q = Matrix{Float64}(Q)
    np = size(T, 1)
    all(iszero, Q) && return zeros(size(T)), zeros(size(T))
    if restrict_columns !== nothing
        indx = collect(Int, restrict_columns)
        indx0 = [j for j in 1:np if !(j in indx)]
    else
        mx = vec(maximum(abs, T; dims=1))
        indx = findall(mx .>= 1e-10); indx0 = findall(mx .< 1e-10)
    end
    np0 = length(indx0)
    T0 = T[indx0, indx]; R0 = R[indx0, :]
    T = T[indx, indx]; R = R[indx, :]
    np = size(T, 1)
    mm(A, B; ta=false, tb=false) = omtimes(Matrix{Float64}(A), Matrix{Float64}(B); ta=ta, tb=tb)
    col(v) = reshape(collect(v), :, 1)
    QT, ST = oschur(T)
    e1 = abs.(oordeig(ST)) .> 2 - qz_criterium
    any(e1) && ((QT, ST) = oordschur(QT, ST, e1))
    nk = count(abs.(oordeig(ST)) .> 2 - qz_criterium)
    nk1 = nk + 1
    Pstar = zeros(np, np)
    R1 = mm(QT, R; ta=true)
    B = mm(mm(R1, Q), R1; tb=true)
    i = np
    while i >= nk + 2
        r = nk1:i
        if ST[i, i-1] == 0
            if i == np
                c = zeros(np - nk)
            else
                c = vec(mm(ST[r, :], mm(Pstar[:, i+1:end], col(ST[i, i+1:end])))) .+
                    vec(mm(ST[i, i] .* ST[r, i+1:end], col(Pstar[i+1:end, i])))
            end
            q = Matrix{Float64}(I, i - nk, i - nk) .- ST[r, r] .* ST[i, i]
            Pstar[r, i] = omldivide(q, B[r, i] .+ c)
            Pstar[i, nk1:i-1] = Pstar[nk1:i-1, i]
            i -= 1
        else
            if i == np
                c = zeros(np - nk); c1 = zeros(np - nk)
            else
                c = vec(mm(ST[r, :], mm(Pstar[:, i+1:end], col(ST[i, i+1:end])))) .+
                    vec(mm(ST[i, i] .* ST[r, i+1:end], col(Pstar[i+1:end, i]))) .+
                    vec(mm(ST[i, i-1] .* ST[r, i+1:end], col(Pstar[i+1:end, i-1])))
                c1 = vec(mm(ST[r, :], mm(Pstar[:, i+1:end], col(ST[i-1, i+1:end])))) .+
                     vec(mm(ST[i-1, i-1] .* ST[r, i+1:end], col(Pstar[i+1:end, i-1]))) .+
                     vec(mm(ST[i-1, i] .* ST[r, i+1:end], col(Pstar[i+1:end, i])))
            end
            Ii = Matrix{Float64}(I, i - nk, i - nk)
            Sr = ST[r, r]
            q = [Ii.-Sr.*ST[i, i] (-Sr).*ST[i, i-1]; (-Sr).*ST[i-1, i] Ii.-Sr.*ST[i-1, i-1]]
            z = omldivide(q, vcat(B[r, i] .+ c, B[r, i-1] .+ c1))
            Pstar[r, i] = z[1:i-nk]
            Pstar[r, i-1] = z[i-nk+1:end]
            Pstar[i, nk1:i-1] = Pstar[nk1:i-1, i]
            Pstar[i-1, nk1:i-2] = Pstar[nk1:i-2, i-1]
            i -= 2
        end
    end
    if i == nk + 1
        c = (nk + 2 <= np ? only(mm(reshape(ST[nk+1, :], 1, :), mm(Pstar[:, nk+2:end], col(ST[nk1, nk+2:end])))) : 0.0) +
            (nk + 2 <= np ? only(mm(ST[nk1, nk1] .* reshape(ST[nk1, nk+2:end], 1, :), col(Pstar[nk+2:end, nk1]))) : 0.0)
        Pstar[nk1, nk1] = (B[nk1, nk1] + c) / (1 - ST[nk1, nk1] * ST[nk1, nk1])
    end
    local STinf, iSTinf, ST00
    if np0 > 0
        Pstar = [zeros(np0, np0) zeros(np0, np); zeros(np, np0) Pstar]
        ST = hcat(zeros(np0 + np, np0), vcat(mm(T0, QT), ST))
        R1 = vcat(R0, R1)
        STinf = ST[np0+1:np0+nk, np0+1:np0+nk]
        iSTinf = oinv(STinf)
        ST0 = copy(ST)
        ST0[:, 1:np0+nk] .= 0
        ST00 = ST[1:np0, np0+1:np0+nk]
        ST0[1:np0, np0+nk+1:end] = ST[1:np0, np0+nk+1:end] .- mm(ST00, mm(iSTinf, ST[np0+1:np0+nk, np0+nk+1:end]))
        R10 = copy(R1)
        R10[1:np0, :] = R1[1:np0, :] .- mm(ST00, mm(iSTinf, R1[np0+1:np0+nk, :]))
        ST0[np0+1:np0+nk, :] .= 0
        R10[np0+1:np0+nk, :] .= 0
        Pstar = mm(mm(ST0, Pstar), ST0; tb=true) .+ mm(mm(R10, Q), R10; tb=true)
    else
        STinf = ST[1:nk, 1:nk]
    end
    Pinf = zeros(np, np)
    for k in 1:nk
        Pinf[k, k] = 1.0
    end
    if np0 > 0
        STtriu = STinf .- Matrix{Float64}(I, nk, nk)
        STinf0 = mm(ST00, Matrix{Float64}(I, nk, nk) .- mm(iSTinf, STtriu))
        Pinf = [zeros(np0, np0) zeros(np0, np); zeros(np, np0) Pinf]
        QT = [Matrix{Float64}(I, np0, np0) zeros(np0, np); zeros(np, np0) QT]
        QTinf = copy(QT)
        QTinf[1:np0, np0+1:np0+nk] = STinf0
        ordr = vcat(indx0, indx)
        tmp = similar(QTinf); tmp[ordr, :] = QTinf; QTinf = tmp
        STinf1 = hcat(zeros(np0 + np, np0), vcat(STinf0, Matrix{Float64}(I, nk, nk), zeros(np - nk, nk)), zeros(np0 + np, np - nk))
        mfm = [o in mf for o in ordr]
        for k in 1:nk
            if _onorm(vec(mm(QTinf[mfm, :], col(ST[ordr, k+np0])))) < 1e-8
                Pinf[k+np0, k+np0] = 0
            end
        end
        Pinf = mm(mm(STinf1, Pinf), STinf1; tb=true)
        tmp = similar(QT); tmp[ordr, :] = QT; QT = tmp
    else
        for k in 1:nk
            if _onorm(vec(mm(QT[collect(Int, mf), :], col(ST[:, k])))) < 1e-8
                Pinf[k+np0, k+np0] = 0
            end
        end
    end
    Pinf = mm(mm(QT, Pinf), QT; tb=true)
    Pstar = mm(mm(QT, Pstar), QT; tb=true)
    Pstar, Pinf
end
