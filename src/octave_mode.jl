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
          n_current=n_current, index_s=collect(index_s), index_m=index_m, index_p=collect(index_p), index_c=collect(index_c), innov=collect(innov),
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
            throw(BlanchardKahnError("generalised Schur decomposition failed (LAPACK dgges info=$info1)"))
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
        rc < 1e-9 && throw(BlanchardKahnError("rank condition not satisfied", rc > 0 ? -_mlog(rc) : Inf))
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
function lyapunov_symm_octave(a::AbstractMatrix{Float64}, b::AbstractMatrix{Float64}; qz_criterium=1 + 1e-6, lyapunov_complex_threshold=1e-15)
    size(a, 1) == 1 && return fill(b[1] / (1 - a[1] * a[1]), 1, 1)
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
    omtimes(omtimes(U2, x), U2; tb=true)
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
        proc = run(pipeline(ignorestatus(Cmd(`$exe $(name).mod nolog`; dir=tmp)); stdout=devnull, stderr=devnull))
        proc.exitcode == 0 || return
        mkpath(dest)
        for f in _OCTAVE_M_FILES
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

const _OCTM_ALLOWED = Set(["exp", "log", "log10", "sqrt", "abs", "sign", "max", "min", "get_power_deriv", "erf", "erfc", "__mnormcdf", "__mnormpdf"])

"Translate the assignment lines of one generated .m file (`T(k) = ...;`, `residual(k) = ...;`, `g1_v(k)=...;`) to Julia; nothing if unsure."
function _octm_lines(path)
    isfile(path) || return nothing
    out = String[]
    for line in eachline(path)
        mt = match(r"^\s*(T|residual|g1_v)\((\d+)\)\s*=\s*(.*);\s*$", line)
        mt === nothing && continue
        rhs = mt.captures[3]
        rhs = replace(rhs, r"\b(y|x|params|T|steady_state)\((\d+)\)" => s"\1[\2]")
        rhs = replace(rhs, r"\bgetPowerDeriv\(" => "get_power_deriv(", r"\bnormcdf\(" => "__mnormcdf(", r"\bnormpdf\(" => "__mnormpdf(",
                      "~=" => "!=")
        occursin(r"[~'\"{}.]\^|\.\*|\./|~", rhs) && return nothing
        for f in eachmatch(r"\b([A-Za-z_]\w*)\s*\(", rhs)
            f.captures[1] in _OCTM_ALLOWED || return nothing
        end
        occursin(r"\b(y|x|params|T|steady_state)\(", rhs) && return nothing
        push!(out, "$(mt.captures[1])[$(mt.captures[2])] = $rhs")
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
    println(io, "__mnormpdf(x, mu=0.0, sigma=1.0) = exp(-0.5 * ((x - mu) / sigma)^2) / (sqrt(2pi) * sigma)")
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
