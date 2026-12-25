# Functions of Dynare's identification and pruned state space packages that MATLAB lines of a .mod file call (matlab/+identification and matlab/+pruned_SS of
# Dynare 7.2, Copyright (C) 2009-2026 Dynare Team, GPL-3.0-or-later): the calling conventions; the computations are JDyn's own.
#
#     DERIVS = identification.get_perturbation_params_derivs(M_, options_, estim_params_, dr, endo_steady_state, exo_steady_state, exo_det_steady_state, indpmodel, indpstderr, indpcorr, d2flag)
#     pruned = pruned_SS.pruned_state_space_system(M_, options_, dr, indy, nlags, useautocorr, compute_derivs)
#     g = identification.legacy_dynamic_g1(g1, M_)   identification.legacy_dynamic_g2(g2_v, M_)   identification.legacy_dynamic_g3(g3_v, M_)   identification.unfold_g3(g3, ny)
#     [xparam1, estim_params_] = set_prior(estim_params_, M_, options_)

"`identification.hessian_sparse` (both triangles are left as Dynare fills them: only `(j, i)` with `j <= i`) of a vector function."
function _hessian_sparse(f, x::Vector{Float64}, gstep)
    n = length(x)
    h1 = max.(abs.(x), sqrt(gstep[1])) .* _gpow(eps(), 1 / 6) .* gstep[2]
    h_1 = copy(h1)
    h1 = (x .+ h1) .- x
    h_1 = x .- (x .- h_1)
    f0 = f(x)
    at(is, hs) = (y = copy(x); for (i, h) in zip(is, hs); y[i] = x[i] + h; end; f(y))
    f1 = reduce(hcat, [at((i,), (h1[i],)) for i in 1:n])
    f_1 = reduce(hcat, [at((i,), (-h_1[i],)) for i in 1:n])
    H = zeros(length(f0), n * n)
    temp = f1 .+ f_1 .- f0
    for i in 1:n
        H[:, (i-1)*n+i] = (f1[:, i] .+ f_1[:, i] .- 2 .* f0) ./ (h1[i] * h_1[i])
        for j in 1:i-1
            H[:, (i-1)*n+j] = -(-at((i, j), (h1[i], h_1[j])) .- at((i, j), (-h1[i], -h_1[j])) .+ temp[:, i] .+ temp[:, j]) ./ (2 * h1[i] * h_1[j])
        end
    end
    H
end

"The second derivatives (`d2flag`): `d2KalmanA`, `d2Om` (unique pairs of parameters) and `d2Yss`."
function _pd_second!(out::MStruct, m::Model, dr, S, C, ys, params, ip, is, ic, mode::Int, gstep, exo, dynatol_x)
    n, nm, n0 = m.n_endo, length(ip), length(is) + length(ic)
    ov, _, cnt = dr_ordering(m.lead_lag_incidence)
    ns = cnt.npred + cnt.nboth
    np = n0 + nm
    pairs_ = [(j - 1) * np + i for j in 1:np for i in 1:j]
    sd = sqrt.(diag(S))
    solve(p) = (r = steady_state(m; params=p); first_order(m; ys=r[1], params=r[2], loglinear=false))
    if mode == -1
        function kalman(z)
            s, c, p = copy(sd), copy(C), copy(params)
            s[is] = z[1:length(is)]
            for (k, (a, b)) in enumerate(ic); c[a, b] = c[b, a] = z[length(is)+k]; end
            p[ip] = z[n0+1:end]
            q = solve(p)
            KA = zeros(n, n); KA[:, cnt.nstatic+1:cnt.nstatic+ns] = ghx(q)
            gu = ghu(q)
            vcat(q.ys[ov], vec(KA), _id_vech(gu * ((s * s') .* c) * gu'))
        end
        H = _hessian_sparse(kalman, vcat(sd[is], Float64[C[a, b] for (a, b) in ic], params[ip]), gstep)
        out["d2KalmanA"] = H[n+1:n+n*n, pairs_]
        out["d2Om"] = H[n+n*n+1:end, pairs_]
        D = zeros(n, nm, nm)
        for j in 1:nm, i in 1:j
            D[:, i, j] = D[:, j, i] = H[1:n, (n0+j-1)*np+n0+i]
        end
        out["d2Yss"] = D
        return out
    end
    num, fd = nothing, nothing
    if mode == -2
        leg = _ad_legacy_cols(m); nz = maximum(leg)
        newcols = [findfirst(==(l), leg) for l in 1:nz]
        x = Vector{Float64}(exo)
        function model(z)
            p = copy(params); p[ip] = z
            y, pp = steady_state(m; params=p)
            vcat(y[ov], vec(dynamic_jac(m, repeat(y, 3), x, pp, y)[:, newcols]))
        end
        H = _hessian_sparse(model, params[ip], gstep)
        d2Yss = zeros(n, nm, nm)
        d2g1 = NTuple{5,Float64}[]
        for j in 1:nm, i in 1:j
            q = (j - 1) * nm + i
            d2Yss[:, i, j] = d2Yss[:, j, i] = H[1:n, q]
        end
        for q in axes(H, 2), r in n+1:size(H, 1)
            H[r, q] == 0 && continue
            c, e = divrem(r - n - 1, n); b, a = divrem(q - 1, nm)
            push!(d2g1, (e + 1, c + 1, a + 1, b + 1, H[r, q]))
        end
        num = (d2Yss=d2Yss, d2g1=d2g1)
        fd = _ad_finite_differences(m, ip, params, 1; dynatol_x=dynatol_x)
    end
    o = _ad_ops()
    gx, gu = Matrix{Float64}(dr["ghx"]), Matrix{Float64}(dr["ghu"])
    D = _ad_perturbation_params_derivs(m, ys, params, gx, gu, S, C, ip, is, ic; o=o, fd=fd)
    D2 = _ad_perturbation_params_derivs2(m, ys, params, gx, gu, S, C, ip, is, ic, D; o=o, numerical=num)
    out["d2KalmanA"], out["d2Om"], out["d2Yss"] = D2.d2KalmanA, D2.d2Om, D2.d2Yss
    out
end

_df_dynatol(O) = haskey(O, "dynatol") && O["dynatol"] isa MStruct && haskey(O["dynatol"], "x") ? Float64(scalar(O["dynatol"]["x"], "options_.dynatol.x")) : 1e-5
_pd_ints(v) = Int[Int(x) for x in vec(farr(v))]
_pd_pairs(v) = (A = farr(v); isempty(A) ? Tuple{Int,Int}[] : Tuple{Int,Int}[(Int(A[i, 1]), Int(A[i, 2])) for i in axes(A, 1)])
"The derivatives of the model's second and third derivatives in the legacy layout, `[dg_dp1 dg_dp2 ...]`, all symmetric entries."
function _pd_legacy_dg(m::Model, k::Int, rows, cols, dvals)
    leg = _ad_legacy_cols(m); nz = maximum(leg); n = m.n_endo
    out = zeros(n, nz^k * length(dvals))
    for (j, v) in enumerate(dvals), e in eachindex(rows)
        off = (j - 1) * nz^k
        if k == 2
            a, b = leg[cols[e, 1]] - 1, leg[cols[e, 2]] - 1
            out[rows[e], off+a*nz+b+1] = v[k][e]; out[rows[e], off+b*nz+a+1] = v[k][e]
        else
            for (a, b, c) in permutations3((leg[cols[e, 1]] - 1, leg[cols[e, 2]] - 1, leg[cols[e, 3]] - 1))
                out[rows[e], off+(a*nz+b)*nz+c+1] = v[k][e]
            end
        end
    end
    out
end

"identification.get_perturbation_params_derivs for an interpreter call."
function _df_params_derivs(ws, a)
    who = "get_perturbation_params_derivs"
    length(a) in (10, 11) || merr("Invalid call to $who")
    m = ws.model
    M, O, drs = _df_struct(a, 1, who, "M_"), _df_struct(a, 2, who, "options_"), _df_struct(a, 4, who, "dr")
    _df_same_model(m, M) || throw(Unsupported("$who with the M_ of another model", "function"))
    order = _df_int(O, "order", 2.0)
    mode = _df_int(O, "analytic_derivation_mode", 0.0)
    d2 = length(a) == 11 && truth(a[11])
    order in 1:3 || throw(Unsupported("$who at order $order", "function"))
    mode in (-2, -1, 0, 1) || merr("$who: analytic_derivation_mode must be -2, -1, 0 or 1")
    d2 && mode == 1 && order == 1 && throw(Unsupported("$who with d2flag, order 1 and analytic_derivation_mode = 1", "function"))
    ip, is, ic = _pd_ints(a[8]), _pd_ints(a[9]), _pd_pairs(a[10])
    params = Float64.(vec(farr(M["params"]))); S = Matrix{Float64}(farr(M["Sigma_e"]))
    ys = Float64.(vec(farr(drs["ys"])))
    dr = _dr_dict(drs, m)
    kos = _df_flag(O, "k_order_solver") || order > 2
    rules(p, Sg) = (r = steady_state(m; params=p); solve_decision_rule(m, order; ys=r[1], params=r[2], pruning=false, loglinear=false, Sigma_e=Sg, kos=kos))
    d = solution_derivatives(m, dr, S, ys, params, ip, is, ic; order=order, mode=mode == 1 && order > 1 ? 0 : mode, rules=rules, replicate=_model_replicate_bugs(m), dynatol_x=_df_dynatol(O))
    out = MStruct()
    out["indpmodel"], out["indpstderr"], out["indpcorr"] = a[8], a[9], a[10]
    leg = _ad_legacy_cols(m); nz = maximum(leg)
    newcols = [findfirst(==(l), leg) for l in 1:nz]
    out["dYss"] = ret(d[:dYss])
    out["dg1"] = d[:dg1][:, newcols, :]
    for k in ("dSigma_e", "dCorrelation_matrix", "dOm"); out[k] = d[Symbol(k)]; end
    for k in _ho_names(order); out["d" * k] = d[Symbol("d", k)]; end
    if order > 1
        g, dv = d[:model_derivatives]
        for k in 2:order; out["dg$k"] = _pd_legacy_dg(m, k, g[k][1], g[k][2], dv); end
    end
    if d2
        C = haskey(M, "Correlation_matrix") ? Matrix{Float64}(farr(M["Correlation_matrix"])) : (s = sqrt.(diag(S)); S ./ (s * s'))
        gs = haskey(O, "gstep") ? Float64.(vec(farr(O["gstep"]))) : [0.01, 1.0]
        _pd_second!(out, m, dr, S, C, ys, params, ip, is, ic, mode, length(gs) == 1 ? [gs[1], 1.0] : gs, exo_steady(m), _df_dynatol(O))
    end
    out
end

"pruned_SS.pruned_state_space_system for an interpreter call."
function _df_pruned_system(ws, a)
    who = "pruned_state_space_system"
    length(a) == 7 || merr("Invalid call to $who")
    m = ws.model
    M, O, drs = _df_struct(a, 1, who, "M_"), _df_struct(a, 2, who, "options_"), _df_struct(a, 3, who, "dr")
    _df_same_model(m, M) || throw(Unsupported("$who with the M_ of another model", "function"))
    order = min(_df_int(O, "order", 2.0), 3)                         # above order 3 the m-file runs its order-3 branches
    order >= 1 || merr("$who: options_.order must be at least 1")
    dr = _dr_dict(drs, m)
    all(k -> haskey(dr, k), _ho_names(order)) || merr("$who: the decision rules of order $order are missing")
    S = Matrix{Float64}(farr(M["Sigma_e"]))
    nstatic, nspred, nend = Int(scalar(M["nstatic"])), Int(scalar(M["nspred"])), m.n_endo
    indy = isempty(farr(a[4])) ? collect(1:nend) : _pd_ints(a[4])
    nlags = isempty(farr(a[5])) ? 0 : Int(scalar(a[5], "nlags"))
    useautocorr = truth(a[6])
    num(k, d) = Float64(scalar(_df_opt(O, k, d), "options_.$k"))
    o = _pruned_options(; qz_criterium=num("qz_criterium", 1 + 1e-6), lyapunov_complex_threshold=num("lyapunov_complex_threshold", 1e-15),
                        lyapunov_doubling_tol=num("lyapunov_doubling_tol", 1e-16), schur_vec_tol=num("schur_vec_tol", 1e-11))
    derivs = nothing
    if truth(a[7])
        haskey(drs, "derivs") && drs["derivs"] isa MStruct || merr("$who: the parameter derivatives dr.derivs are missing")
        D = drs["derivs"]
        n0 = length(farr(D["indpstderr"])) + size(farr(D["indpcorr"]), 1)
        np = n0 + length(farr(D["indpmodel"]))
        arr(k) = Array{Float64}(D[k] isa AbstractArray ? D[k] : fill(Float64(D[k]), 1, 1))
        derivs = Dict{Symbol,Any}(Symbol("d", k) => (x = arr("d" * k); k == "ghs2" ? reshape(x, nend, np) : reshape(x, nend, :, np)) for k in _ho_names(order))
        derivs[:dSigma_e] = reshape(arr("dSigma_e"), size(S)..., np)
        derivs[:dYssfull] = hcat(zeros(nend, n0), reshape(arr("dYss"), nend, :))
        derivs[:n_shock_params] = n0
        derivs[:indpstderr], derivs[:indpcorr] = _pd_ints(D["indpstderr"]), _pd_pairs(D["indpcorr"])
    end
    r = pruned_system(dr, S, nstatic .+ (1:nspred), indy, order, nlags, o; derivs=derivs, replicate=_model_replicate_bugs(m), system=true)
    ny = length(indy)
    s = MStruct()
    s["indx"] = _col(Float64.(nstatic .+ (1:nspred))); s["indy"] = _col(Float64.(indy))
    for k in ("A", "B", "C", "D", "Varinov"); s[k] = ret(r[Symbol(k)]); end
    s["c"], s["d"] = _col(r[:c]), _col(r[:d])
    s["Var_y"] = ret(r[:Var_y])
    pages(v) = nlags == 1 ? v[1] : cat(v...; dims=3)
    nlags > 0 && (s["Var_yi"] = pages(r[:Var_yi]))
    sd = _sqrt_nan(diag(r[:Var_y])); sy = sd * sd'
    if useautocorr
        s["Corr_y"] = ret(r[:Var_y] ./ sy)
        nlags > 0 && (s["Corr_yi"] = pages([v ./ sy for v in r[:Var_yi]]))
    end
    s["E_y"] = _col(r[:E_y])
    if derivs !== nothing
        np = size(r[:dVar_y], 3)
        for k in ("dA", "dB", "dC", "dD", "dVarinov", "dVar_y", "dE_y"); s[k] = r[Symbol(k)]; end
        nlags > 0 && (s["dVar_yi"] = nlags == 1 ? reshape(r[:dVar_yi][1], ny, ny, 1, np) : permutedims(cat(r[:dVar_yi]...; dims=4), (1, 2, 4, 3)))
        if useautocorr
            dC0 = zeros(ny, ny, np); dCi = zeros(ny, ny, nlags, np)
            for j in 1:np
                dsd = 0.5 ./ sd .* diag(r[:dVar_y][:, :, j]); dsy = dsd * sd' + sd * dsd'
                dC0[:, :, j] = (r[:dVar_y][:, :, j] .* sy .- dsy .* r[:Var_y]) ./ (sy .* sy)
                for i in 1:nlags; dCi[:, :, i, j] = (r[:dVar_yi][i][:, :, j] .* sy .- dsy .* r[:Var_yi][i]) ./ (sy .* sy); end
            end
            s["dCorr_y"] = dC0
            nlags > 0 && (s["dCorr_yi"] = dCi)
        end
    end
    s
end

function _register_identification_functions!()
    PKG_FUNCS["identification.get_perturbation_params_derivs"] = (I, a, nout) -> Any[_df_params_derivs(_pfo_ws(I), a)]
    PKG_FUNCS["pruned_SS.pruned_state_space_system"] = (I, a, nout) -> Any[_df_pruned_system(_pfo_ws(I), a)]
    PKG_FUNCS["identification.legacy_dynamic_g1"] = function (I, a, nout)
        length(a) == 2 || merr("Invalid call to legacy_dynamic_g1")
        G = Matrix{Float64}(farr(a[1]))
        leg = _ad_legacy_cols(_pfo_ws(I).model)
        size(G, 2) >= length(leg) || merr("legacy_dynamic_g1: g1 has $(size(G, 2)) columns, $(length(leg)) are expected")
        Any[ret(G[:, [findfirst(==(l), leg) for l in 1:maximum(leg)]])]
    end
    for k in (2, 3)
        PKG_FUNCS["identification.legacy_dynamic_g$k"] = function (I, a, nout)
            length(a) == 2 || merr("Invalid call to legacy_dynamic_g$k")
            m = _pfo_ws(I).model
            idx = k == 2 ? m.fns.g2_idx : m.fns.g3_idx
            v = Float64.(vec(farr(a[1])))
            length(v) == size(idx, 1) || merr("legacy_dynamic_g$k: the vector has $(length(v)) elements, the model has $(size(idx, 1)) derivatives of order $k")
            leg = _ad_legacy_cols(m); nz = maximum(leg)
            G = zeros(m.n_endo, nz^k)
            for e in eachindex(v)
                l = [leg[idx[e, q+1]] - 1 for q in 1:k]
                if k == 2
                    G[idx[e, 1], l[1]*nz+l[2]+1] = v[e]; G[idx[e, 1], l[2]*nz+l[1]+1] = v[e]
                else
                    G[idx[e, 1], (l[1]*nz+l[2])*nz+l[3]+1] = v[e]
                end
            end
            Any[ret(G)]
        end
    end
    PKG_FUNCS["identification.unfold_g3"] = function (I, a, nout)
        length(a) == 2 || merr("Invalid call to unfold_g3")
        G, ny = Matrix{Float64}(farr(a[1])), Int(scalar(a[2], "ny"))
        out = zeros(size(G))
        for j in axes(G, 2), i in axes(G, 1)
            G[i, j] == 0 && continue
            j2, l1 = divrem(j - 1, ny); l3, l2 = divrem(j2, ny)
            for (p, q, r) in permutations3((l1, l2, l3)); out[i, 1+p+ny*(q+ny*r)] = G[i, j]; end
        end
        Any[ret(out)]
    end
    for k in (2, 3)
        PKG_FUNCS["*.dynamic_g$k"] = function (I, a, nout)                    # [g_v, T, T_order] = f.dynamic_g2(y, x, params, steady_state[, T, T_order])
            length(a) in (4, 6) || merr("Invalid call to dynamic_g$k")
            m = _need_host(I).model; n = m.n_endo; w = "dynamic_g$k"
            v = dynamic_full_derivs(m, k, _mf_vec(a[1], 3n, w), _mf_x(m, a[2], w), _mf_vec(a[3], length(m.params), w), _mf_vec(a[4], n, w))[3]
            Any[_col(v), zeros(0, 1), zeros(0, 1)][1:max(nout, 1)]
        end
    end
    bi!("set_prior") do I, a, nout
        length(a) == 3 && a[1] isa DynareOpaque && a[1].name == "estim_params_" && a[2] isa MStruct && nout <= 2 ||
            _unsup("[xparam1, estim_params_] = set_prior(estim_params_, M_, options_) with the Dynare global estim_params_ is the only form implemented", "function")
        est = _pp_est(_pfo_ws(I))
        Any[_col(est.x0), a[1]][1:max(nout, 1)]
    end
    nothing
end
_register_identification_functions!()
