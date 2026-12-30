# What orders 2 and 3 add to the identification analysis of identification.jl (matlab/+identification/{get_jacobians, analysis, numerical_objective,
# legacy_dynamic_g2, legacy_dynamic_g3}.m of Dynare 7.2, Copyright (C) 2009-2026 Dynare Team, GPL-3.0-or-later), a Julia port of the corresponding
# parts of pydyn's identification.py.  The derivatives of the solution are in params_derivs_higher.jl, the pruned state space in pruned_system.jl.

"`compute_decision_rules` at order 2 (dyn_second_order_solver.m) or 3 (the k-order library)."
function _id_higher_rules(c::_IdCtx, ys, pp, Sigma)
    order = c.opts["order"]
    try
        solve_decision_rule(c.m, order; ys=ys, params=pp, pruning=true, loglinear=false, Sigma_e=Sigma, kos=order == 3 ? true : nothing)
    catch e
        e isa KOrderError || rethrow()
        throw(BlanchardKahnError(e.msg))
    end
end

function _id_higher_derivs(c::_IdCtx, ys, pp, Sigma, numerical::Bool)
    dr = _id_higher_rules(c, ys, pp, Sigma)
    d = solution_derivatives(c.m, dr, Sigma, ys, pp, c.indpmodel, c.indpstderr, c.indpcorr; order=c.opts["order"], mode=numerical ? -2 : 0,
                             replicate=_model_replicate_bugs(c.m))
    d[:dr], d[:ghx], d[:ghu] = dr, Matrix{Float64}(dr["ghx"]), Matrix{Float64}(dr["ghu"])
    d
end

"The solution at one point for `analytic_derivation_mode = -1`."
function _id_fd_point_higher(c::_IdCtx, pvec, Sigma)
    try
        ys, pp = steady_state(c.m; params=pvec)
        ys, pp = Vector{Float64}(ys), Vector{Float64}(pp)
        (all(isfinite, ys) && all(isfinite, pp)) || throw(SteadyStateError("steady state or parameters are not finite"))
        dr = _id_higher_rules(c, ys, pp, Sigma)
        Dict{Symbol,Any}(:ys => ys, :pp => pp, :Sigma => Sigma, :ghx => Matrix{Float64}(dr["ghx"]), :ghu => Matrix{Float64}(dr["ghu"]), :dr => dr)
    catch e
        (e isa SteadyStateError || e isa BlanchardKahnError) && throw(_IdFDFailure(sprint(showerror, e)))
        rethrow()
    end
end
_id_higher_rules_vec(c::_IdCtx, r) = c.opts["order"] == 1 ? Float64[] : reduce(vcat, [vec(Float64.(r[:dr][k])) for k in _ho_names(c.opts["order"])[3:end]])

"`analytic_derivation_mode = -1`: the derivatives of the rules of order 2 and 3 from the rows of `fjaco`'s Jacobian, and those of the model's derivatives."
function _id_higher_fd_derivs!(c::_IdCtx, d, base, J, pp)
    m, order = c.m, c.opts["order"]
    a = 0
    for k in _ho_names(order)[3:end]
        q = base[:dr][k]
        d[Symbol("d", k)] = reshape(J[a+1:a+length(q), :], size(q)..., size(J, 2))
        a += length(q)
    end
    x = exo_steady(m)
    g = Any[dynamic_sparse_derivs(m, k, repeat(base[:ys], 3), x, pp, base[:ys]) for k in 1:order]
    d[:dr] = base[:dr]
    d[:model_derivatives] = (g, _ho_finite_differences(m, c.indpmodel, pp, x, order)[2])
    d
end

"""
`pruned_SS.pruned_state_space_system` at order 2 or 3 in the form of `_id_pruned_first_order`. `spectrum`: the matrices of the state space are for the spectrum. At order 3 Dynare's
innovations are correlated with the lagged state, which get_jacobians.m and numerical_objective.m ignore, so that the spectrum does not integrate to the variance
(`pruned-order3-spectrum`); corrected, they are those of `_white_innovations`.
"""
function _id_pruned_higher_order(dr, Sigma, indy, nlags, useautocorr, nstatic, nspred, order, derivs=nothing, nsc=0, replicate=false; spectrum::Bool=true)
    white = order == 3 && spectrum && !dynare_bug("pruned-order3-spectrum", replicate)
    indx = nstatic .+ (1:nspred)
    if derivs !== nothing
        derivs = merge(derivs, Dict{Symbol,Any}(:dYssfull => hcat(zeros(size(derivs[:dYss], 1), nsc), derivs[:dYss]), :n_shock_params => nsc))
    end
    r = pruned_system(dr, Sigma, indx, indy, order, nlags, _pruned_options(); derivs=derivs, replicate=replicate, system=spectrum, white=white)
    ny = length(indy)
    r[:indx], r[:indy] = collect(indx), indy
    r[:Var_yi] = nlags > 0 ? cat(r[:Var_yi]...; dims=3) : zeros(ny, ny, 0)
    sd = _id_sqrt.(diag(r[:Var_y]))
    sy = sd * sd'
    useautocorr && (r[:Corr_yi] = r[:Var_yi] ./ sy)
    if derivs !== nothing
        tot = size(r[:dVar_y], 3)
        dVi = zeros(ny, ny, nlags, tot)
        for i in 1:nlags; dVi[:, :, i, :] = r[:dVar_yi][i]; end
        r[:dVar_yi] = dVi
        if useautocorr
            dC = similar(dVi)
            for j in 1:tot
                dsd = 0.5 ./ sd .* diag(r[:dVar_y][:, :, j])
                dsy = dsd * sd' + sd * dsd'
                for i in 1:nlags
                    dC[:, :, i, j] = (dVi[:, :, i, j] .* sy .- dsy .* r[:Var_yi][:, :, i]) ./ (sy .* sy)
                end
            end
            r[:dCorr_yi] = dC
        end
    end
    r
end

"`vec(g2)` and `dg2` (one column per model parameter) in Dynare's old layout: n x nz^2, every symmetric entry."
function _id_legacy_g2(model_derivatives, cols, n)
    g, dvals = model_derivatives
    rows, c, v = g[2]
    nz = length(cols)
    pos = zeros(Int, max(maximum(cols), maximum(c; init=1)))
    pos[cols] = 1:nz
    out = zeros(n * nz * nz, 1 + length(dvals))
    for (j, vals) in enumerate(Iterators.flatten(((v,), (d[2] for d in dvals)))), e in eachindex(rows)
        a, b = pos[c[e, 1]], pos[c[e, 2]]
        out[rows[e]+n*((a-1)*nz+b-1), j] = vals[e]
        out[rows[e]+n*((b-1)*nz+a-1), j] = vals[e]
    end
    out[:, 1], out[:, 2:end]
end
"`vec(g3)` of legacy_dynamic_g3.m: n x nz^3, each symmetric entry once, and its derivatives (one column per model parameter)."
function _id_legacy_g3(model_derivatives, cols, n, derivatives::Bool)
    g, dvals = model_derivatives
    rows, c, v = g[3]
    nz = length(cols)
    pos = zeros(Int, max(maximum(cols), maximum(c; init=1)))
    pos[cols] = 1:nz
    lists = derivatives ? [d[3] for d in dvals] : [v]
    out = zeros(n * nz^3, length(lists))
    for (j, vals) in enumerate(lists), e in eachindex(rows)
        out[rows[e]+n*(((pos[c[e, 1]]-1)*nz+pos[c[e, 2]]-1)*nz+pos[c[e, 3]]-1), j] = vals[e]
    end
    out
end

"`DYNAMIC`, `dDYNAMIC`, `REDUCEDFORM` and `dREDUCEDFORM` of get_jacobians.m: the rows that orders 2 and 3 add."
function _id_higher_jacobians!(r, m::Model, derivs, cols, order, totparam)
    n = m.n_endo
    md = derivs[:model_derivatives]
    g2, dg2 = _id_legacy_g2(md, cols, n)
    dyn, ddyn = Any[r[:DYNAMIC], g2], Any[r[:dDYNAMIC], dg2]
    if order == 3
        push!(dyn, vec(_id_legacy_g3(md, cols, n, false)))
        push!(ddyn, dynare_bug("ident-dynamic-rank-third-derivatives", _model_replicate_bugs(m)) ? dg2 : _id_legacy_g3(md, cols, n, true))
    end
    r[:DYNAMIC], r[:dDYNAMIC] = reduce(vcat, dyn), reduce(vcat, ddyn)
    names = _ho_names(order)[3:end]
    r[:REDUCEDFORM] = vcat(r[:REDUCEDFORM], (vec(Float64.(derivs[:dr][k])) for k in names)...)
    r[:dREDUCEDFORM] = vcat(r[:dREDUCEDFORM], (reshape(derivs[Symbol("d", k)], :, totparam) for k in names)...)
    r
end

"""
`dSPECTRUM_NO_MEAN` of get_jacobians.m for the pruned state space of order 2 or 3: the sum over the frequencies of `dOmega'*dOmega`.  With
`analytic_derivation_mode` 0 and -2 Dynare lets the standard deviations and correlations move the covariance of the innovations only; at order 3 the
rules move as well (ghxss, ghuss, ghs2), which mode 1 has.  `each(V, rows)`, if given, receives the stacked real derivatives by blocks (S = 2pi/N V'V).
"""
function _id_spectrum_higher(pr, nsc::Int, grid_nbr::Int, mode::Int, order::Int, replicate::Bool; each=nothing)
    all_moves = mode == 1
    if !all_moves && order == 3 && nsc > 0
        all_moves = !dynare_bug("ident-spectrum-shock-parameters", replicate)
    end
    nf = grid_nbr ÷ 2 + 1
    freqs = collect((0:nf-1) .* (π / (grid_nbr / 2)))
    S = _id_spectrum_schur(pr[:A], pr[:B], pr[:C], pr[:D], pr[:Varinov], pr[:dVarinov], pr[:dA], pr[:dB], pr[:dC], pr[:dD], all_moves ? 0 : nsc, freqs, each)
    (2π / (2nf - 1)) .* S
end

_id_stack_pages(ds::Array{Float64,3}...) = sparse(reduce(vcat, [reduce(hcat, [d[:, :, j] for d in ds]) for j in axes(ds[1], 3)]; init=zeros(0, sum(d -> size(d, 2), ds))))

"""
The sum over the frequencies of w_f dO_f' dO_f (see `_id_spectrum`, whose formulas these are) for a large state: one complex Schur form of `A` serves all
the frequencies, and only products with `C` and with the o columns of `Sig T'` are solved for.
"""
function _id_spectrum_schur(A::Matrix{Float64}, B::Matrix{Float64}, C::Matrix{Float64}, D::Matrix{Float64}, Sig::Matrix{Float64}, dSig::Array{Float64,3},
                            dA::Array{Float64,3}, dB::Array{Float64,3}, dC::Array{Float64,3}, dD::Array{Float64,3}, fixed::Int, freqs::Vector{Float64}, each=nothing)
    n, m, o, np = size(A, 1), size(B, 2), size(C, 1), size(dSig, 3)
    mv = fixed+1:np
    Mo = _id_stack_pages(dD[:, :, mv], dC[:, :, mv])            # [dD dC] and [dB dA] of the parameters below each other, and dSig
    Mn = _id_stack_pages(dB[:, :, mv], dA[:, :, mv])
    Ms = _id_stack_pages(dSig)
    F = schur(Matrix{ComplexF64}(A))
    Tr, Q = UpperTriangular(F.T), F.Z
    Qh = Matrix(Q')
    CQ, QB = C * Q, Qh * B
    Sigs = sparse(Sig)
    S = zeros(np, np)
    rows, chunk = 2 * o * o, max(1, 4000 ÷ (2 * o * o))
    O = zeros(rows * chunk, np)
    zT = Matrix{ComplexF64}(undef, n, n)
    used = 0
    scale = 1 / (2π)
    K = Matrix{Float64}(undef, m + n, 2o)
    TH = Matrix{Float64}(undef, m, 2o)
    for (ig, f) in enumerate(freqs)
        z = exp(1im * f)
        @inbounds for b in 1:n
            for a in 1:b; zT[a, b] = -Tr[a, b]; end
            zT[b, b] += z
        end
        U = UpperTriangular(zT)
        X = CQ / U                                              # C Q (z - T)^-1
        CR = X * Qh
        T = D + X * QB
        @inbounds for a in 1:o, i in 1:m
            TH[i, a] = real(T[a, i]); TH[i, o+a] = -imag(T[a, i])
        end
        G = Sigs * TH                                           # Sig T'
        BG = B * G
        RG = Q * (U \ (Qh * complex.(view(BG, :, 1:o), view(BG, :, o+1:2o))))
        K[1:m, :] = G
        @inbounds for a in 1:o, i in 1:n
            K[m+i, a] = real(RG[i, a]); K[m+i, o+a] = imag(RG[i, a])
        end
        Xo, Xn, Xs = Mo * K, Mn * K, Ms * TH
        w = scale * (ig == 1 ? 1.0 : sqrt(2.0))
        _id_spectrum_rows!(O, used, w, np, fixed, o, n, m, CR, T, Xo, Xn, Xs)
        used += rows
        if used == rows * chunk || ig == length(freqs)
            V = view(O, 1:used, :)
            mul!(S, V', V, 1.0, 1.0)
            each === nothing || each(V)
            used = 0
        end
    end
    S
end
function _id_spectrum_rows!(O, used, w, np, fixed, o, n, m, CR::Matrix{ComplexF64}, T::Matrix{ComplexF64}, Xo, Xn, Xs)
    X = zeros(ComplexF64, o, o)
    @inbounds for j in 1:np
        fill!(X, 0)
        if j > fixed
            ro, rn = (j - fixed - 1) * o, (j - fixed - 1) * n
            for b in 1:o, a in 1:o
                x = complex(Xo[ro+a, b], Xo[ro+a, o+b])
                for i in 1:n
                    x += CR[a, i] * complex(Xn[rn+i, b], Xn[rn+i, o+b])
                end
                X[a, b] = x
            end
        end
        r, rs = used, (j - 1) * m
        for b in 1:o, a in 1:o
            x = X[a, b] + conj(X[b, a])
            for i in 1:m
                x += T[a, i] * complex(Xs[rs+i, b], Xs[rs+i, o+b])
            end
            O[r+1, j] = w * real(x); O[r+2, j] = w * imag(x)
            r += 2
        end
    end
end
