# Laffargue, Boucekkine and Juillard's algorithm for the stacked perfect-foresight problem: `stack_solve_algo=1` and its synonym 6.
#
# Port of pydyn/lbj.py, itself a port of Dynare 7.2's matlab/perfect-foresight-models/sim1_lbj.m and back_subst_lbj.m (Copyright (C)
# 1996-2026 Dynare Team, https://www.dynare.org; GPL-3.0-or-later), modified in 2026. `sim1_lbj` is the MATLAB file statement for
# statement: the model enters as a function `dynamicmodel(it)` of the period (the model's own functions, or Dynare's bytecode MEX file
# with `options_.bytecode`). In Octave mode (`octave_exact()`) the dense `\` and the products are Octave's (src/reflapack.jl).

function _lbj_solve(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    octave_exact() && return omldivide(A, B)
    try
        return A \ B
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return omldivide(A, B)                    # singular: the least-squares solution MATLAB and Octave return after their warning
    end
end
_lbj_mul(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64}) = octave_exact() ? omtimes(A, B) : A * B

"back_subst_lbj.m (`iyf`: the variables with a lead, 1-based); returns `dy` (`ny x periods`)."
function back_subst_lbj(c::Matrix{Float64}, ny::Int, iyf::Vector{Int}, periods::Int)
    c = copy(c)
    nyf = length(iyf)
    nrc = nyf + 1
    ir = (periods-2)*ny .+ (1:ny)
    irf = iyf .+ (periods - 1) * ny
    for _ in 2:periods
        nyf > 0 && (c[ir, nrc] = c[ir, nrc] - vec(_lbj_mul(c[ir, 1:nyf], reshape(c[irf, nrc], :, 1))))
        ir = ir .- ny
        irf = irf .- ny
    end
    reshape(c[:, nrc], ny, periods)
end

"""
sim1_lbj.m. `endo` is `endo_nbr x (lag + periods + lead)`, `exo` `exo_nbr x (lag + periods + lead)` (JDyn's layout); `cp` the controlled paths
(or nothing). Returns `(endo, success, maxerror, iterations, exo)`; `dynamicmodel(endo, exo, it)` returns the residuals of period `it`
and the Jacobian of its existing entries (`ny + nyp + nyf` columns, `find(lead_lag_incidence')`), plus the full Jacobian row block
(`3 ny + nx` columns, only used with controlled paths).
"""
function sim1_lbj(m::Model, endo::Matrix{Float64}, exo::Matrix{Float64}, periods::Int, dynamicmodel, cp, maxit::Int, tolx::Float64, maxerror_fn, log)
    lli = m.lead_lag_incidence
    lag, ny = m.info["maximum_lag"], m.n_endo
    nyp, nyf = count(!iszero, view(lli, :, 1)), count(!iszero, view(lli, :, 3))
    nrs, nrc = ny + nyp + nyf + 1, nyf + 1
    iyf = findall(!iszero, view(lli, :, 3))
    iyp = findall(!iszero, view(lli, :, 1))
    isp = 1:nyp
    is = nyp+1:ny+nyp
    isf = iyf .+ nyp
    isf1 = nyp+ny+1:nyf+nyp+ny+1
    iz = 1:ny+nyp+nyf
    cols_sf = vcat(isf, nrs)
    endo = copy(endo); exo0 = exo; exo = copy(exo0)
    success = false
    if cp !== nothing
        for p in 1:periods
            isempty(cp[p].exo_ids) || (endo[cp[p].exo_ids, p+lag] = cp[p].values)
        end
    end
    iter = 0
    for it_ in 1:maxit
        iter = it_
        c = zeros(ny * periods, nrc)
        d1, jacobian, jfull = dynamicmodel(endo, exo, lag + 1)
        cp === nothing || (jacobian = _lbj_controlled_columns(jacobian, jfull, cp, 1, periods, lli, nyp, ny))
        jacobian = hcat(jacobian[:, iz], -d1)
        ic = collect(1:ny)
        icp = copy(iyp)
        c[ic, :] = _lbj_solve(jacobian[:, is], jacobian[:, isf1])
        for it in lag+2:lag+periods
            d1, jacobian, jfull = dynamicmodel(endo, exo, it)
            cp === nothing || (jacobian = _lbj_controlled_columns(jacobian, jfull, cp, it - lag, periods, lli, nyp, ny))
            jacobian = hcat(jacobian[:, iz], -d1)
            nyp > 0 && (jacobian[:, cols_sf] = jacobian[:, cols_sf] - _lbj_mul(Matrix{Float64}(jacobian[:, isp]), c[icp, :]))
            ic = ic .+ ny
            icp = icp .+ ny
            c[ic, :] = _lbj_solve(jacobian[:, is], jacobian[:, isf1])
        end
        dy = back_subst_lbj(c, ny, iyf, periods)
        endo[:, lag+1:lag+periods] = endo[:, lag+1:lag+periods] + dy
        if cp !== nothing
            for p in 1:periods
                en, ex = cp[p].endo_ids, cp[p].exo_ids
                isempty(en) && continue
                endo[ex, p+lag] = cp[p].values
                exo[en, p+lag] = exo[en, p+lag] + dy[ex, p]
            end
        end
        err_x = _pf_norm_inf(dy)
        log("Iter: $iter,\t err. = $(@sprintf("%g", err_x))")
        if err_x < tolx
            success = true
            break
        end
    end
    cp === nothing || (exo0 .= exo)                       # the solved exogenous variables go back to the caller (Dynare's exogenousvariables output)
    endo, success, maxerror_fn(endo, exo), iter, exo
end

"The edits of the Jacobian of `dynamicmodel` in sim1_lbj.m for controlled paths (`p`: 1-based period)."
function _lbj_controlled_columns(jac, jfull, cp, p::Int, periods::Int, lli, nyp::Int, ny::Int)
    jac = Matrix{Float64}(jac)
    # g1(:, nonzeros(lead_lag_incidence(1, exogenize_id))) = 0, the columns being positions among the existing entries
    pos_lag = cumsum(lli[:, 1] .!= 0)                      # position of a lagged variable among the existing lag columns
    pos_lead = nyp .+ ny .+ cumsum(lli[:, 3] .!= 0)
    if p > 1 && !isempty(cp[p-1].exo_ids)
        for v in cp[p-1].exo_ids
            lli[v, 1] != 0 && (jac[:, pos_lag[v]] .= 0)
        end
    end
    if !isempty(cp[p].exo_ids)
        jac[:, nyp .+ cp[p].exo_ids] = jfull[:, 3ny .+ cp[p].endo_ids]
    end
    if p < periods && !isempty(cp[p+1].exo_ids)
        for v in cp[p+1].exo_ids
            lli[v, 3] != 0 && (jac[:, pos_lead[v]] .= 0)
        end
    end
    jac
end

"""
`stack_solve_algo` 1 and 6 on the model's own functions (perfect_foresight_solver_core.m: `sim1_lbj`). Returns (endo, success, maxerror,
iterations, exo).
"""
function _pf_lbj_native(s::PFSim, endo, exo, ss, periods, cp)
    m, o = s.m, s.o
    n, nx, lag = m.n_endo, m.n_exo, m.info["maximum_lag"]
    lli = m.lead_lag_incidence
    cols = Int[(t - 1) * n + i for t in 1:3 for i in 1:n if lli[i, t] != 0]
    P = _pf_problem(s, ss)
    cpa = _pf_cp_active(cp) ? cp : nothing
    function dyn(en, ex, it)
        y3n = vec(en[:, it-1:it+1])
        x = ex[:, it]
        r = dynamic_resid(m, y3n, x, s.params, ss)
        J = dynamic_jac(m, y3n, x, s.params, ss)
        r, Matrix{Float64}(J[:, cols]), J
    end
    sim1_lbj(m, endo, exo, periods, dyn, cpa, o["simul.maxit"], o["dynatol.x"], (en, ex) -> _pf_maxerror(m, P, en, ex, periods), _pf_log(s))
end

"`stack_solve_algo` 1 and 6 with the bytecode option: `sim1_lbj.m` with `dynamicmodel` the MEX file's `evaluate` of one period."
function _pf_lbj_bytecode(s::PFSim, endo, exo, ss, periods, block::Bool)
    m, o = s.m, s.o
    has_lag, has_lead = m.info["maximum_endo_lag"] > 0, m.info["maximum_endo_lead"] > 0
    (has_lag && has_lead) || throw(BytecodeError("stack_solve_algo=$(o["stack_solve_algo"]) with the bytecode option on a purely backward, purely forward or static model: " *
                                                  "Dynare runs sim1_purely_*.m there, which JDyn does not port for the bytecode option"))
    block && return solve_block_decomposed_problem(s, endo, exo, ss, periods)      # src/block_decomposed.jl
    function dyn(en, ex, it)
        r, g1, loc = bytecode_evaluate_period(m, en[:, it-1:it+1], Matrix{Float64}(transpose(ex[:, it-1:it+1])), s.params, ss)
        r, g1, nothing
    end
    P = _pf_problem(s, ss)
    exo_t(ex) = Matrix{Float64}(transpose(ex))
    y, ok, err, iter, x = sim1_lbj(m, endo, exo, periods, dyn, nothing, o["simul.maxit"], o["dynatol.x"],
                                   (en, ex) -> _pf_norm_inf(bytecode_residuals(m, en, exo_t(ex), s.params, ss, periods)), _pf_log(s))
    y, ok, err, iter
end
