# Extended path (matlab/ep/extended_path.m, extended_path_initialization.m, extended_path_shocks.m, extended_path_core.m,
# extended_path_homotopy.m, setup_stochastic_perfect_foresight_model_solver.m, setup_integration_nodes.m,
# solve_stochastic_perfect_foresight_model_0.m, ep_problem_0.m, gauss_hermite_weights_and_nodes.m of Dynare 7.2, GPL-3.0-or-later,
# Dynare Team), as a Julia port after pydyn's extended_path.py / extended_path_stoch.py.
#
# * order 0 (Fair-Taylor): in every period the model is solved as a perfect foresight problem over `ep.periods` periods with
#   the realised shock first and the steady state of the exogenous variables afterwards. With Dynare's defaults
#   (`ep.stack_solve_algo = 7`, `ep.solve_algo = 9`) the stacked system is solved by the trust-region algorithm of
#   `dynare_solve` (here on the sparse stacked Jacobian: same iterates); with `ep.stack_solve_algo = 0` and for linear, purely
#   backward and mixed-complementarity problems (`ep.solve_algo = 10`, lmmcp) JDyn's perfect foresight core is used. When it
#   fails, the homotopy of extended_path_homotopy.m (method 2) is tried unless `options_.no_homotopy`.
# * order > 0 with the full tree of future innovations (`ep.stochastic.algo = 0`), integration by Tensor-Gaussian-Quadrature or
#   Unscented, models with maximum lag and lead one.
#
# Refused: calibrated innovations, extended_path_mc.
#
# Julia API: ts, status = extended_path(ws, samplesize; initialconditions=nothing, exogenousvariables=nothing)
# fills `oo_.endo_simul` (`n_endo x (maximum_lag + samplesize)`), `oo_.exo_simul` and `oo_.extended_path.status`.

struct EPError <: Exception
    msg::String
end
Base.showerror(io::IO, e::EPError) = print(io, "EPError: ", e.msg)

# ------------------------------------------------------------------------------------------------ options
"`options_.ep` with Dynare's defaults (default_option_values.m), read from the workspace."
function _ep_options(ws, O::MStruct=ws.options_)
    g(k, d) = (v = _getpath(O, "ep." * k, d); v isa AbstractMatrix && isempty(v) ? d : v)
    b(k, d) = (v = g(k, d); v isa Bool ? v : v != 0)
    (; periods=Int(g("periods", 200)), maxit=Int(g("maxit", 500)), stack_solve_algo=Int(g("stack_solve_algo", 7)),
       solve_algo=Int(g("solve_algo", 9)), innovation_distribution=string(g("innovation_distribution", "gaussian")),
       set_dynare_seed_to_default=b("set_dynare_seed_to_default", true),
       first_order_guess=b("use_first_order_solution_as_initial_guess", false),
       order=Int(g("stochastic.order", 0)), algo=Int(g("stochastic.algo", 0)),
       integration=string(g("stochastic.IntegrationAlgorithm", "Tensor-Gaussian-Quadrature")),
       nodes=Int(g("stochastic.quadrature.nodes", 5)), hybrid_order=Int(g("stochastic.hybrid_order", 0)),
       verbosity=Int(g("verbosity", 0)), use_bytecode=b("use_bytecode", false))
end

# ------------------------------------------------------------------------------------------------ trust region
_ep_finite(x::AbstractArray) = all(isfinite, x)
_ep_finite(x::SparseMatrixCSC) = all(isfinite, nonzeros(x))

"The last sparse factorisation of a search: its symbolic analysis serves the next matrix with the same pattern (UMFPACK's analysis depends on nothing else)."
mutable struct EPFactor
    F::Union{Nothing,SparseArrays.UMFPACK.UmfpackLU{Float64,Int}}
    x::Vector{Float64}
    a::Vector{Float64}                         # work vectors of the dogleg
    b::Vector{Float64}
    slu::Union{Nothing,StackedLU}              # the default mode's solver of the tree (stacked_lu.jl); its pivots serve the following periods of a run too
end
EPFactor(slu=nothing) = EPFactor(nothing, Float64[], Float64[], Float64[], slu)

function _ep_same_pattern(F, A::SparseMatrixCSC)
    cp, rv = SparseArrays.getcolptr(A), rowvals(A)
    (F.m == size(A, 1) && F.n == size(A, 2) && length(F.colptr) == length(cp) && length(F.rowval) == length(rv)) || return false
    @inbounds for i in eachindex(cp); F.colptr[i] == cp[i] - 1 || return false; end
    @inbounds for i in eachindex(rv); F.rowval[i] == rv[i] - 1 || return false; end
    true
end

"`A \\ b` (NaN for a singular matrix); the result is the work vector `fac.x`."
function _ep_solve(fac::EPFactor, A::SparseMatrixCSC, b::Vector{Float64})
    resize!(fac.x, length(b))
    fac.slu !== nothing && !octave_exact() && slu_solve!(fac.x, fac.slu, A, b; check=false) && return fac.x
    try
        F = fac.F
        if F !== nothing && _ep_same_pattern(F, A)
            copyto!(F.nzval, nonzeros(A))
            lu!(F)
        else
            fac.F = nothing
            fac.F = F = lu(A)
        end
        ldiv!(fac.x, F, b)
    catch e
        e isa Union{LinearAlgebra.SingularException,ZeroPivotException,ArgumentError} || rethrow()
        fac.F = nothing
        fill!(fac.x, NaN)
    end
    fac.x
end

"The dogleg of trust_region.m (sparse Jacobian `r`)."
function _ep_dogleg(fac::EPFactor, r::SparseMatrixCSC, b::Vector{Float64}, d::Vector{Float64}, delta::Float64)
    x = _ep_solve(fac, r, b)
    qnorm = _vnorm(d .* x)
    qnorm <= delta && return x
    s = (r' * b) ./ d
    gnorm = _vnorm(s)
    local alpha, sgnorm
    if gnorm > 0
        s = (s ./ gnorm) ./ d
        temp0 = _vnorm(r * s)
        sgnorm = gnorm / (temp0 * temp0)
        if sgnorm < delta
            bnorm = _vnorm(b)
            temp1 = delta / qnorm
            temp2 = sgnorm / delta
            temp0 = bnorm * bnorm * temp2 / (gnorm * qnorm)
            temp0 = temp0 - temp1 * temp2 * temp2 + sqrt((temp0 - temp1)^2 + (1.0 - temp1 * temp1) * (1.0 - temp2 * temp2))
            alpha = temp1 * (1.0 - temp2 * temp2) / temp0
        else
            alpha = 0.0
        end
    else
        alpha = delta / qnorm
        sgnorm = 0.0
    end
    alpha > 0 ? alpha .* x .+ (1.0 - alpha) * min(sgnorm, delta) .* s : min(sgnorm, delta) .* s
end

_ep_safe(f, x) = try f(x) catch e; e isa Union{DomainError,OverflowError,LinearAlgebra.SingularException} ? nothing : rethrow() end

"""
matlab/optimization/trust_region.m (`solve_algo = 9`) on the whole system; `fun(x, jac=true)` returns `(residuals, sparse Jacobian)`,
without the Jacobian for `jac=false`; the residuals are a fresh array, the Jacobian may be the same storage each time. The Jacobian of a
point is computed once, when the search moves there. Returns `(x, errorflag)`.
"""
function _ep_trust_region(fun, x0::Vector{Float64}, tolf, tolx, maxiter, factor=1.0; fac::EPFactor=EPFactor())
    radiusfactor, actualreductionthreshold, relativereductionthreshold = 0.5, 0.001, 0.1
    EPS = eps(Float64)
    x = copy(x0)
    errorflag, it, info, delta, ncsucc, ncslow = true, 1, 0, 0.0, 0, 0
    xinit = copy(x)
    r0 = _ep_safe(fun, x)
    r0 === nothing && return x, true
    fval, fjac = r0
    fnorm = _vnorm(fval)
    (_ep_finite(fval) && _ep_finite(fjac)) || return x, true
    fnorm < tolf && return x, false
    fjacnorm_ = Float64[]
    xnorm = 0.0
    while it <= maxiter && info == 0
        fjacnorm = sqrt.(vec(sum(abs2, fjac; dims=1)))
        if it == 1
            fjacnorm_ = copy(fjacnorm)
            fjacnorm_[fjacnorm .< EPS] .= 1.0
            xnorm = _vnorm(fjacnorm_ .* x)
            delta = xnorm > 0 ? xnorm * factor : factor
        else
            fjacnorm_ = max.(0.1 .* fjacnorm_, fjacnorm)
            xnorm = _vnorm(fjacnorm_ .* x)
        end
        p = _ep_dogleg(fac, fjac, fval, fjacnorm_, delta)
        pnorm = _vnorm(fjacnorm_ .* p)
        xx = x .- p
        xold = copy(x)
        ww = fval .- fjac * p
        r1 = _ep_safe(z -> fun(z, false), xx)
        if r1 === nothing || !_ep_finite(r1[1])
            delta *= radiusfactor
            it += 1
            continue
        end
        fval1 = r1[1]
        fnorm1 = _vnorm(fval1)
        if fnorm1 < tolf
            x = xx
            errorflag = false
            info = 1
            continue
        end
        actualreduction = fnorm1 < fnorm ? 1.0 - (fnorm1 / fnorm)^2 : -1.0
        tt = _vnorm(ww)
        predictedreduction = tt < fnorm ? 1.0 - (tt / fnorm)^2 : 0.0
        ratio = predictedreduction > 0 ? actualreduction / predictedreduction : 0.0
        it == 1 && (delta = min(delta, pnorm))
        if ratio < relativereductionthreshold
            ncsucc = 0
            delta *= radiusfactor
        else
            ncsucc += 1
            if abs(ratio - 1.0) < relativereductionthreshold
                delta = pnorm / radiusfactor
            elseif ratio >= radiusfactor || ncsucc > 1
                delta = max(delta, pnorm / radiusfactor)
            end
        end
        moved = ratio > 1e-4
        if moved
            x = xx
            fval = fval1
            xnorm = _vnorm(fjacnorm_ .* x)
            fnorm = fnorm1
        end
        ncslow += 1
        actualreduction >= actualreductionthreshold && (ncslow = 0)
        it += 1
        if it == maxiter
            info = 2; x = copy(xinit)
            continue
        end
        if delta < tolx * xnorm
            info = 3; x = copy(xinit); errorflag = true
            continue
        end
        if tolx > 0 && max(0.1 * delta, pnorm) <= 10 * eps(xnorm) * xnorm
            info = 5; x = copy(xinit); errorflag = true
            continue
        end
        if ncslow == 15
            info = 4; x = copy(xinit); errorflag = true
            continue
        end
        moved || continue                                     # the Jacobian at `x` is the one we have
        fjac0 = fjac
        r2 = _ep_safe(fun, x)
        if r2 === nothing || !_ep_finite(r2[2])
            x = xold
            fjac = r2 !== nothing && r2[2] === fjac0 || r2 === nothing ? fun(x)[2] : fjac0       # shared storage: evaluated again
            delta *= radiusfactor
            continue
        end
        fjac = r2[2]
    end
    x, errorflag
end

# ------------------------------------------------------------------------------------------------ state of a run
mutable struct EPState
    ws::Any
    m::Model
    ep::Any
    o::Dict{String,Any}
    params::Vector{Float64}
    ss::Vector{Float64}
    xss::Vector{Float64}
    P::PFStacked
    sim::PFSim
    periods::Int
    no_homotopy::Bool
end

function _ep_state(ws, ep, ss, xss; periods=ep.periods)
    m = ws.model
    O = deepcopy(ws.options_)
    o = _pfo_options(m, O, false)
    o["simul.maxit"] = ep.maxit
    o["stack_solve_algo"] = ep.stack_solve_algo
    o["solve_algo"] = ep.solve_algo                    # options_.solve_algo = ep.solve_algo (extended_path_core.m): read by the bytecode MEX file
    ep.solve_algo == 10 && (o["lmmcp.status"] = true)
    params = Vector{Float64}(m.params)
    sim = PFSim(m, params, o, zeros(m.n_endo, 0), zeros(m.n_exo, 0), ss, xss, nothing, nothing, false)
    nh = _optb(ws, "no_homotopy", false)
    EPState(ws, m, ep, o, params, ss, xss, PFStacked(m, params, ss), sim, periods, nh)
end

# perfect_foresight_solver_core as extended_path_core.m calls it: endo n x rows, exo nx x rows. Returns (endo, success).
function _ep_core0(E::EPState, endo::Matrix{Float64}, exo::Matrix{Float64}, periods::Int)
    m, o = E.m, E.o
    n = m.n_endo
    lag = Int(m.info["maximum_lag"])
    two_sided = m.info["maximum_endo_lag"] > 0 && m.info["maximum_endo_lead"] > 0
    linear = get(o, "linear", false) === true || o["linear_approximation"]
    if !uses_bytecode(m) && !uses_block(m) && E.ep.stack_solve_algo == 7 && E.ep.solve_algo == 9 && two_sided && !linear && !o["lmmcp.status"]
        y0, yT = _pf_boundaries(m, endo, periods)
        X = exo[:, lag+1:lag+periods]
        fun = function (z, jac=true)
            res, A = evaluate!(E.P, reshape(z, n, periods), y0, yT, X, jac)
            jac || return copy(res), nothing
            copy(res), SparseMatrixCSC(A.m, A.n, copy(A.colptr), copy(A.rowval), copy(A.nzval))
        end
        z = vec(endo[:, lag+1:lag+periods])
        tolf, tolx = o["dynatol.f"], o["dynatol.x"]
        f0 = _ep_safe(zz -> evaluate!(E.P, reshape(zz, n, periods), y0, yT, X, false)[1], z)
        err = true
        if f0 !== nothing && all(isfinite, f0) && maximum(abs, f0) < tolf
            err = false
        else
            refuse_numerical_jacobian(m, "extended_path (ep.solve_algo=9)")
            z, err = _ep_trust_region(fun, copy(z), tolf, tolx, E.ep.maxit, get(o, "trust_region_initial_step_bound_factor", 1.0))
        end
        out = copy(endo)
        out[:, lag+1:lag+periods] = reshape(z, n, periods)
        return out, (!err) && all(isfinite, z)
    end
    # every other ep.stack_solve_algo goes through perfect_foresight_solver_core as Dynare's extended_path_core.m calls it (src/perfect_foresight.jl:
    # 0/2/3 Newton, 1/6 LBJ, 7 solve_stacked_problem.m with ep.solve_algo, 4/5 Dynare's "Invalid value" error, 8-10 refused)
    y, success, _, _ = _pf_core(E.sim, endo, exo, E.ss, E.xss, periods)
    y, success === true
end

# extended_path_homotopy.m for order 0
function _ep_homotopy0(E::EPState, endo::Matrix{Float64}, exo::Matrix{Float64}, periods::Int, method::Int=2)
    ss, xss = E.ss, E.xss
    endo0 = copy(endo)
    noconv = true
    info = false
    if method in (1, 2)
        iteration, weight, maxiter = 0, 0.1, 100
        increase_flag, increase_factor, decrease_factor = false, 1.2, 1.1
        state = fill(false, 5)
        oldweight = weight
        while noconv
            iteration += 1
            e = copy(endo)
            e[:, 1] = ss .+ weight .* (endo0[:, 1] .- ss)
            x = weight .* exo .+ (1 - weight) .* xss
            new, success = _ep_core0(E, e, x, periods)
            flag = success
            state = vcat(flag, state[1:end-1])
            if flag
                if weight == 1
                    noconv = false
                    break
                end
                if all(state)
                    increase_factor = 1 + (increase_factor - 1) * 1.1
                    state = fill(false, 5)
                end
                oldweight = weight
                weight = min(weight * increase_factor, 1.0)
                increase_flag = true
                endo = new
            else
                weight = increase_flag ? oldweight + (weight - oldweight) / 100 : min(weight / decrease_factor, 1.0)
            end
            iteration > maxiter && break
            weight < 1e-9 && break
        end
        info = !noconv
    end
    if method == 3 || (method == 2 && noconv)
        method == 2 && (endo = endo0)
        weights = collect(0:1000) ./ 1000
        noconv, index = true, 1
        while noconv
            weight = weights[index]
            x = weight .* exo .+ (1 - weight) .* xss
            new, success = _ep_core0(E, endo, x, periods)
            if success
                if weight == 1
                    noconv = false
                    continue
                end
                index += 1
                endo = new
            else
                break
            end
        end
        info = !noconv
    end
    info, endo
end

# ------------------------------------------------------------------------------------------------ integration nodes
const _GH_WARNED = Ref(false)
function _ep_gauss_hermite(n::Int)
    n == 1 && return [0.0], [1.0]
    if !_GH_WARNED[]
        _GH_WARNED[] = true
        @warn "Gauss-Hermite nodes and weights: the eigenvalues and eigenvectors of the Jacobi matrix are computed by LAPACK's MRRR routine for symmetric tridiagonal matrices (Julia's eigen(SymTridiagonal)); Dynare's gauss_hermite_weights_and_nodes.m calls eig on the full matrix (dsyev). Both give the same nodes and weights to rounding, but not bit for bit"
    end
    b = sqrt.((1:n-1) ./ 2)
    E = eigen(SymTridiagonal(zeros(n), collect(Float64, b)))
    idx = sortperm(E.values)
    sqrt(2.0) .* E.values[idx], (E.vectors[1, idx]) .^ 2
end

"setup_integration_nodes.m: `(nodes, weights)` for the `n` shocks with a positive variance; `Omega` is the upper Cholesky factor."
function _ep_integration_nodes(algorithm::AbstractString, nodes_per_shock::Int, Omega::AbstractMatrix)
    n = size(Omega, 1)
    if algorithm == "Tensor-Gaussian-Quadrature"
        n == 0 && return zeros(1, 0), [1.0]
        nodes0, weights0 = _ep_gauss_hermite(nodes_per_shock)
        N0 = repeat(nodes0, 1, n) * Omega
        q = length(weights0)
        nn = q^n
        nodes = Matrix{Float64}(undef, nn, n)
        w = ones(nn)
        for i in 1:n
            rep = q^(i - 1)
            for r in 1:nn
                k = (div(r - 1, rep) % q) + 1
                nodes[r, i] = N0[k, i]
                w[r] *= weights0[k]
            end
        end
        return nodes, w
    elseif algorithm == "Unscented"
        k = 3.0
        C = sqrt(n + k) .* permutedims(Omega)
        nodes = n == 0 ? zeros(1, 0) : vcat(zeros(1, n), -C, C)
        weights = vcat(k / (n + k), fill(1.0 / (2 * (n + k)), 2n))
        return nodes, weights
    elseif algorithm == "Stroud-Cubature-3"
        nodes0, weights0 = _ep_stroud(n, 3)
        return permutedims(permutedims(Omega) * nodes0), weights0 ./ sum(weights0)
    elseif algorithm == "Stroud-Cubature-5"
        if n == 1       # exactly setup_integration_nodes.m: warning, then gauss_hermite_weights_and_nodes(3) with nodes = nodes*pfm.Omega (the weights are not renormalised)
            @warn "Stroud-Cubature-5 is not defined for a single shock, falling back to Gaussian quadrature with 3 nodes."
            nodes0, weights0 = _ep_gauss_hermite(3)
            return reshape(nodes0, :, 1) * Omega, weights0
        end
        nodes0, weights0 = _ep_stroud(n, 5)
        return permutedims(permutedims(Omega) * nodes0), weights0 ./ sum(weights0)
    end
    throw(EPError("Stochastic extended path:: Unknown integration algorithm $(algorithm)!"))
end

"cubature_with_gaussian_weight.m (method 'Stroud'): `(nodes (d x m), weights (m))` of the cubature of order `n` (3 or 5)."
function _ep_stroud(d::Int, n::Int)
    if n == 3
        return sqrt(d) .* hcat(Matrix{Float64}(I, d, d), -Matrix{Float64}(I, d, d)), fill(1.0 / (2d), 2d)
    end
    n == 5 || throw(EPError("cubature_with_gaussian_weight:: Cubature (Stroud tables) is not yet implemented with n = $(n)!"))
    r, s = sqrt(d + 2), sqrt((d + 2) / 2)
    m = 2d^2 + 1
    A, B, C = 2 / (n + 2), (4 - d) / (2 * (n + 2)^2), 1 / (n + 2)^2
    nodes, weights = zeros(d, m), zeros(m)
    weights[1] = A
    skip = 1
    nodes[:, skip+1:skip+d] = r * Matrix{Float64}(I, d, d); weights[skip+1:skip+d] .= B; skip += d
    nodes[:, skip+1:skip+d] = -r * Matrix{Float64}(I, d, d); weights[skip+1:skip+d] .= B; skip += d
    for i in 1:d-1, j in i+1:d
        ei = zeros(d); ei[i] = 1.0
        ej = zeros(d); ej[j] = 1.0
        e = zeros(d, 4)
        e[:, 1] = ei + ej; e[:, 2] = ei - ej; e[:, 3] = -e[:, 2]; e[:, 4] = -e[:, 1]
        nodes[:, skip+1:skip+4] = s * e
        weights[skip+1:skip+4] .= C
        skip += 4
    end
    nodes, weights
end

# ---- work arrays of the tree problems: the equations are evaluated at every node and period of every iteration, so nothing is allocated per node
mutable struct EPWork
    z::Vector{Float64}                         # [y(-1), y, y(+1)]
    xi::Vector{Float64}
    tr::Vector{Float64}
    tg::Vector{Float64}
    r0::Vector{Float64}
    r::Vector{Float64}                         # residuals in the order `eqi`
    v::Vector{Float64}
    pe::Vector{Int}                            # inverse of eqi
    g1r::Vector{Int}
    g1c::Vector{Int}
    cols::Vector{Int}
    I::Vector{Int}                             # triplets
    K::Vector{Int}
    V::Vector{Float64}
    Y::Matrix{Float64}
    res::Array{Float64,3}
    klast::Vector{Int}
    rptr::Vector{Int}
    cval::Vector{Int}
    nval::Vector{Float64}
    cp::Vector{Int}                            # the sparse Jacobian's own arrays (one Jacobian is alive at a time)
    rv::Vector{Int}
    nz::Vector{Float64}
    fac::EPFactor
    lastI::Vector{Int}                         # the triplets' positions of the last Jacobian and where each entry went in it
    lastK::Vector{Int}
    dest::Vector{Int}
end

function EPWork(m::Model, eqi::Vector{Int}, rows::Int, W::Int, P::Int, dimension::Int)
    f, n = m.fns, m.n_endo
    EPWork(zeros(3n), zeros(m.n_exo), _tmp(f.dyn_tmp[1]), _tmp(f.dyn_tmp[1] + f.dyn_tmp[2]), zeros(n), zeros(n), zeros(length(f.g1_rows)),
           invperm(eqi), Vector{Int}(f.g1_rows), Vector{Int}(f.g1_cols), Int[], Int[], Int[], Float64[], zeros(rows, W), zeros(n, P, W),
           zeros(Int, dimension), zeros(Int, dimension + 1), Int[], Float64[], Int[], Int[], Float64[], EPFactor(StackedLU(n, true)), Int[], Int[], Int[])
end

# ------------------------------------------------------------------------------------------------ the full tree
mutable struct EPTree
    m::Model
    params::Vector{Float64}
    ss::Vector{Float64}
    n::Int
    order::Int
    periods::Int
    pos::Vector{Int}
    nodes::Matrix{Float64}
    weights::Vector{Float64}
    nnodes::Int
    W::Int
    S::Int
    dimension::Int
    Ap0::Vector{Int}
    As0::Vector{Int}
    Af0::Vector{Int}
    at_j::Vector{Int}                          # the place of every column of the Jacobian in i_cols_j, i_cols_1, i_cols_T (0: not there)
    at_1::Vector{Int}
    at_T::Vector{Int}
    icA::Vector{Int}
    upd_r::Vector{Int}
    upd_y::Vector{Int}
    nblocks1::Int
    algo::Int                                  # 0: the full tree (ep_problem_0), 1: the sparse tree (ep_problem_1)
    hyb::Union{Nothing,Vector{Float64}}        # h_correction of the hybrid stochastic extended path (declaration order)
    eqi::Vector{Int}                           # M_.dynamic_mcp_equations_reordering (identity without complementarity conditions)
    work::EPWork
end

function EPTree(m::Model, params, ss, Sigma_e, order::Int, periods::Int, nodes::Matrix{Float64}, weights::Vector{Float64};
                algo::Int=0, hyb=nothing, reorder::Bool=true)
    n = m.n_endo
    eqi = reorder && has_complementarity(m) ? complementarity_conditions(m)[3] : collect(1:n)
    (m.info["maximum_lag"] == 1 && m.info["maximum_lead"] == 1) ||
        throw(Unsupported("the stochastic extended path for models whose maximum lag or lead differs from one", "feature"))
    L = m.lead_lag_incidence .> 0                                       # n x 3
    all(L[:, 2]) || throw(Unsupported("the stochastic extended path when a variable does not appear at the current period", "feature"))
    pos = findall(>(0), diag(Sigma_e))
    k0 = findfirst(i -> sum(abs, nodes[i, :]) < 1e-12, 1:size(nodes, 1))
    k0 === nothing && throw(EPError("solve_stochastic_perfect_foresight_model_0: there is no node equal to zero"))
    perm = vcat(k0, setdiff(1:length(weights), k0))
    nodes, weights = nodes[perm, :], weights[perm]
    nn = length(weights)
    algo in (0, 1) || throw(EPError("get_block_world_nbr: This case is not supposed to happen. Please contact the developers."))
    W = algo == 0 ? nn^order : 1 + (nn - 1) * order
    periods > order || throw(EPError("ep.periods ($periods) must exceed the order ($order) of the stochastic extended path"))
    flat = findall(vec(L))
    nyp, nyf = count(L[:, 1]), count(L[:, 3])
    S = sum(nn^i for i in 0:order-1)
    dimension = algo == 0 ? n * (S + (periods - order) * W) : n * (order + (nn - 1) * (order - 1) * order ÷ 2 + (periods - order) * W)
    dimension > 3_000_000 && throw(Unsupported("the tree of future innovations has $dimension unknowns ($nn nodes per period, order $order, $periods periods): too large", "feature"))
    icA = vcat(findall(L[:, 1]), findall(L[:, 2]) .+ W * n, findall(L[:, 3]) .+ 2 * W * n)
    upd_r = zeros(Int, dimension); upd_y = zeros(Int, dimension)
    upd_r[1:n] = 1:n
    upd_y[1:n] = n .+ (1:n)
    i1, i2, n1, n2 = n + 1, 2n, n + 1, 2n
    for i in 2:periods
        for j in 1:(algo == 0 ? nn^min(i - 1, order) : 1 + (nn - 1) * min(i - 1, order))
            upd_r[i1:i2] = (n1:n2) .+ (j - 1) * n * periods
            upd_y[i1:i2] = (n1:n2) .+ n .+ (j - 1) * n * (periods + 2)
            i1 = i2 + 1
            i2 += n
        end
        n1 = n2 + 1
        n2 += n
    end
    places(cols) = (p = zeros(Int, 3n); foreach(((k, c),) -> p[c] = k, enumerate(cols)); p)
    EPTree(m, Vector{Float64}(params), Vector{Float64}(ss), n, order, periods, pos, nodes, weights, nn, W, S, dimension,
           flat[1:nyp], flat[nyp+1:nyp+n], flat[nyp+n+1:nyp+n+nyf] .- n,
           places(flat), places(findall(vec(L[:, 2:3])) .+ n), places(findall(vec(L[:, 1:2]))), icA, upd_r, upd_y, sum(nn^i for i in 0:order), algo, hyb === nothing ? nothing : Vector{Float64}(hyb), eqi,
           EPWork(m, eqi, n * (periods + 2), W, periods, dimension))
end

"Residuals (`w.r`) and, with `jac`, the non-zeros of the Jacobian (`w.v`) of the dynamic model at `w.z`, `w.xi`; NaN where Julia's real arithmetic has no value."
function _ep_node!(w::EPWork, m::Model, params, ss, eqi, jac::Bool)
    f = m.fns
    r0, n = w.r0, length(eqi)
    fill!(r0, 0.0)
    ok = true
    if jac                                     # the Jacobian's temporary terms begin with those of the residuals
        fill!(w.v, 0.0)
        try
            Base.invokelatest(_direct(f.dyn_g1_tt), w.tg, w.z, w.xi, params, ss)
            Base.invokelatest(_direct(f.dyn_g1), w.tg, w.v, w.z, w.xi, params, ss)
            Base.invokelatest(_direct(f.dyn_resid), w.tg, r0, w.z, w.xi, params, ss)
        catch e
            e isa DomainError || rethrow()
            fill!(w.v, NaN); fill!(r0, 0.0)
            ok = false
        end
    end
    if !jac || !ok
        try
            Base.invokelatest(_direct(f.dyn_resid_tt), w.tr, w.z, w.xi, params, ss)
            Base.invokelatest(_direct(f.dyn_resid), w.tr, r0, w.z, w.xi, params, ss)
        catch e
            e isa DomainError || rethrow()
            fill!(r0, NaN)
        end
    end
    @inbounds for i in 1:n
        w.r[i] = r0[eqi[i]]
    end
    nothing
end

"`w.z[at+1:at+n] = Y[row+1:row+n, col]`, plus `h`."
function _ep_take!(w::EPWork, at::Int, row::Int, col::Int, n::Int, h=nothing)
    z, Y = w.z, w.Y
    @inbounds for i in 1:n
        z[at+i] = h === nothing ? Y[row+i, col] : Y[row+i, col] + h[i]
    end
end

"The period's innovations: row `t` of `x`, or a node of the integration rule for the stochastic ones (`pos`)."
function _ep_shocks!(w::EPWork, x::Matrix{Float64}, t::Int, pos=nothing, nodes=nothing, k::Int=0)
    @inbounds for j in eachindex(w.xi)
        w.xi[j] = x[t, j]
    end
    if pos !== nothing
        @inbounds for (i, p) in enumerate(pos)
            w.xi[p] = nodes[k, i]
        end
    end
end

"The columns of a block of the stacked Jacobian: `(indices, shift)` pairs one after the other."
function _ep_cols!(w::EPWork, parts...)
    empty!(w.cols)
    for (c, s) in parts, j in c
        push!(w.cols, j + s)
    end
    w.cols
end

"""
Adds `weight` times the columns `jcols` of the node's Jacobian at the rows `row+1:row+n` and the columns `w.cols` (`before`: a product that underflows to zero
is left out). `at[c]` is the place of column `c` in `jcols`, or 0.
"""
function _ep_put!(w::EPWork, row::Int, at::Vector{Int}, weight::Float64=1.0, before::Bool=false)
    v, g1r, g1c, pe, cols, m = w.v, w.g1r, w.g1c, w.pe, w.cols, length(at)
    I, K, V = w.I, w.K, w.V
    @inbounds for k in eachindex(v)
        c = g1c[k]
        c > m && continue
        q = at[c]
        q == 0 && continue
        x = v[k]
        before && (x = weight * x)
        x == 0 && continue
        push!(I, row + pe[g1r[k]]); push!(K, cols[q]); push!(V, before ? x : weight * x)
    end
end

"`sparse(I, K, V, dim, dim)` with the work arrays kept, and the places of the entries if the positions are those of the last call."
function _ep_sparse(w::EPWork, dim::Int)
    nz = length(w.V)
    if w.lastI == w.I && w.lastK == w.K && length(w.cp) == dim + 1
        z, V, dest = w.nz, w.V, w.dest
        fill!(z, 0.0)
        @inbounds for k in 1:nz; z[dest[k]] += V[k]; end
        return SparseMatrixCSC(dim, dim, w.cp, w.rv, z)
    end
    resize!(w.cval, nz); resize!(w.nval, nz)
    resize!(w.cp, dim + 1)
    A = SparseArrays.sparse!(w.I, w.K, w.V, dim, dim, +, w.klast, w.rptr, w.cval, w.nval, w.cp, w.rv, w.nz)
    copy!(w.lastI, w.I); copy!(w.lastK, w.K); resize!(w.dest, nz)
    cp, rv = SparseArrays.getcolptr(A), rowvals(A)
    @inbounds for k in 1:nz
        c = w.K[k]
        w.dest[k] = searchsortedfirst(rv, w.I[k], cp[c], cp[c+1] - 1, Base.Order.Forward)
    end
    A
end

# ep_problem_0.m: residuals and (with `jac`) Jacobian at the unknowns `y`. `endo_simul` is n x (periods+2), `x` is (periods+2) x n_exo.
function _ep_problem0(T::EPTree, y::Vector{Float64}, endo_simul::Matrix{Float64}, x::Matrix{Float64}, jac::Bool=true)
    m, n, order, P, nn, W, w = T.m, T.n, T.order, T.periods, T.nnodes, T.W, T.work
    params, ss, nodes, weights, eqi, hyb = T.params, T.ss, T.nodes, T.weights, T.eqi, T.hyb
    Y, res = w.Y, w.res
    for j in 1:W
        copyto!(view(Y, :, j), endo_simul)
    end
    Y[T.upd_y] .= y
    empty!(w.I); empty!(w.K); empty!(w.V)
    fill!(res, 0.0)
    row = 0                                    # rows done
    ap = as = af = 0                           # shifts of the column indices of y(-1), y, y(+1)
    for i in 1:order+1
        i_w_p = 1
        p0, s0, f0 = (i - 1) * n, i * n, (i + 1) * n
        for j in 1:nn^(i-1)
            if i > 1
                _ep_shocks!(w, x, i + 1, T.pos, nodes, mod(j - 1, nn) + 1)
            else
                _ep_shocks!(w, x, i + 1)
            end
            for k in 1:(i <= order ? nn : 1)
                tree = i <= order
                _ep_take!(w, 0, p0, i_w_p, n)
                _ep_take!(w, n, s0, j, n)
                _ep_take!(w, 2n, f0, tree ? (j - 1) * nn + k : j, n, hyb !== nothing && tree && i == order ? hyb : nothing)
                _ep_node!(w, m, params, ss, eqi, jac)
                wk = tree ? weights[k] : 1.0
                if jac
                    if i == 1
                        _ep_cols!(w, (T.As0, as - n), (T.Af0, af)); _ep_put!(w, row, T.at_1, wk, tree)
                    else
                        _ep_cols!(w, (T.Ap0, ap), (T.As0, as), (T.Af0, af)); _ep_put!(w, row, T.at_j, wk, tree)
                    end
                end
                @inbounds for e in 1:n
                    res[e, i, j] = tree ? res[e, i, j] + wk * w.r[e] : w.r[e]
                end
                af += n
            end
            row += n
            mod(j, nn) == 0 && (i_w_p += 1)
            if i > 1
                mod(j, nn) == 0 && (ap += n)
                as += n
            end
        end
    end
    _ep_tail!(T, x, jac, order, row, n * T.S)
    vec(res)[T.upd_r], jac ? _ep_sparse(w, T.dimension) : nothing
end

"The periods after the tree has stopped branching: every world goes on by itself."
function _ep_tail!(T::EPTree, x::Matrix{Float64}, jac::Bool, order::Int, row::Int, col::Int)
    m, n, P, W, w = T.m, T.n, T.periods, T.W, T.work
    for j in 1:W
        offset_c, offset_r = col + (j - 1) * n, row + (j - 1) * n
        for i in order+2:P
            _ep_take!(w, 0, (i - 1) * n, j, 3n)
            _ep_shocks!(w, x, i + 1)
            _ep_node!(w, m, T.params, T.ss, T.eqi, jac)
            if jac
                _ep_cols!(w, (T.icA, offset_c))
                _ep_put!(w, offset_r, i == P ? T.at_T : T.at_j)
            end
            @inbounds for e in 1:n
                w.res[e, i, j] = w.r[e]
            end
            offset_c += W * n
            offset_r += W * n
        end
    end
end

# ep_problem_1.m: the sparse tree (after the first period one extra world per node of the first `order` periods). `endo_simul` is
# n x (periods+2) (its first column is the initial condition), `x` is (periods+2) x n_exo.
function _ep_problem1(T::EPTree, y::Vector{Float64}, endo_simul::Matrix{Float64}, x::Matrix{Float64}, jac::Bool=true)
    m, n, order, P, N, W, w = T.m, T.n, T.order, T.periods, T.nnodes, T.W, T.work
    params, ss, nodes, weights, hyb, eqi, pos = T.params, T.ss, T.nodes, T.weights, T.hyb, T.eqi, T.pos
    Y, res = w.Y, w.res
    fill!(Y, 0.0)
    Y[1:n, 1] = view(endo_simul, :, 1)
    Y[end-n+1:end, :] .= ss
    Y[T.upd_y] .= y
    empty!(w.I); empty!(w.K); empty!(w.V)
    fill!(res, 0.0)
    row, as = 0, 0
    for i in 1:order+1
        p0, s0, f0 = (i - 1) * n, i * n, (i + 1) * n
        for j in 1:(1+(N-1)*(i-1))
            if i <= order && j == 1
                for k in 1:N
                    ap = n * (i - 2 + (N - 1) * ((i - 2) * (i - 3) ÷ 2))
                    af = k == 1 ? n * (i - 1 + (N - 1) * (i * (i - 1) ÷ 2)) : n * (i - 1 + (N - 1) * (i * (i - 1) ÷ 2) + (i - 1) * (N - 1) + k - 1)
                    i > 1 ? _ep_shocks!(w, x, i + 1, pos, nodes, k) : _ep_shocks!(w, x, i + 1)
                    _ep_take!(w, 0, p0, 1, n)
                    _ep_take!(w, n, s0, 1, n)
                    _ep_take!(w, 2n, f0, k == 1 ? 1 : (N - 1) * (i - 1) + k, n, hyb !== nothing && (k > 1 || i == order) ? hyb : nothing)
                    _ep_node!(w, m, params, ss, eqi, jac)
                    if jac
                        if i == 1
                            _ep_cols!(w, (T.As0, as - n), (T.Af0, af)); _ep_put!(w, row, T.at_1, weights[k])
                        else
                            _ep_cols!(w, (T.Ap0, ap), (T.As0, as), (T.Af0, af)); _ep_put!(w, row, T.at_j, weights[k])
                        end
                    end
                    @inbounds for e in 1:n
                        res[e, i, 1] += weights[k] * w.r[e]
                    end
                end
            else
                branch = j > 1 + (N - 1) * (i - 2)
                ap = n * (i - 2 + (N - 1) * ((i - 2) * (i - 3) ÷ 2) + (branch ? 0 : j - 1))
                af = n * (i + (N - 1) * (i * (i - 1) ÷ 2) + j - 2)
                branch ? _ep_shocks!(w, x, i + 1, pos, nodes, j - (N - 1) * (i - 2)) : _ep_shocks!(w, x, i + 1)
                _ep_take!(w, 0, p0, branch ? 1 : j, n)
                _ep_take!(w, n, s0, j, n)
                _ep_take!(w, 2n, f0, j, n)
                _ep_node!(w, m, params, ss, eqi, jac)
                if jac
                    _ep_cols!(w, (T.Ap0, ap), (T.As0, as), (T.Af0, af)); _ep_put!(w, row, T.at_j)
                end
                @inbounds for e in 1:n
                    res[e, i, j] = w.r[e]
                end
            end
            row += n
            i > 1 && (as += n)
        end
    end
    _ep_tail!(T, x, jac, order, row, n * (order + (N - 1) * ((order - 1) * order ÷ 2)))
    vec(res)[T.upd_r], jac ? _ep_sparse(w, T.dimension) : nothing
end

"solve_stochastic_perfect_foresight_model_0.m: `(errorflag, endo_simul, y)`; only the second column of `endo_simul` is updated."
function _ep_solve_tree(T::EPTree, endo_simul::Matrix{Float64}, exo::Matrix{Float64}, y::Union{Nothing,Vector{Float64}}, o, maxit::Int, mcp=nothing; algo::Int=9)
    n = T.n
    y === nothing && (y = repeat(T.ss, T.dimension ÷ n))
    tolf, tolx = o["dynatol.f"], o["dynatol.x"]
    fun = T.algo == 0 ? ((z, jac=true) -> _ep_problem0(T, z, endo_simul, exo, jac)) : ((z, jac=true) -> _ep_problem1(T, z, endo_simul, exo, jac))
    f0 = mcp === nothing && algo == 9 ? _ep_safe(z -> fun(z, false)[1], y) : nothing
    ynew, err = y, true
    if mcp !== nothing                 # ep.solve_algo = 10: dynare_solve.m runs lmmcp with the bounds of every block of unknowns
        K = T.dimension ÷ n
        g = (z, jac) -> (r = fun(z, jac); (r[1], r[2] === nothing ? nothing : copy(r[2])))
        ynew, _, flag, _ = lmmcp(g, y, repeat(mcp[1], K), repeat(mcp[2], K); tolfun=get(o, "lmmcp.tolfun", nothing),
                                 maxiter=get(o, "lmmcp.maxiter", 500))
        err = !(flag == 1 && all(isfinite, ynew))
    elseif algo != 9                   # dynare_solve.m with the other algorithms, on the sparse system of the tree
        ynew, ok, = _dynare_solve(z -> fun(z, false)[1], z -> copy(fun(z)[2]), copy(y); tolf=tolf, tolx=tolx, maxit=maxit, algo=algo, rng=dynare_rng(T.m),
                                  bugs=_model_replicate_bugs(T.m), ilu=_steady_ilu(T.m), warn=msg -> warn_once(T.m, msg), flags=solve_flags(T.m))
        err = !ok
    elseif f0 !== nothing && all(isfinite, f0) && maximum(abs, f0) < tolf
        err = false
    else
        refuse_numerical_jacobian(T.m, "the stochastic extended path (ep.solve_algo=9)")
        ynew, err = _ep_trust_region(fun, copy(y), tolf, tolx, maxit, get(o, "trust_region_initial_step_bound_factor", 1.0); fac=T.work.fac)
    end
    out = copy(endo_simul)
    out[:, 2] = ynew[1:n]
    err, out, ynew
end

# ------------------------------------------------------------------------------------------------ the loop
"""
    extended_path(ws, samplesize; initialconditions=nothing, exogenousvariables=nothing, options=ws.options_) -> (endo, exo, status)

extended_path.m. `endo` is `n_endo x (maximum_lag + samplesize)` (`ts.data'`), `exo` the rows of `oo_.exo_simul`
(`(maximum_lag + samplesize) x n_exo`). `initialconditions` is a vector of the endogenous variables, `exogenousvariables`
a `samplesize x n_exo` matrix of innovations.
"""
function extended_path(ws::DynareWorkspace, samplesize::Integer; initialconditions=nothing, exogenousvariables=nothing,
                       options::MStruct=ws.options_, oo::MStruct=ws.oo_, reseed::Bool=true)
    m = ws.model
    _apply_matlab_options!(ws)
    ep0 = _ep_options(ws, options)
    n, nx = m.n_endo, m.n_exo
    lag, lead = Int(m.info["maximum_lag"]), Int(m.info["maximum_lead"])
    lag == 0 && throw(EPError("(Stochastic) Extended path is not supported for purely forward-looking models."))
    ep = ep0
    if lead == 0
        ep.order > 0 && throw(EPError("Stochastic extended path does not support purely backward-looking models."))
        ep = merge(ep, (; periods=1))
    end
    n_exo_det(m) == 0 || throw(EPError("Extended path does not support varexo_det."))
    ep.order > 0 && uses_bytecode(m) && throw(EPError("extended path: order > 0 is not compatible with bytecode option."))
    ep.order > 0 && uses_block(m) && throw(EPError("extended path: order > 0 is not compatible with block option."))
    uses_bytecode(m) && ep.stack_solve_algo == 7 && !_model_replicate_bugs(m) &&          # (Dynare warns and returns paths of NaN)
        throw(EPError("extended_path with model(bytecode): the bytecode solver has no stack_solve_algo = 7, the default of extended_path. Write options_.ep.stack_solve_algo = 0; " *
                      "before the command, or leave out bytecode"))
    ep.hybrid_order < 0 && throw(EPError("extended_path: options_.ep.stochastic.hybrid_order must be non-negative"))
    ep.hybrid_order == 1 && @warn "extended_path:: hybrid=1 is equivalent to hybrid=0 (option value must be an integer greater than 1 to be effective)."
    ep.algo in (0, 1) || throw(EPError("extended_path_core: unknown ep.stochastic.algo = $(ep.algo)"))
    (ep.innovation_distribution in ("gaussian", "calibrated")) ||
        throw(EPError("extended_path:: $(ep.innovation_distribution) distribution for the structural innovations is not (yet) implemented!"))
    ep.innovation_distribution == "calibrated" && throw(Unsupported("ep.innovation_distribution = calibrated", "feature"))
    ss = let s = get(oo, "steady_state", nothing); s isa AbstractArray && length(s) == n ? Float64.(vec(s)) : throw(EPError("oo_.steady_state is empty: run steady first")) end
    xss = let s = get(oo, "exo_steady_state", nothing); s isa AbstractArray && length(s) == nx ? Float64.(vec(s)) : zeros(nx) end
    # extended_path_initialization.m
    y0 = if initialconditions === nothing || (initialconditions isa AbstractArray && isempty(initialconditions))
        h = ws.M_.endo_histval
        (h isa AbstractArray && length(h) == n) ? Float64.(vec(h)) : copy(ss)
    else
        Float64.(vec(initialconditions))
    end
    # the first-order solution as the starting path of every period (extended_path_core.m: simult_ from the current state with the period's shocks)
    guess = nothing
    if ep.first_order_guess
        _getpath(options, "loglinear", false) == true && throw(Unsupported("extended_path(use_first_order_solution) with loglinear", "feature"))
        sol = first_order(m; ys=copy(ss), params=copy(m.params))
        guess = as_dr(sol)
        _store_dr!(oo, guess, n; sol=sol)
        oo.dr.eigval = _eigcol(sol.eigenvalues)
    end
    ep.set_dynare_seed_to_default && reseed && set_dynare_seed!(ws, "default")
    pos = findall(>(0), diag(m.Sigma_e))
    Omega = isempty(pos) ? zeros(0, 0) : Matrix(cholesky(Symmetric(m.Sigma_e[pos, pos])).U)
    if exogenousvariables !== nothing && !(exogenousvariables isa AbstractArray && isempty(exogenousvariables)) &&
       ep.innovation_distribution == "gaussian" && any(!iszero, xss)
        throw(EPError("extended_path: a Gaussian innovation_distribution is incompatible with non-mean 0 exogenous variables."))
    end
    # extended_path_shocks.m
    T = Int(samplesize)
    shocks = zeros(T, nx)
    if exogenousvariables === nothing || (exogenousvariables isa AbstractArray && isempty(exogenousvariables))
        size(skew_table(m), 1) > 0 && _warn_skewness_ignored(m, "extended_path")
        if !isempty(pos)
            R = dynare_rng(ws)
            Z = Matrix{Float64}(undef, length(pos), T)
            randn!(R, Z)
            shocks[:, pos] = permutedims(permutedims(Omega) * Z)
        end
    else
        shocks = Matrix{Float64}(exogenousvariables)
        size(shocks, 2) == nx || throw(EPError("extended_path: the exogenous variables must have $nx columns"))
        size(shocks, 1) >= T || throw(EPError("extended_path: the exogenous variables must have at least $T rows"))
    end
    rows = lag + ep.periods + lead
    exo_full = repeat(xss', rows, 1)                       # rows x nx
    paths = fill(NaN, n, T + lag)
    paths[:, 1] = y0
    status = true
    E = ep.order == 0 ? _ep_state(ws, ep, ss, xss) : nothing
    tree = nothing; o_tree = nothing; mcp = nothing
    if ep.order > 0
        o_tree = _pfo_options(m, deepcopy(ws.options_), false)
        o_tree["simul.maxit"] = ep.maxit
        # extended_path(..., lmmcp) only sets options_.lmmcp.status, which the tree solver does not read
        o_tree["lmmcp.status"] && ep.solve_algo != 10 && has_complementarity(m) &&
            warn_once(m, "extended_path with order > 0 ignores the lmmcp option, as Dynare 7.2 does, and the complementarity conditions are not imposed: " *
                         "set options_.ep.solve_algo = 10 to solve the stochastic extended path with LMMCP")
        reorder = true
        nodes, weights = _ep_integration_nodes(ep.integration, ep.nodes, Omega)
        hyb = nothing
        if ep.hybrid_order > 1       # extended_path_initialization.m: the rule of order hybrid_order; oo_.dr = set_state_space(oo_.dr, M_)
            hyb = _ep_hybrid_correction(m, ep.hybrid_order, ss, _getpath(options, "k_order_solver", false) == true)
            ov, _, _ = dr_ordering(m.lead_lag_incidence)
            inv = zeros(Int, n); inv[ov] .= 1:n
            dr = get(oo, "dr", nothing)
            dr = dr isa MStruct ? deepcopy(dr) : MStruct()
            dr.order_var = _col(ov)
            dr.inv_order_var = _row(inv)
            oo.dr = dr
        end
        if ep.solve_algo == 10
            lb, ub, order = has_complementarity(m) ? complementarity_conditions(m) : (fill(-Inf, n), fill(Inf, n), collect(1:n))
            mcp = (lb, ub)
            # ep_problem_0.m (full tree) leaves the equations in model order, so the bounds act on the wrong ones; ep_problem_1.m reorders them
            ep.algo == 0 && order != 1:n && dynare_bug("ep-lmmcp-equation-order", _model_replicate_bugs(m)) && (reorder = false)
        end
        tree = EPTree(m, m.params, ss, m.Sigma_e, ep.order, ep.periods, nodes, weights; algo=ep.algo, hyb=hyb, reorder=reorder)
    end
    ytree = nothing
    endopath = zeros(n, 0)
    t = 1
    while t <= T
        t += 1
        exo = copy(exo_full)
        exo[2, :] = shocks[t-1, :]
        init = t > 2 ? hcat(endopath[:, 2:end], ss) : hcat(paths[:, t-1], repeat(ss, 1, ep.periods + lead))
        guess === nothing || (init = hcat(paths[:, t-1], permutedims(simulate(guess, exo[2:end, :]; order=1, y0=paths[:, t-1]))))
        success = false
        if ep.order == 0
            endo, success = _ep_core0(E, init, Matrix(exo'), ep.periods)
            if !success && !E.no_homotopy
                success, endo = _ep_homotopy0(E, endo, Matrix(exo'), ep.periods, 2)
            end
        else
            err, endo, ytree = _ep_solve_tree(tree, init, exo, ytree, o_tree, ep.maxit, mcp; algo=ep.solve_algo)
            success = !err
        end
        if !success
            @warn "extended_path: No convergence of the (stochastic) perfect foresight solver (in period $t)!"
            status = false
            break
        end
        paths[:, t] = endo[:, 2]
        endopath = endo
    end
    exo_sim = vcat(repeat(xss', lag, 1), shocks[1:T, :])
    paths, exo_sim, status
end

"""
`pfm.h_correction` (solve_stochastic_perfect_foresight_model_{0,1}.m): the rule of order `hybrid_order` (`resol` with `options.order =
hybrid_order`) at the steady state `ss`, then with `hybrid_order = 2` half its constant (`0.5*ghs2`) and above 2 its constant `g_0`
(k-order solver), in declaration order. The order-2 rule comes from the k-order library once `options_.k_order_solver` is set (the
preprocessor sets it for any `extended_path(hybrid > 2)` statement, for the rest of the file), else from Dynare's MATLAB solver.
"""
function _ep_hybrid_correction(m::Model, hybrid_order::Int, ss, kos::Bool)
    hybrid_order > 2 && !kos && throw(EPError("You need to set k_order_solver for order>2"))          # stochastic_solvers.m
    dr = try
        Logging.with_logger(Logging.NullLogger()) do
            if hybrid_order == 2 && !kos
                second_order_dynare(m, first_order(m; ys=Vector{Float64}(ss), params=copy(m.params)))
            else
                k_order(m; order=hybrid_order, ys=Vector{Float64}(ss), params=copy(m.params), Sigma_e=Matrix{Float64}(m.Sigma_e), pruning=false)
            end
        end
    catch e
        e isa Union{KOrderError,BlanchardKahnError,ModelError} ||  rethrow()
        throw(EPError("extended_path: the decision rule of order $hybrid_order (hybrid correction) cannot be computed: $(sprint(showerror, e))"))
    end
    h = zeros(m.n_endo)
    ov = Vector{Int}(dr["order_var"])
    h[ov] = hybrid_order == 2 ? 0.5 .* vec(Float64.(dr["ghs2"])) : vec(Float64.(dr["g_0"]))
    h
end

"The dseries of an extended path: all the endogenous variables, from options_.initial_period (default 1Y)."
function _ep_dseries(m::Model, paths::Matrix{Float64}, start=nothing)
    names = copy(m.endo_names)
    MDseries(Matrix(paths'), names, copy(names), (start === nothing ? MDates(1, collect(1.0:size(paths, 2))) : MDates(start[1], start[2] .+ collect(0.0:size(paths, 2)-1))), fill("", length(names)), Pair{String,Vector{Any}}[])
end

function _ep_store!(ws, paths, exo_sim, status)
    oo = ws.oo_
    oo.endo_simul = paths
    oo.exo_simul = exo_sim
    s = MStruct(); s.status = status
    oo.extended_path = s
    nothing
end

"The `extended_path` statement: options already in options_, `periods` is the sample size."
function _extended_path_statement!(ws, st)
    o = get_or(st, "options", Dict{String,Any}())
    haskey(o, "periods") || throw(ModelError("the 'periods' option of 'extended_path' is mandatory"))
    T = Int(round(_pf_float(o["periods"])))
    # the preprocessor writes options_.k_order_solver = true before the call of any extended_path(hybrid > 2) (it stays set afterwards)
    Int(round(_pf_float(get(o, "ep.stochastic.hybrid_order", 0)))) > 2 && _setpath!(ws.options_, "k_order_solver", true)
    paths, exo_sim, status = try
        extended_path(ws, T)
    catch e
        e isa EPError && throw(ModelError(e.msg))
        rethrow()
    end
    _ep_store!(ws, paths, exo_sim, status)
    ts = _ep_dseries(ws.model, paths, _initial_period(ws))
    ws.model.session.sc.vars["Simulated_time_series"] = ts
    nothing
end

bi!("extended_path") do I, a, nout
    length(a) == 6 || merr("extended_path: six input arguments expected")
    ws = _pfo_ws(I)
    m = ws.model
    init = a[1]
    exo = a[3]
    oo = a[6] isa MStruct ? deepcopy(a[6]) : merr("extended_path: the last argument must be oo_")
    n = m.n_endo
    ics = init isa AbstractArray && !isempty(init) ? Float64.(vec(farr(init))) : nothing
    T = Int(round(scalar(a[2], "extended_path")))
    exov = exo isa AbstractArray && !isempty(exo) ? Matrix{Float64}(farr(exo)) : nothing
    # at the parameters and shock variances of the M_ passed (src/matlab_commands.jl)
    paths, exo_sim, status = _on_structs(I, ws, _own(ws, a[5]), _own(ws, a[4]), clone(ws.oo_), "extended_path") do
        _sync_model!(ws)
        try
            extended_path(ws, T; initialconditions=ics, exogenousvariables=exov, options=deepcopy(ws.options_), oo=oo)
        catch e
            e isa EPError && merr(e.msg)
            rethrow()
        end
    end
    oo.endo_simul = paths
    oo.exo_simul = exo_sim
    st = MStruct(); st.status = status; oo.extended_path = st
    Any[_ep_dseries(m, paths, _initial_period(ws)), oo][1:max(nout, 1)]
end

"""
extended_path_mc.m: `replic` extended paths of `samplesize` periods, one after the other from one stream of random numbers. Returns a struct with the
innovations (shocks x (1 + samplesize) x replic), `data` (variables x (1 + samplesize) x replic, `NaN` from the period that failed) and `info`
(1: converged). `initialconditions`: one column for all replications, or one per replication (Dynare starts all of them from the first: its bug
`extended-path-mc-initial-column`).
"""
function extended_path_mc(ws::DynareWorkspace, samplesize::Integer, replic::Integer; initialconditions=nothing, exogenousvariables=nothing,
                          options::MStruct=ws.options_, oo::MStruct=clone(ws.oo_))
    m, T, R = ws.model, Int(samplesize), Int(replic)
    n, nx = m.n_endo, m.n_exo
    _apply_matlab_options!(ws)
    # Dynare's extended_path_core stops with order > 0: extended_path_mc hands it no tree of future innovations
    _ep_options(ws, options).order > 0 && throw(EPError("extended_path_mc: a stochastic extended path (ep.stochastic.order > 0) is not available (Dynare 7.2's function stops too)"))
    none(x) = x === nothing || (x isa AbstractArray && isempty(x))
    if !none(initialconditions)
        size(initialconditions, 2) in (1, R) ||
            throw(EPError("extended_path_mc: Wrong size. Number of columns in first argument should match the value of the third argument!"))
        size(initialconditions, 1) == n || throw(EPError("extended_path_mc: the initial conditions must have $n rows"))
    end
    none(exogenousvariables) || size(exogenousvariables, 3) == R ||
        throw(EPError("extended_path_mc: Wrong dimensions. Fourth argument must be a 3D array with as many pages as the value of the third argument!"))
    k = count(>(0), diag(m.Sigma_e))
    k == nx || throw(EPError("extended_path_mc: =: nonconformant arguments (Dynare stores the innovations in a vector with one row per shock with a positive variance)"))
    given = !none(initialconditions)
    first_only = given && size(initialconditions, 2) > 1 && any(i -> view(initialconditions, :, i) != view(initialconditions, :, 1), 2:R) &&
                 dynare_bug("extended-path-mc-initial-column", _model_replicate_bugs(m))
    column(i) = first_only || size(initialconditions, 2) == 1 ? 1 : i
    data, vexo, info = fill(NaN, n, T + 1, R), fill(NaN, k, T + 1, R), fill(NaN, R, 1)
    for i in 1:R
        paths, exo, status = extended_path(ws, T; initialconditions=given ? initialconditions[:, column(i)] : nothing,
                                           exogenousvariables=none(exogenousvariables) ? nothing : exogenousvariables[:, :, i], options=options, oo=oo, reseed=i == 1)
        size(paths, 2) == T + 1 || throw(EPError("extended_path_mc: the maximum lag of the model must be one"))
        data[:, :, i] = paths
        filled = status ? T : something(findfirst(t -> any(!isfinite, view(paths, :, t)), 1:T+1), T + 1) - 1
        vexo[:, 1, i] .= 0.0
        vexo[:, 2:filled+1, i] = permutedims(exo[end-T+1:end-T+filled, :])
        info[i] = status
    end
    out = MStruct()
    out.innovations = vexo; out.data = data; out.info = info
    out
end
bi!("extended_path_mc") do I, a, nout
    length(a) == 7 || merr("extended_path_mc: seven input arguments expected")
    ws = _pfo_ws(I)
    a[7] isa MStruct || merr("extended_path_mc: the last argument must be oo_")
    arr(x) = x isa AbstractArray && !isempty(x) ? (ndims(x) == 3 ? Float64.(x) : Float64.(farr(x))) : nothing
    T, R = Int(round(scalar(a[2], "extended_path_mc"))), Int(round(scalar(a[3], "extended_path_mc")))
    _on_structs(I, ws, _own(ws, a[6]), _own(ws, a[5]), clone(ws.oo_), "extended_path_mc") do
        _sync_model!(ws)
        try
            Any[extended_path_mc(ws, T, R; initialconditions=arr(a[1]), exogenousvariables=arr(a[4]), options=deepcopy(ws.options_), oo=deepcopy(a[7]))]
        catch e
            e isa EPError && merr(e.msg)
            rethrow()
        end
    end
end
