# solve_block_decomposed_problem.m for a `model(block, bytecode)` model with `stack_solve_algo` 1 or 6: the blocks of the preprocessor's
# decomposition one after the other, each evaluated (Simulation_Type 1 and 2), solved period by period (3, 4, 6, 7: solve_one_boundary.m)
# or over all periods (5 and 8: solve_two_boundaries_lbj.m); the block functions are the `bytecode_wrapper` of the MATLAB file, i.e. the
# bytecode MEX file's `evaluate` of one period of one block.
#
# Port of pydyn/block_decomposed.py, itself a port of Dynare 7.2's matlab/perfect-foresight-models/solve_block_decomposed_problem.m,
# solve_two_boundaries_lbj.m, matlab/optimization/solve_one_boundary.m and lin_solve.m (the cases listed below), Copyright (C)
# 1996-2026 Dynare Team, https://www.dynare.org, GPL-3.0-or-later, modified in 2026.
#
# Not ported: `stack_solve_algo` 4 with a block (one boundary: lnsrch1), 2, 3 and 8-10 (iterative solvers, ParU, PARDISO), and every
# block of a model without the bytecode option (JDyn has no `+fname/+block/dynamic_k` functions: its preprocessor run is the Julia
# language one). Deviation, stated: `maxerror` of a two-boundary block is the largest residual of the block's equations at the solution
# computed with the MEX file's `evaluate` (Dynare calls the MEX file perfect_foresight_block_problem, which evaluates the block's compiled
# `.m` functions: the same equations).

"The `dynendo` of solve_block_decomposed_problem.m / solve_one_boundary.m: the three-period vector of period `it` (NaN outside the sample)."
function _bd_dynendo(y::Matrix{Float64}, it::Int, n::Int)
    cols = size(y, 2)
    if it > 1 && it < cols
        vec(y[:, it-1:it+1])
    elseif it > 1                                   # purely backward model (in last period)
        vcat(vec(y[:, it-1:it]), fill(NaN, n))
    elseif it < cols                                # purely forward model (in first period)
        vcat(fill(NaN, n), vec(y[:, it:it+1]))
    else                                            # static model
        vcat(fill(NaN, n), y[:, it], fill(NaN, n))
    end
end

"`fh_dynamic` of solve_block_decomposed_problem.m for block `blk` (the `bytecode_wrapper`): `fh(y3n, x, T) -> (y3n, T, r, g1b)`."
function _bd_block_function(m::Model, blk::Int, b::Dict{String,Any}, params, ss)
    n, nx = m.n_endo, m.n_exo
    mfs, cols, st = b["mfs"], b["bytecode_jacob_cols_to_sparse"], b["Simulation_Type"]
    ncol = st in (3, 4, 6, 7) ? mfs : 3mfs
    idx = findall(!iszero, cols)
    function fh(y3n, xcol, T)
        ypath = reshape(Vector{Float64}(y3n), n, 3)
        xpath = vcat(fill(NaN, 1, nx), reshape(Vector{Float64}(xcol), 1, :), fill(NaN, 1, nx))
        r, g1, ypath, T = bytecode_evaluate_block_dynamic(m, blk, ypath, xpath, params, ss, T)
        g1 = reshape(g1, mfs, :)
        g1b = zeros(mfs, ncol)
        g1b[:, cols[idx]] = g1[:, idx]
        vec(ypath), T, r, g1b
    end
    fh
end

_bd_det(A::AbstractMatrix) = isempty(A) ? 1.0 : det(A)
# det of a sparse matrix (Octave: UMFPACK's factorisation; a singular matrix has det 0)
function _bd_det(A::SparseMatrixCSC)
    isempty(A) && return 1.0
    try
        det(_lu_kept(A))
    catch e
        e isa Union{LinearAlgebra.SingularException,LinearAlgebra.LAPACKException,ArgumentError} || rethrow()
        0.0
    end
end
"""
`lin_solve.m` for a Newton step of a block: LU (`stack_solve_algo` 0, 1, 4, 6, or `force_lu`) or, for 2 and 3, JDyn's own preconditioned
GMRES/BiCGStab (src/iter_solvers.jl, not Octave's gmres/bicgstab/ilu; the warning is given once by the option check). `state` holds first_iter_lu.
"""
function _bd_lin_step(A, b::AbstractVector{Float64}, o, algo::Int, state::Base.RefValue, periods::Int, force_lu::Bool)
    if algo in (2, 3) && !force_lu && A isa SparseMatrixCSC
        return _pf_lin_solve_iter(A, b, o, state, periods, o["dynatol.f"])
    end
    _bd_lin_solve(A, b, o)
end

# the plain `A \ b` of a sparse matrix (Octave's UMFPACK path in Octave mode)
_bd_backslash(A::SparseMatrixCSC, b::AbstractVector) =
    (octave_exact() && osparse_available()) ? osparse_mldivide(A, b) : _pf_lu_solve(A, b)
_bd_backslash(A::AbstractMatrix, b::AbstractVector) = Matrix{Float64}(A) \ b

# lin_solve.m for a sparse matrix (the block functions of a model without the bytecode option return sparse Jacobians)
_bd_lin_solve(A::SparseMatrixCSC{Float64}, b::AbstractVector{Float64}, o) = _pf_lin_solve(A, b, o)

"lin_solve.m for `force_lu` (stack_solve_algo 1 and 6): `A \\ b`, a vanishing `b` giving 0, non-finite values set to 0."
function _bd_lin_solve(A::AbstractMatrix{Float64}, b::AbstractVector{Float64}, o)
    _pf_zero_step(norm(b), b, o) && return zeros(length(b))
    x = try
        octave_exact() ? vec(omldivide(Matrix{Float64}(A), reshape(b, :, 1))) : Matrix{Float64}(A) \ b
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        fill(NaN, length(b))
    end
    o["simul.allow_nonfinite_values"] || (x = map(v -> isfinite(v) ? v : 0.0, x))
    x
end

"""
solve_one_boundary.m for the dynamic problem (`is_dynamic = true`) with `stack_solve_algo` 1 or 6. Returns `(y, T, success, max_res, iter)`;
`y_index` is 1-based, `T` is `dyn_tmp_nbr x columns`.
"""
function _bd_solve_one_boundary(fh, y::Matrix{Float64}, x::Matrix{Float64}, T::Matrix{Float64}, y_index::Vector{Int}, periods::Int,
                                is_linear::Bool, blk::Int, lag::Int, maxit::Int, solve_tolf::Float64, cutoff::Float64, o, is_forward::Bool,
                                n::Int, verbose::Bool; algo::Int=1, solve_tolx::Float64=eps(Float64)^(2 / 3))
    correcting_factor = 0.01
    max_resa = 1e100
    lambda = 1.0
    first_iter_lu = Ref{Any}(nothing)
    # Block diagonal LU preconditioner and LBJ do not make sense for one boundary problems, hence LU (solve_one_boundary.m)
    force_lu = (algo in (2, 3) && o["simul.preconditioner"] == "block_diagonal_lu") || algo in (1, 6)
    rng = is_forward ? (lag+1:lag+periods) : (lag+periods:-1:lag+1)
    max_res, iter = NaN, 0
    ya_save, g1a, dx = Float64[], zeros(0, 0), Float64[]
    for it_ in rng
        cvg = false
        iter = 0
        while !(cvg || iter > maxit)
            yy, Tc, r, g1 = fh(_bd_dynendo(y, it_, n), x[:, it_], T[:, it_])
            T[:, it_] = Tc
            y[:, it_] = yy[n+1:2n]
            max_res = _pf_norm_inf(r)
            if isnan(max_res)
                cvg = false
            elseif is_linear && iter > 0
                cvg = true
            else
                cvg = max_res < solve_tolf
            end
            if !cvg
                if iter > 0
                    if isnan(max_res) || (max_resa < max_res && iter > 1)
                        if isnan(max_res) || (max_resa < max_res && iter > 1)
                            detJ = _bd_det(g1a)
                            if abs(detJ) < 1e-7
                                max_factor = maximum(abs, g1a)
                                if correcting_factor < max_factor
                                    correcting_factor *= 4
                                    dx = _bd_backslash(g1 + correcting_factor * I, r)
                                    y[y_index, it_] = ya_save - lambda * dx
                                    continue
                                else
                                    return y, T, false, max_res, iter
                                end
                            end
                        elseif lambda > 1e-8
                            lambda /= 2
                            y[y_index, it_] = ya_save - lambda * dx
                            continue
                        else
                            return y, T, false, max_res, iter
                        end
                    else
                        lambda < 1 && (lambda = max(lambda * 2, 1.0))
                    end
                end
                ya = y[y_index, it_]
                ya_save = ya
                g1a = g1
                if algo == 4
                    nb = length(y_index)
                    stpmax = 100 * max(sqrt(dot(ya, ya)), Float64(nb))
                    g = g1' * r                                         # (r'*g1)'
                    f = 0.5 * dot(r, r)
                    p = -_bd_backslash(g1, r)
                    xcol, Tcol = x[:, it_], T[:, it_]
                    nn = 1:nb
                    function lnsrch1_wrapper_one_boundary(z)           # the residuals at a trial point (y(y_index, it_) = z)
                        y3 = _bd_dynendo(y, it_, n)
                        y3[n .+ y_index] = z
                        _, _, rr, _ = fh(y3, xcol, Tcol)
                        rr
                    end
                    yn = _lnsrch1(ya, f, g, p, stpmax, lnsrch1_wrapper_one_boundary, nn, nn, solve_tolx)[1]
                    dx = yn - y[y_index, it_]
                    y[y_index, it_] = yn
                    _, Tc2, _, _ = fh(_bd_dynendo(y, it_, n), x[:, it_], T[:, it_])   # recompute the temporary terms
                    T[:, it_] = Tc2
                else
                    dx = _bd_lin_step(g1, r, o, algo, first_iter_lu, periods, force_lu)
                    ya = ya - lambda * dx
                    y[y_index, it_] = ya
                end
                iter += 1
                max_resa = max_res
            end
        end
        cvg || return y, T, false, max_res, iter
    end
    # `any(any(isnan(y(y_index))))` of the MATLAB file indexes y linearly (the first column)
    (any(isnan, y[y_index]) || any(isinf, y[y_index])) && return y, T, false, max_res, iter
    y, T, true, max_res, iter
end

"""
solve_two_boundaries_lbj.m (`stack_solve_algo` 1 and 6) for block `blk` (`b`: its `M_.block_structure.block` entry). Returns
`(y, T, success, err_f, iter)`.
"""
function _bd_solve_two_boundaries_lbj(fh, y::Matrix{Float64}, x::Matrix{Float64}, T::Matrix{Float64}, b::Dict{String,Any}, periods::Int,
                                      lag::Int, maxit::Int, tolx::Float64, n::Int, verbosity::Bool, log)
    colptr = b["g1_sparse_colptr"]
    ny = b["mfs"]
    iyp = findall(i -> colptr[i+1] - colptr[i] > 0, 1:ny)                          # find(colptr(2:ny+1) - colptr(1:ny))
    iyf = findall(i -> colptr[2ny+1+i] - colptr[2ny+i] > 0, 1:ny)                   # find(colptr(2*ny+2:end) - colptr(2*ny+1:end-1))
    y_index = b["variable"][end-ny+1:end]
    success = false
    nf = length(iyf)
    iter = 0
    for it0 in 1:maxit
        iter = it0
        c = zeros(ny * periods, nf + 1)
        it_ = lag + 1
        yy, Tc, r, g1 = fh(_bd_dynendo(y, it_, n), x[:, it_], T[:, it_])
        T[:, it_] = Tc
        y[:, it_] = yy[n+1:2n]
        ic = collect(1:ny)
        icp = copy(iyp)
        c[ic, :] = _lbj_solve(g1[:, ny+1:2ny], hcat(g1[:, 2ny .+ iyf], -r))
        for it_ in lag+2:lag+periods
            yy, Tc, r, g1 = fh(_bd_dynendo(y, it_, n), x[:, it_], T[:, it_])
            T[:, it_] = Tc
            y[:, it_] = yy[n+1:2n]
            j = hcat(g1[:, ny+1:2ny], -r)
            cols = vcat(iyf, ny + 1)
            isempty(iyp) || (j[:, cols] = j[:, cols] - _lbj_mul(g1[:, iyp], c[icp, :]))
            ic = ic .+ ny
            icp = icp .+ ny
            c[ic, :] = _lbj_solve(j[:, 1:ny], hcat(g1[:, 2ny .+ iyf], j[:, ny+1]))
        end
        dy = back_subst_lbj(c, ny, iyf, periods)
        y[y_index, lag+1:lag+periods] = y[y_index, lag+1:lag+periods] + dy
        err_x = _pf_norm_inf(dy)
        verbosity && log("Iter: $iter,\t err. = $(@sprintf("%g", err_x))")
        if err_x < tolx
            success = true
            break
        end
    end
    err_f = 0.0
    for it_ in lag+1:lag+periods                                                    # perfect_foresight_block_problem: the block's residuals
        _, _, r, _ = fh(_bd_dynendo(y, it_, n), x[:, it_], T[:, it_])
        err_f = max(err_f, _pf_norm_inf(r))
    end
    y, T, success, err_f, iter
end

"""
solve_block_decomposed_problem.m with the bytecode option for `stack_solve_algo` 1 and 6. `endo` is `endo_nbr x (lag + periods + lead)`,
`exo` `exo_nbr x (lag + periods + lead)`. Returns `(endo, success, maxerror, iterations)`.
"""
function solve_block_decomposed_problem(s::PFSim, endo, exo, ss, periods)
    m, o = s.m, s.o
    algo = o["stack_solve_algo"]
    algo in (1, 6) || throw(BytecodeError("solve_block_decomposed_problem with stack_solve_algo=$algo is not ported"))
    n, lag, lead = m.n_endo, m.info["maximum_lag"], m.info["maximum_lead"]
    bs = bytecode_block_structure(m)["dynamic"]
    blocks = bs["blocks"]
    y = Matrix{Float64}(endo)
    x = Matrix{Float64}(exo)
    T = fill(NaN, bs["tmp_nbr"], periods + lag + lead)
    cutoff = 1e-15
    maxerror = 0.0
    success = true
    log = _pf_log(s)
    s.verbose && println("MODEL SIMULATION (method=LBJ with LU solver):\n")
    status = Tuple[]
    for blk in sort!(collect(keys(blocks)))
        b = blocks[blk]
        fh = _bd_block_function(m, blk, b, s.params, ss)
        st = b["Simulation_Type"]
        maxblkerror = 0.0
        iter = zeros(0, 0)                                  # an evaluate block has none
        if st in (1, 2)                                     # evaluate{Forward,Backward}
            rng = st == 1 ? (lag+1:lag+periods) : (lag+periods:-1:lag+1)
            for it_ in rng
                y3n, Tc, _, _ = fh(_bd_dynendo(y, it_, n), x[:, it_], T[:, it_])
                T[:, it_] = Tc
                y[:, it_] = y3n[n+1:2n]
            end
            success = true
        elseif st in (3, 4, 6, 7)                           # solve{Forward,Backward}{Simple,Complete}
            is_forward = st == 3 || st == 6
            y_index = b["variable"][end-b["mfs"]+1:end]
            y, T, success, maxblkerror, iter = _bd_solve_one_boundary(fh, y, x, T, y_index, periods, b["is_linear"], blk, lag, o["simul.maxit"],
                                                                   o["dynatol.f"], cutoff, o, is_forward, n, s.verbose)
        elseif st in (5, 8)                                 # solveTwoBoundaries{Simple,Complete}
            y, T, success, maxblkerror, iter = _bd_solve_two_boundaries_lbj(fh, y, x, T, b, periods, lag, o["simul.maxit"], o["dynatol.x"], n, s.verbose, log)
        else
            throw(BytecodeError("block $blk has Simulation_Type=$st, which Dynare's solve_block_decomposed_problem.m does not know"))
        end
        tmp = y[b["variable"], :]
        if any(isnan, tmp) || any(isinf, tmp)
            println("Inf or Nan value during the resolution of block $blk")
            success = false
        end
        maxerror = isnan(maxblkerror) ? maxerror : (isnan(maxerror) ? maxblkerror : max(maxblkerror, maxerror))      # MATLAB's max drops a NaN
        push!(status, (success, Float64(maxblkerror), iter isa Integer ? Float64(iter) : iter))
        success || break
    end
    o["_block_status"] = _bd_block_status(status, length(blocks))
    y, success, maxerror, 0
end
