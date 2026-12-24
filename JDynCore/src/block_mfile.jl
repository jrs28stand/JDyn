# solve_block_decomposed_problem.m for a `model(block)` model WITHOUT the bytecode option: the block functions
# `+<fname>/+block/dynamic_<k>.m` of the preprocessor (one function per block: the recursive variables evaluated in place, the residuals and
# the sparse Jacobian of the block's `mfs` feedback variables) are run block after block, as Dynare does, instead of solving the whole stacked
# system.
#
# Port of pydyn/block_decomposed.py (and its compiled block functions, pydyn #69), itself a port of Dynare 7.2's
# matlab/perfect-foresight-models/solve_block_decomposed_problem.m, solve_two_boundaries_lbj.m, solve_two_boundaries_stacked.m,
# matlab/optimization/solve_one_boundary.m, lin_solve.m and of the MEX file perfect_foresight_block_problem (mex/sources/
# perfect_foresight_problem/perfect_foresight_block_problem.cc, perfect_foresight_problem_common.hh, DynamicModelBlockMatlabCaller),
# Copyright (C) 1996-2026 Dynare Team, https://www.dynare.org, GPL-3.0-or-later, modified in 2026. The solvers shared with the
# bytecode variant (`_bd_solve_one_boundary`, `_bd_solve_two_boundaries_lbj`) are in block_decomposed.jl.
#
# The block files are those of a scratch `onlymodel` run of the preprocessor (src/bytecode.jl: `_bytecode_scratch`), run by the MATLAB
# interpreter (src/matlab) or, for the straight-line files the preprocessor writes, by a Julia function compiled once per block
# (src/block_compile.jl: the same scalar operations in the same order, bit-identical to the interpreter).
#
# `stack_solve_algo`: 0 (sparse LU of the stacked block / of the block per period), 1 and 6 (LBJ for two-boundary blocks, LU per
# period for one-boundary blocks), 4 (line search `lnsrch1`) are ported; 7 is Dynare's own error for a block that has to be solved;
# 2, 3 (GMRES/BiCGStab with `ilu`) and 8-10 (ParU, PARDISO) are refused.

"The block functions of a `model(block)` model (without the bytecode option), cached on the model."
struct BlockFunctions
    fname::String
    dir::String                             # the scratch folder of the preprocessor run
    caller::Function                        # (name, args, nargout) -> outputs of the MATLAB interpreter
    blocks::Dict{Int,Dict{String,Any}}      # M_.block_structure.block
    sblocks::Dict{Int,Dict{String,Any}}     # M_.block_structure_stat.block
    tmp_nbr::Int                            # M_.block_structure.dyn_tmp_nbr
    stmp_nbr::Int                           # M_.block_structure_stat.tmp_nbr
    time_recursive::Bool
    pattern::Dict{Tuple{Symbol,Int},NTuple{3,Matrix{Float64}}}   # (:dynamic|:static, k) -> g1_sparse_rowval/colval/colptr as the row vectors the function takes
    compiled::Dict{Tuple{Symbol,Int},Any}   # (:dynamic|:static, k) -> compiled function (src/block_compile.jl), or `nothing` (interpreted)
end

function block_functions(m::Model)
    get!(m.cache, :block_functions) do
        scratch = _bytecode_scratch(m)
        S = bytecode_block_structure(m)
        st, ss = S["dynamic"], S["static"]
        isempty(st["blocks"]) && throw(PerfectForesightError("the preprocessor wrote no block decomposition of the dynamic model", nothing))
        pat = Dict{Tuple{Symbol,Int},NTuple{3,Matrix{Float64}}}()
        for (kind, blocks) in ((:dynamic, st["blocks"]), (:static, ss["blocks"])), (k, b) in blocks
            pat[(kind, k)] = Tuple(reshape(Float64.(get(b, f, Int[])), 1, :) for f in ("g1_sparse_rowval", "g1_sparse_colval", "g1_sparse_colptr"))
        end
        BlockFunctions(m.name, scratch, matlab_function_caller(scratch), st["blocks"], ss["blocks"], st["tmp_nbr"], ss["tmp_nbr"], st["time_recursive"], pat,
                       Dict{Tuple{Symbol,Int},Any}())
    end
end

const _BLOCK_COMPLEX_MSG = "a block function computes a complex number (a negative base with a fractional power): Octave goes on with complex values " *
                           "(the MEX file turns them into NaN), which JDyn's MATLAB interpreter does not have"

"""
`[y, T, r, g1] = +fname/+block/dynamic_<blk>(y3n, x, params, ys, rowval, colval, colptr, T)` (`kind = :dynamic`) or
`+fname/+block/static_<blk>(y, x, params, rowval, colval, colptr, T)` (`:static`; `ss` is then unused): the block function (compiled or
interpreted). `xrow` is the exogenous values, `T` the temporary terms. `g1` (only with `nargout == 4`) is a sparse matrix.
"""
function _bf_eval(B::BlockFunctions, kind::Symbol, blk::Int, y3n::AbstractVector{Float64}, xrow::AbstractVector{Float64}, params::Vector{Float64},
                  ss::Vector{Float64}, T::AbstractVector{Float64}, nargout::Int; mex::Bool=false)
    key = (kind, blk)
    cf = get(B.compiled, key, missing)
    if cf === missing
        cf = block_compile_function(B, blk, kind)
        B.compiled[key] = cf
    end
    if cf !== nothing
        out = cf(y3n, xrow, params, ss, T, nargout == 4)
        if out === :complex
            # Octave goes on with complex values; the MEX file perfect_foresight_block_problem turns every complex element into NaN, any
            # other caller of a block function gets the complex arrays (not representable here)
            mex || throw(Unsupported("block $blk: " * _BLOCK_COMPLEX_MSG, "complex"))
            out = cf(y3n, xrow, params, ss, T, nargout == 4, true)
            (out === nothing || out === :complex) && throw(Unsupported("block $blk: " * _BLOCK_COMPLEX_MSG, "complex"))
            return out
        end
        out === nothing || return out
    end
    ro, co, cp = B.pattern[key]
    pv(v) = reshape(Vector{Float64}(v), :, 1)
    args = kind === :dynamic ? Any[pv(y3n), reshape(Vector{Float64}(xrow), 1, :), pv(params), pv(ss), ro, co, cp, pv(T)] :
                               Any[pv(y3n), pv(xrow), pv(params), ro, co, cp, pv(T)]
    outs = try
        B.caller("$(B.fname).block.$(kind)_$blk", args, nargout)
    catch e
        if e isa Unsupported && occursin("complex", e.msg)
            throw(Unsupported("block $blk: " * _BLOCK_COMPLEX_MSG, "complex"))
        end
        e isa MatlabError && occursin("complex", e.msg) && throw(Unsupported("block $blk: " * _BLOCK_COMPLEX_MSG, "complex"))
        rethrow()
    end
    y = vec(Float64.(farr(outs[1])))
    Tn = vec(Float64.(farr(outs[2])))
    nargout == 2 && return y, Tn, Float64[], spzeros(0, 0)
    r = vec(Float64.(farr(outs[3])))
    nargout == 3 && return y, Tn, r, spzeros(0, 0)
    y, Tn, r, sparse(Matrix{Float64}(farr(outs[4])))
end

"`fh_dynamic` of solve_block_decomposed_problem.m for block `blk` (`str2func('fname.block.dynamic_k')`): `fh(y3n, x, T) -> (y3n, T, r, g1)`."
function _bd_mfile_function(B::BlockFunctions, blk::Int, params, ss; dense::Bool=false, mex::Bool=false)
    params, ss = Vector{Float64}(params), Vector{Float64}(ss)
    function fh(y3n, xrow, T, nargout::Int=4)
        y, Tn, r, g1 = _bf_eval(B, :dynamic, blk, y3n, xrow, params, ss, T, nargout; mex=mex)
        y, Tn, r, dense && nargout == 4 ? Matrix{Float64}(g1) : g1
    end
    fh
end

# ------------------------------------------------------------------------------------------- perfect_foresight_block_problem
"perfect_foresight_problem_common.hh: the 3 ny values of period `t` (1-based) of the stacked path `y` (ny x periods)."
function _bd_fill_dynamic_endogenous(t::Int, periods::Int, ny::Int, y::Matrix{Float64}, y0::Vector{Float64}, yT::Vector{Float64})
    if 1 < t < periods
        vec(y[:, t-1:t+1])
    elseif t > 1                                     # last simulation period
        vcat(vec(y[:, t-1:t]), yT)
    elseif t < periods                               # first simulation period
        vcat(y0, vec(y[:, t:t+1]))
    else                                             # periods = 1
        vcat(y0, y[:, t], yT)
    end
end

"Append the entries of period `t`'s Jacobian (n x 3n) to those of the stacked one; on its own so that the loop is compiled for the matrix."
function _bd_entries!(rows, cols, vals, G::SparseMatrixCSC, t::Int, mfs::Int, periods::Int)
    rv, nz = rowvals(G), nonzeros(G)
    for c in 1:size(G, 2)
        d = (c - 1) ÷ mfs                            # 0: y_{t-1}, 1: y_t, 2: y_{t+1}
        tt = t + d - 1
        (1 <= tt <= periods) || continue
        for k in nzrange(G, c)
            nz[k] == 0.0 && continue
            push!(rows, (t - 1) * mfs + rv[k]); push!(cols, (tt - 1) * mfs + c - d * mfs); push!(vals, nz[k])
        end
    end
end
"""
`[y, T, residual, jacobian] = perfect_foresight_block_problem(blk, y, y0, yT, x, params, ss, T, periods, M_, options_)` (the MEX file run with
the MATLAB block functions, `options_.use_dll = false`): the residuals of the block's `mfs` equations in each period, stacked, and the
stacked sparse Jacobian (spurious zeros removed, `compress_stacked_jacobian`). `x` is `nx x (lag + periods + lead)`; `T` is
`dyn_tmp_nbr x (lag + periods + lead)`. A linear block's Jacobian is computed once (`DynamicModelCaller`).
"""
function _bd_block_problem(B::BlockFunctions, blk::Int, yy::Matrix{Float64}, y0::Vector{Float64}, yT::Vector{Float64}, x::Matrix{Float64},
                           params, ss, T::Matrix{Float64}, periods::Int, lag::Int, n::Int; jac::Bool=true)
    b = B.blocks[blk]
    mfs = b["mfs"]
    linear = get(b, "is_linear", false)
    y = copy(yy)
    TT = copy(T)
    res = zeros(periods * mfs)
    rows, cols, vals = Int[], Int[], Float64[]
    G0 = nothing
    fh = _bd_mfile_function(B, blk, params, ss; mex=true)           # complex elements become NaN, as the MEX file's cmplxToReal
    for t in 1:periods
        y3n = _bd_fill_dynamic_endogenous(t, periods, n, y, y0, yT)
        compute = jac && !(linear && G0 !== nothing)
        yo, Tn, r, G = fh(y3n, view(x, :, t + lag), view(TT, :, t + lag), compute ? 4 : 3)
        res[(t-1)*mfs+1:t*mfs] = r
        y[:, t] = yo[n+1:2n]
        TT[:, t+lag] = Tn
        if jac
            if compute
                G0 = G
            else
                G = G0
            end
            t == 1 && foreach(v -> sizehint!(v, periods * nnz(G)), (rows, cols, vals))
            _bd_entries!(rows, cols, vals, G, t, mfs, periods)
        end
    end
    jac || return y, TT, res, nothing
    y, TT, res, sparse(rows, cols, vals, periods * mfs, periods * mfs)
end

# ------------------------------------------------------------------------------------------- solve_two_boundaries_stacked.m
function _bd_solve_two_boundaries_stacked(B::BlockFunctions, y::Matrix{Float64}, x::Matrix{Float64}, params, ss, T::Matrix{Float64}, blk::Int,
                                          cutoff::Float64, o, periods::Int, lag::Int, lead::Int, solve_tolx::Float64, verbose::Bool, log)
    b = B.blocks[blk]
    n = size(y, 1)
    Blck_size = b["mfs"]
    y_index = b["variable"][end-Blck_size+1:end]
    ssa = o["stack_solve_algo"]
    ssa in (0, 2, 3, 4) || throw(Unsupported("stack_solve_algo=$ssa on a block solved over all periods (Dynare: ParU, PARDISO) is not ported", "option"))
    first_iter_lu = Ref{Any}(nothing)
    y0 = lag > 0 ? y[:, lag] : fill(NaN, n)
    yT = lead > 0 ? y[:, lag+periods+1] : fill(NaN, n)
    yy = y[:, lag+1:lag+periods]
    cvg = false
    iter = 0
    correcting_factor = 0.01
    lambda = 1.0
    maxit = o["simul.maxit"]
    max_res = NaN
    ya_save, ra_save, g1aa, dx = Float64[], Float64[], spzeros(0, 0), Float64[]
    while !(cvg || iter > maxit)
        yy, T, ra, g1a = _bd_block_problem(B, blk, yy, y0, yT, x, params, ss, T, periods, lag, n)
        ya = vec(yy[y_index, :])
        max_res = _pf_norm_inf(ra)
        nanjac = any(isnan, nonzeros(g1a))
        if isnan(max_res) || nanjac
            cvg = false
        elseif get(b, "is_linear", false) && iter > 0
            cvg = true
        else
            cvg = max_res < o["dynatol.f"]
        end
        if !cvg
            if iter > 0
                if isnan(max_res) || nanjac
                    detJ = _bd_det(g1aa)
                    if abs(detJ) < 1e-7
                        max_factor = maximum(abs, g1aa)
                        if correcting_factor < max_factor
                            correcting_factor *= 4
                            dx = -_bd_backslash(g1aa + correcting_factor * I, ra_save)
                            yy[y_index, :] = reshape(ya_save + lambda * dx, length(y_index), periods)
                            continue
                        else
                            println("The singularity of the Jacobian matrix could not be corrected")
                            y[:, lag+1:lag+periods] = yy
                            return y, T, false, max_res, iter
                        end
                    elseif lambda > 1e-8 && ssa != 4
                        lambda /= 2
                        yy[y_index, :] = reshape(ya_save + lambda * dx, length(y_index), periods)
                        continue
                    else
                        y[:, lag+1:lag+periods] = yy
                        return y, T, false, max_res, iter
                    end
                else
                    lambda < 1 && ssa != 4 && (lambda = max(lambda * 2, 1.0))
                end
            end
            ya_save = ya
            ra_save = ra
            g1aa = g1a
            if ssa in (0, 2, 3)
                # fall back to LU if the block is too small for block_diagonal_lu
                force_lu = ssa in (2, 3) && o["simul.preconditioner"] == "block_diagonal_lu" && o["simul.block_diagonal_lu_nperiods"] == 0 &&
                           o["simul.block_diagonal_lu_nlu"] == 0 && size(g1a, 1) < o["simul.block_diagonal_lu_maxlu"]
                mdx = ssa == 0 ? _bd_lin_solve(g1a, ra, o) : _bd_lin_step(g1a, ra, o, ssa, first_iter_lu, periods, force_lu)
                dx = -mdx
                ya = ya + lambda * dx
                yy[y_index, :] = reshape(ya, length(y_index), periods)
            else                                                                   # stack_solve_algo = 4
                stpmax = 100 * max(sqrt(dot(ya, ya)), Float64(length(y_index)))
                nn = 1:length(ra)
                g = g1a' * ra                                                      # (ra'*g1a)'
                f = 0.5 * dot(ra, ra)
                p = -_bd_backslash(g1a, ra)
                function lnsrch1_wrapper_two_boundaries(z)
                    y2 = copy(yy)
                    y2[y_index, :] = reshape(z, length(y_index), periods)
                    _, _, rr, _ = _bd_block_problem(B, blk, y2, y0, yT, x, params, ss, T, periods, lag, n; jac=false)
                    rr
                end
                yn = _lnsrch1(ya, f, g, p, stpmax, lnsrch1_wrapper_two_boundaries, nn, nn, solve_tolx)[1]
                dx = ya - yn
                yy[y_index, :] = reshape(yn, length(y_index), periods)
            end
        end
        iter += 1
        verbose && log("iteration: $iter error: $(@sprintf("%e", max_res))")
    end
    if any(isnan, yy[y_index, :]) || any(isinf, yy[y_index, :])
        return y, T, false, max_res, iter
    end
    y[:, lag+1:lag+periods] = yy
    iter > maxit && return y, T, false, max_res, iter
    y, T, true, max_res, iter
end

# ------------------------------------------------------------------------------------------ solve_block_decomposed_problem.m
"""
`per_block_status` of solve_block_decomposed_problem.m, which perfect_foresight_solver.m leaves in `oo_.deterministic_simulation.block`: a 1 x
`nblocks` struct array. Dynare creates it with the field `iterations` and then assigns `iter`, so both are there and the first stays empty;
a block the loop did not reach has every field empty.
"""
function _bd_block_status(done::Vector{<:Tuple}, nblocks::Int)
    none = zeros(0, 0)
    items = MStruct[]
    for k in 1:nblocks
        success, err, iter = k <= length(done) ? done[k] : (none, none, none)
        push!(items, MStruct(["success" => success, "error" => err, "iterations" => none, "iter" => iter]))
    end
    _sarray(["success", "error", "iterations", "iter"], items, (1, nblocks))
end

"""
solve_block_decomposed_problem.m without the bytecode option: block after block (see the header). `endo` is
`endo_nbr x (lag + periods + lead)`, `exo` `exo_nbr x (lag + periods + lead)`. Returns `(endo, success, maxerror, iterations)`.
"""
function solve_block_decomposed_problem_mfile(s::PFSim, endo, exo, ss, periods)
    m, o = s.m, s.o
    algo = Int(o["stack_solve_algo"])
    algo in (0, 1, 2, 3, 4, 6, 7) ||
        throw(Unsupported("stack_solve_algo=$algo with a model(block) without the bytecode option: Dynare's ParU (8) and PARDISO (9, 10) are not ported " *
                          "(0, 1, 2, 3, 4, 6 are; 2 and 3 with JDyn's own GMRES/BiCGStab)", "option"))
    B = block_functions(m)
    B.time_recursive && throw(PerfectForesightError("Internal error: can't perform stacked perfect foresight simulation with time-recursive block decomposition", nothing))
    n, lag, lead = m.n_endo, m.info["maximum_lag"], m.info["maximum_lead"]
    y = Matrix{Float64}(endo)
    x = Matrix{Float64}(exo)
    ss = Vector{Float64}(ss)
    T = fill(NaN, B.tmp_nbr, periods + lag + lead)
    cutoff = 1e-15
    maxerror = 0.0
    success = true
    log = _pf_log(s)
    verbose = s.verbose
    # lnsrch1 (stack_solve_algo 4) takes options_.solve_tolx, as in Dynare 7.2's solve_one_boundary.m / solve_two_boundaries_stacked.m; pydyn passes dynatol.x here
    solve_tolx = Float64(solver_option(m, "solve_tolx", eps(Float64)^(2 / 3)))
    s.verbose && println("MODEL SIMULATION (method=", algo == 0 ? "Sparse LU on stacked system, using mldivide" : algo in (1, 6) ? "LBJ with LU solver" :
                         algo == 4 ? "Sparse LU solver with optimal path length on stacked system" : "Solver from solve_algo option on stacked system", "):\n")
    status = Tuple[]
    for blk in sort!(collect(keys(B.blocks)))
        b = B.blocks[blk]
        st = b["Simulation_Type"]
        maxblkerror = 0.0
        iter = zeros(0, 0)                                  # an evaluate block has none
        if st in (1, 2)                                     # evaluate{Forward,Backward}
            fh = _bd_mfile_function(B, blk, s.params, ss)
            rng = st == 1 ? (lag+1:lag+periods) : (lag+periods:-1:lag+1)
            for it_ in rng
                y3n, Tc, _, _ = fh(_bd_dynendo(y, it_, n), view(x, :, it_), view(T, :, it_), 2)
                T[:, it_] = Tc
                y[:, it_] = y3n[n+1:2n]
            end
            success = true
        elseif st in (3, 4, 6, 7)                           # solve{Forward,Backward}{Simple,Complete}
            algo == 7 && throw(PerfectForesightError("options_.stack_solve_algo = 7 not implemented", nothing))
            fh = _bd_mfile_function(B, blk, s.params, ss)
            is_forward = st == 3 || st == 6
            y_index = b["variable"][end-b["mfs"]+1:end]
            y, T, success, maxblkerror, iter = _bd_solve_one_boundary(fh, y, x, T, y_index, periods, get(b, "is_linear", false), blk, lag, o["simul.maxit"],
                                                                   o["dynatol.f"], cutoff, o, is_forward, n, verbose; algo=algo, solve_tolx=solve_tolx)
        elseif st in (5, 8)                                 # solveTwoBoundaries{Simple,Complete}
            if algo in (1, 6)
                fh = _bd_mfile_function(B, blk, s.params, ss; dense=true)
                y, T, success, maxblkerror, iter = _bd_solve_two_boundaries_lbj(fh, y, x, T, b, periods, lag, o["simul.maxit"], o["dynatol.x"], n, verbose, log)
            else
                algo == 7 && throw(PerfectForesightError("Unsupported stack_solve_algo value", nothing))
                y, T, success, maxblkerror, iter = _bd_solve_two_boundaries_stacked(B, y, x, s.params, ss, T, blk, cutoff, o, periods, lag, lead, solve_tolx, verbose, log)
            end
        else
            throw(PerfectForesightError("block $blk has Simulation_Type=$st, which Dynare's solve_block_decomposed_problem.m does not know", nothing))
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
    o["_block_status"] = _bd_block_status(status, length(B.blocks))
    y, success, maxerror, 0
end
