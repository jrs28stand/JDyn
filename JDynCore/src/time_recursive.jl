# Dynare 7.2's time-recursive block simulation of purely backward, purely forward and static models (solve_algo = 12 and 14):
# matlab/perfect-foresight-models/setup_time_recursive_block_simul.m, sim1_purely_backward.m, sim1_purely_forward.m,
# sim1_purely_static.m and matlab/+backward_model/simul_nonlinear_model.m (their solve_algo 12/14 branches).
#
# The preprocessor decomposes the dynamic model into blocks of a single period (M_.block_structure.time_recursive), normalises the
# equations (log(y) = ... is solved for y) and writes one function +<fname>/+block/dynamic_<k>.m per block: it evaluates the recursive
# variables of the block exactly and, for a simultaneous block, returns the residuals and the Jacobian with respect to the feedback
# variables. A period goes through the blocks in order: an evaluation block is evaluated, a simultaneous block is solved for its
# feedback variables with dynare_solve and then evaluated for its recursive variables. The block functions are run by the MATLAB
# interpreter (src/matlab) on the files of a scratch `onlymodel` run of the preprocessor (src/bytecode.jl: _bytecode_scratch).

struct TRBlocks
    fname::String
    caller::Function                       # (name, args, nargout) -> outputs
    blocks::Vector{Dict{String,Any}}       # Simulation_Type, endo_nbr, mfs, variable, g1_sparse_*; feedback: the positions in the 3n vector
    dyn_tmp_nbr::Int
end

"setup_time_recursive_block_simul.m: the block functions of the model and the indices of their feedback variables (cached on the model)."
function time_recursive_blocks(m::Model)
    get!(m.cache, :time_recursive_blocks) do
        scratch = _bytecode_scratch(m)
        st = bytecode_block_structure(m)["dynamic"]
        isempty(st["blocks"]) && throw(PerfectForesightError("Can't use solve_algo=12 nor solve_algo=14, because the block decomposition of the dynamic model failed", nothing))
        st["time_recursive"] || throw(PerfectForesightError("Can't use solve_algo=12 nor solve_algo=14, because the model is not purely backward/static/forward or you gave the 'block' option to the 'model' block", nothing))
        n = m.n_endo
        blocks = Dict{String,Any}[]
        for k in sort(collect(keys(st["blocks"])))
            b = copy(st["blocks"][k])
            b["feedback"] = n .+ b["variable"][b["endo_nbr"]-b["mfs"]+1:end]
            b["rowval"] = reshape(Float64.(get(b, "g1_sparse_rowval", Int[])), 1, :)
            b["colval"] = reshape(Float64.(get(b, "g1_sparse_colval", Int[])), 1, :)
            b["colptr"] = reshape(Float64.(get(b, "g1_sparse_colptr", Int[])), 1, :)
            push!(blocks, b)
        end
        TRBlocks(m.name, matlab_function_caller(scratch), blocks, st["tmp_nbr"])
    end
end

"`[y, T, residual, g1] = +fname/+block/dynamic_<blk>(y, x, params, steady_state, rowval, colval, colptr, T)` for block `blk` (1-based)."
function _trb_call(B::TRBlocks, blk::Int, y, x, params, ss, T, nargout)
    b = B.blocks[blk]
    args = Any[reshape(copy(y), :, 1), reshape(Float64.(x), 1, :), reshape(Float64.(params), :, 1), reshape(Float64.(ss), :, 1),
               b["rowval"], b["colval"], b["colptr"], copy(T)]
    try
        B.caller("$(B.fname).block.dynamic_$blk", args, nargout)
    catch e
        e isa MatlabError && occursin("complex", e.msg) &&
            throw(Unsupported("block $blk of the time-recursive decomposition computed a complex number (Octave goes on with complex values; the MATLAB interpreter here has none)", "complex"))
        rethrow()
    end
end

"""
One period of the block loops: `y` is the 3n vector (`y_dynamic`), `eval_type` the Simulation_Type of the evaluation blocks that are not
solved (1: evaluate backward block, as sim1_purely_backward and static; 2: evaluate forward block). Returns `(y, failed_blocks)`; with `stop` the first failure ends the period.
"""
function _trb_period(m::Model, B::TRBlocks, y, x, params, ss, eval_type::Int, o, algo::Int; stop::Bool=false)
    y = copy(y)
    T = fill(NaN, B.dyn_tmp_nbr, B.dyn_tmp_nbr)
    failed = Int[]
    tolf, tolx, maxit = o["dynatol.f"], Float64(get(o, "dynatol.x", 1e-5)), o["simul.maxit"]
    for (blk, b) in enumerate(B.blocks)
        if b["Simulation_Type"] != eval_type
            fb = b["feedback"]; nf = length(fb)
            yy, TT = y, T
            last = Ref{Any}(nothing)
            function ev(z)
                if last[] === nothing || last[][1] != z
                    v = copy(yy); v[fb] = z
                    outs = _trb_call(B, blk, v, x, params, ss, TT, 4)
                    last[] = (copy(z), vec(Float64.(farr(outs[3]))), Matrix{Float64}(farr(outs[4])))
                end
                last[]
            end
            fun = z -> ev(z)[2]
            jac = z -> (J = ev(z)[3]; size(J) == (nf, nf) ? J : reshape(J, nf, nf))
            z0 = y[fb]
            r = try
                _dynare_solve(fun, jac, z0; tolf=tolf, tolx=tolx, maxit=maxit, algo=algo, warn=msg -> warn_once(m, msg), ilu=_steady_ilu(m), flags=solve_flags(m))
            catch e
                e isa Union{LinearAlgebra.SingularException,LinearAlgebra.LAPACKException,DomainError} || rethrow()
                (z0, false)
            end
            if !r[2]
                push!(failed, blk)
                stop && return y, failed
            end
            y[fb] = r[1]
        end
        outs = _trb_call(B, blk, y, x, params, ss, T, 2)
        y = vec(Float64.(farr(outs[1]))); T = Matrix{Float64}(farr(outs[2]))
    end
    y, failed
end

# ----------------------------------------------------------------------------------------------------------- static blocks
"""
The `~options_.bytecode && options_.block` branch of evaluate_steady_state.m: block after block (the static block decomposition of the
preprocessor), a block that is not an evaluation block (Simulation_Type 1 or 2) is solved for its `mfs` feedback variables with
dynare_solve on `+<fname>/+block/static_<b>.m` (`block_mfs_steadystate`), then evaluated for its recursive variables.
Throws `SteadyStateError` where Dynare sets `check = 1`.
"""
function _block_steady(m::Model, y0, x, params; tolf, tolx, maxit, algo::Int, factor::Float64=1.0)
    (0 <= algo <= 14) || throw(DynareSolveError("STEADY: solve_algo must be between 0 and 14"))
    # evaluate_steady_state.m: dynare_solve for solve_algo <= 4 or >= 9; 5 is refused above, 6-8 go to solve_one_boundary.m (the static case), not ported
    algo in (0, 1, 2, 3, 4, 9, 12, 13, 14) ||
        throw(Unsupported("solve_algo=$algo on a model(block) without the bytecode option (Dynare: solve_one_boundary.m for 6-8, lmmcp/PATH for 10/11 without bounds; not ported)", "option"))
    st = bytecode_block_structure(m)["static"]
    isempty(st["blocks"]) && throw(SteadyStateError("the preprocessor wrote no static block decomposition"))
    Bf = block_functions(m)
    params_v, x_v = Vector{Float64}(params), Vector{Float64}(x)
    call(b, y, T, nout) = begin                 # `[y, T, r, g1] = +fname/+block/static_<b>(...)`, compiled (src/block_compile.jl) or interpreted
        yy, Tn, r, g1 = _bf_eval(Bf, :static, b, y, x_v, params_v, Float64[], T, nout)
        Any[reshape(yy, :, 1), reshape(Tn, :, 1), reshape(r, :, 1), Matrix{Float64}(g1)]
    end
    rng = dynare_rng(m); bugs = _model_replicate_bugs(m)
    ys = Vector{Float64}(y0)
    T = fill(NaN, st["tmp_nbr"])
    for b in sort!(collect(keys(st["blocks"])))
        blk = st["blocks"][b]
        if blk["Simulation_Type"] != 1 && blk["Simulation_Type"] != 2
            mfs = blk["mfs"]
            idx = blk["variable"][blk["endo_nbr"]-mfs+1:end]
            base = copy(ys); Tb = copy(T)
            last = Ref{Any}(nothing)
            function evb(z)
                (last[] !== nothing && last[][1] == z) && return last[][2]
                yall = copy(base); yall[idx] = z
                o = call(b, yall, Tb, 4)
                out = (vec(Float64.(farr(o[3]))), Matrix{Float64}(farr(o[4])))
                last[] = (copy(z), out)
                out
            end
            z, ok = try
                r = _dynare_solve(z -> evb(z)[1], z -> (J = evb(z)[2]; size(J) == (mfs, mfs) ? J : reshape(J, mfs, mfs)), ys[idx];
                                  tolf=tolf, tolx=tolx, maxit=maxit, rng=rng, algo=algo, factor=factor, bugs=bugs,
                                  warn=msg -> warn_once(m, msg), ilu=_steady_ilu(m), flags=solve_flags(m))
                r[1], r[2]
            catch e
                e isa Union{LinearAlgebra.SingularException,LinearAlgebra.LAPACKException,DomainError} || rethrow()
                ys[idx], false
            end
            ok || throw(SteadyStateError("steady state not found: block $b (solve_algo=$algo, Dynare's dynare_solve reports an error)"))
            ys[idx] = z
        end
        o = call(b, ys, T, 2)
        ys = vec(Float64.(farr(o[1]))); T = vec(Float64.(farr(o[2])))
    end
    ys
end
