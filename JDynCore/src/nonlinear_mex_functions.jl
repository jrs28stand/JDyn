# Dynare's MEX files of the nonlinear filters, as MATLAB code in a .mod file calls them (tests/particle/local_state_space_iteration_*_test.mod):
#
#     [y, y_] = local_state_space_iteration_2(yhat, epsilon, ghx, ghu, constant, ghxx, ghuu, ghxu [, yhat_, ss], threads)
#     [y, ylat] = local_state_space_iteration_3(yhat, epsilon, ghx, ghu, ghxx, ghuu, ghxu, ghs2, ghxxx, ghuuu, ghxxu, ghxuu, ghxss, ghuss, ss, threads, pruning)
#     ynext = local_state_space_iteration_k(yhat, epsilon, dr, M_, options_, udr)
#     udr = folded_to_unfolded_dr(dr, M_, options_)
#
# _3, _k and folded_to_unfolded_dr are Dynare's own Fortran MEX files (compiled unchanged into libjdyn_mex.so, src/mex.jl); _2 (which is a C++
# MEX file in Dynare, with a MATLAB fallback matlab/missing/mex/local_state_space_iterations/local_state_space_iteration_2.m) is the Julia
# transition of the filters (columns are particles). Port of pydyn/pruned_ss.py's fn_local_state_space_iteration_*.

"A field of a struct-like value of the interpreter (an `MStruct` or the host of `M_`/`options_`), `nothing` when it has none."
function _lssi_field(S, name::AbstractString)
    S isa MStruct && return haskey(S, name) ? S[name] : nothing
    S isa HostStruct || return nothing
    try
        return get_field(S, name)
    catch e
        e isa Union{MatlabError,Unsupported} && return nothing
        rethrow()
    end
end

function _lssi_int(S, name, who)
    v = _lssi_field(S, name)
    (v isa Real || (v isa AbstractMatrix && length(v) == 1)) || merr("$who: cannot find `$name'")
    Int(round(Float64(v isa Real ? v : v[1])))
end

_lssi_isstruct(S) = S isa MStruct || S isa HostStruct

"Matrices of a MEX call: a 1-D value becomes a column."
_lssi_mat(v) = (a = farr(v); Matrix{Float64}(a))

function _lssi_back(v)
    v isa AbstractDict && return (s = MStruct(); for k in sort!(collect(keys(v))); s[String(k)] = _lssi_back(v[k]); end; s)
    v isa AbstractMatrix ? ret(Matrix{Float64}(v)) : v
end

function _lssi_call(name, nout, args...)
    try
        out = mex_call(name, nout, args...)
        return Any[_lssi_back(v) for v in out if v !== nothing]
    catch e
        e isa MexError && merr(e.msg)
        rethrow()
    end
end

"""
    local_state_space_iteration_2(yhat, epsilon, ghx, ghu, constant, ghxx, ghuu, ghxu[, yhat_, ss]) -> y or (y, y_)

Dynare's second-order transition of the columns of `yhat`; with the pruned state `yhat_` and the steady state `ss` also the pruned first-order
state `ghx*yhat_ + ghu*epsilon + ss`. (Dynare's C++ MEX file computes that part wrongly when there are more shocks than state variables; the MATLAB
fallback, `A_times_B_kronecker_C`, which this follows, does not.)
"""
function local_state_space_iteration_2(yhat::AbstractMatrix{Float64}, eps::AbstractMatrix{Float64}, ghx, ghu, constant, ghxx, ghuu, ghxu;
                                       yhat_=nothing, ss=nothing)
    N = size(yhat, 2)
    size(eps, 2) == N || merr("local_state_space_iteration_2: epsilon and yhat don't have the same number of columns")
    yq = yhat_ === nothing ? yhat : yhat_
    n, q = size(yhat, 1), size(eps, 1)
    size(ghxx, 2) == n * n && size(ghuu, 2) == q * q && size(ghxu, 2) == n * q || merr("local_state_space_iteration_2: inconsistent dimensions")
    m = size(ghx, 1)
    Z = Matrix{Float64}(undef, n * n + q * q + n * q, N)
    for j in 1:N
        for a in 1:n, b in 1:n
            Z[(a-1)*n+b, j] = yq[a, j] * yq[b, j]
        end
        for a in 1:q, b in 1:q
            Z[n*n+(a-1)*q+b, j] = eps[a, j] * eps[b, j]
        end
        for a in 1:n, b in 1:q
            Z[n*n+q*q+(a-1)*q+b, j] = yq[a, j] * eps[b, j]
        end
    end
    G = hcat(0.5 .* ghxx, 0.5 .* ghuu, ghxu)
    y = ghx * yhat .+ ghu * eps .+ G * Z .+ reshape(Float64.(vec(constant)), :, 1)
    yhat_ === nothing && return y
    y, ghx * yq .+ ghu * eps .+ reshape(Float64.(vec(ss)), :, 1)
end

bi!("local_state_space_iteration_2") do I, a, nout
    length(a) in (9, 11) || merr("local_state_space_iteration_2:: Wrong number of input arguments.")
    pruned = length(a) == 11
    (!pruned && nout > 1) && merr("local_state_space_iteration_2:: Numbers of input and output argument are inconsistent.")
    (pruned && nout != 2) && merr("local_state_space_iteration_2:: Numbers of input and output argument are inconsistent.")
    M = [_lssi_mat(v) for v in a[1:(pruned ? 10 : 8)]]
    r = local_state_space_iteration_2(M[1], M[2], M[3], M[4], M[5], M[6], M[7], M[8]; yhat_=pruned ? M[9] : nothing, ss=pruned ? M[10] : nothing)
    pruned ? Any[ret(r[1]), ret(r[2])] : Any[ret(r)]
end

bi!("local_state_space_iteration_3") do I, a, nout
    length(a) == 17 || merr("local_state_space_iteration_3: must have exactly 17 inputs")
    pruning = a[17] isa Bool ? a[17] : Float64(a[17]) == 1
    ((pruning && nout > 2) || (!pruning && nout > 1)) && merr("local_state_space_iteration_3: wrong number of output arguments")
    args = Any[i <= 15 ? _lssi_mat(a[i]) : a[i] for i in 1:17]
    args[16] = Float64(args[16] isa Real ? args[16] : args[16][1])
    args[17] = pruning
    _lssi_call("local_state_space_iteration_3", max(nout, 1), args...)
end

function _lssi_dr_dict(dr, who; fields=("order_var", "ys", "restrict_var_list"))
    _lssi_isstruct(dr) || merr("$who: 3rd argument (dr) should be a struct")
    d = Dict{String,Any}()
    for f in fields
        v = _lssi_field(dr, f)
        v === nothing && merr("$who: Field dr.$f should be a real dense vector")
        d[f] = _lssi_mat(v)
    end
    d
end

function _lssi_M_dict(M, who)
    _lssi_isstruct(M) || merr("$who: 4th argument (M) should be a struct")
    Dict{String,Any}(k => Float64(_lssi_int(M, k, who)) for k in ("nstatic", "npred", "nboth", "nfwrd", "exo_nbr"))
end

bi!("folded_to_unfolded_dr") do I, a, nout
    (length(a) == 3 && nout <= 1) || merr("folded_to_unfolded_dr: Must have exactly 3 inputs and 1 output")
    dr, M, opt = a
    _lssi_isstruct(dr) || merr("folded_to_unfolded_dr: 1st argument (dr) should be a struct")
    _lssi_isstruct(M) || merr("folded_to_unfolded_dr: 2nd argument (M) should be a struct")
    _lssi_isstruct(opt) || merr("folded_to_unfolded_dr: 3rd argument (options) should be a struct")
    order = _lssi_int(opt, "order", "folded_to_unfolded_dr")
    d = Dict{String,Any}()
    for i in 0:order
        v = _lssi_field(dr, "g_$i")
        v isa Union{Real,AbstractMatrix} || merr("folded_to_unfolded_dr: g_$i is not allocated in dr")
        d["g_$i"] = _lssi_mat(v)
    end
    _lssi_call("folded_to_unfolded_dr", 1, d, _lssi_M_dict(M, "folded_to_unfolded_dr"), Dict{String,Any}("order" => Float64(order)))
end

bi!("local_state_space_iteration_k") do I, a, nout
    (length(a) == 6 && nout <= 1) || merr("local_state_space_iteration_k: Must have exactly 5 inputs and 1 output")
    yhat, eps, dr, M, opt, udr = a
    _lssi_isstruct(M) || merr("local_state_space_iteration_k: 4th argument (M) should be a struct")
    _lssi_isstruct(opt) || merr("local_state_space_iteration_k: 5th argument (options) should be a struct")
    _lssi_isstruct(udr) || merr("local_state_space_iteration_k: 6th argument (udr) should be a struct")
    order = _lssi_int(opt, "order", "local_state_space_iteration_k")
    thr = _lssi_field(opt, "threads")
    thr === nothing && merr("local_state_space_iteration_k: Cannot find `threads' in options_")
    nt = _lssi_int(thr, "local_state_space_iteration_k", "local_state_space_iteration_k")
    ud = Dict{String,Any}()
    for i in 0:order
        v = _lssi_field(udr, "g_$i")
        v isa Union{Real,AbstractMatrix} || merr("local_state_space_iteration_k: g_$i is not allocated in dr")
        ud["g_$i"] = _lssi_mat(v)
    end
    _lssi_call("local_state_space_iteration_k", 1, _lssi_mat(yhat), _lssi_mat(eps), _lssi_dr_dict(dr, "local_state_space_iteration_k"),
               _lssi_M_dict(M, "local_state_space_iteration_k"),
               Dict{String,Any}("order" => Float64(order), "threads" => Dict{String,Any}("local_state_space_iteration_k" => Float64(nt))), ud)
end
