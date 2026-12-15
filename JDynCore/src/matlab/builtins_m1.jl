# fminsearch, fminunc, fmincon and lsqnonlin called by MATLAB code (a .m file, the .mod file's MATLAB lines, steady-state files): the
# optimisers of the Octave reference, not a generic minimiser (methods rule, audit rows 171-176). fminsearch and fminunc are Octave 8.4's own
# (src/fminsearch_octave.jl, src/fminunc_octave.jl); fmincon is the optim package's with Algorithm "active-set" (src/fmincon_octave.jl, the
# backend Dynare selects under Octave). Options the ports do not read are refused, never ignored; lsqnonlin is refused.

function _m1_objective(I, fh, shape, extra)
    f = _callable(I, fh)
    function F(v)
        r = try
            f(ret(reshape(Float64.(v), shape)), extra...)
        catch e
            (e isa Unsupported && e.kind == "complex") && throw(Unsupported("$(sprint(showerror, e)): the optimiser's objective returned a complex value", "complex"))
            rethrow()
        end
        x = farr(r)
        length(x) == 1 || merr("the objective function must return a scalar")
        Float64(real(x[1]))
    end
end

function _m1_check_options(opts::Dict{String,Any}, known, who::AbstractString)
    bad = sort!([k for k in keys(opts) if !(k in known) && !(opts[k] isa AbstractArray && isempty(opts[k]))])
    isempty(bad) || throw(Unsupported("$who with option(s) $(join(bad, ", ")): JDyn's port of Octave's $who reads only $(join(sort!(collect(known)), ", "))", "function"))
end
_m1_num(opts, name, default) = (v = get(opts, lowercase(name), nothing); (v === nothing || _isemptyarr(v)) ? default : Float64(scalar(v)))
_m1_str(opts, name, default) = (v = get(opts, lowercase(name), nothing); (v === nothing || _isemptyarr(v)) ? default : lowercase(strip(String(v))))

bi!("fminsearch") do I, a, nout
    length(a) >= 2 || merr("Invalid call to fminsearch")
    opts = _options(length(a) > 2 ? a[3] : nothing)
    _m1_check_options(opts, Set(["display", "maxfunevals", "maxiter", "tolfun", "tolx"]), "fminsearch")
    x0m = farr(a[2]); shape = size(x0m)
    F = _m1_objective(I, a[1], shape, length(a) > 3 ? Tuple(a[4:end]) : ())
    mfe = _m1_num(opts, "MaxFunEvals", nothing); mit = _m1_num(opts, "MaxIter", nothing)
    x, fval, exitflag, info = fminsearch_octave(F, vec(Float64.(x0m)); tol_x=_m1_num(opts, "TolX", 1e-4), tol_f=_m1_num(opts, "TolFun", 1e-4),
                                                max_fun_evals=mfe === nothing ? nothing : Int(mfe), max_iter=mit === nothing ? nothing : Int(mit))
    st = MStruct()
    st.iterations = Float64(info.iterations); st.funcCount = Float64(info.funcCount)
    st.algorithm = "Nelder-Mead simplex direct search"; st.message = info.message
    out = Any[ret(reshape(x, shape)), fval, Float64(exitflag), st]
    nout > 1 ? out[1:max(nout, 1)] : out[1]
end

bi!("fminunc") do I, a, nout
    length(a) >= 2 || merr("Invalid call to fminunc")
    nout > 4 && throw(Unsupported("fminunc with more than four outputs (the gradient and Hessian at the solution are not returned by the port)", "function"))
    opts = _options(length(a) > 2 ? a[3] : nothing)
    _m1_check_options(opts, Set(["display", "maxfunevals", "maxiter", "tolfun", "tolx", "findifftype", "autoscaling", "typicalx", "gradobj"]), "fminunc")
    x0m = farr(a[2]); shape = size(x0m)
    gradobj = _m1_str(opts, "GradObj", "off") == "on"
    f = _callable(I, a[1])
    local F, G
    if gradobj
        pair(v) = (r = f(ret(reshape(Float64.(v), shape))); length(r) == 2 || merr("fminunc: GradObj is on but the function does not return a gradient");
                   (Float64(real(scalar(r[1]))), vec(Float64.(real.(farr(r[2]))))))
        F = v -> pair(v)[1]
        G = v -> pair(v)
    else
        F = _m1_objective(I, a[1], shape, ())
        G = nothing
    end
    tx = get(opts, "typicalx", nothing)
    mfe = _m1_num(opts, "MaxFunEvals", nothing)
    x, fval, info, (iters, nsuc, nfev) = fminunc_octave(F, vec(Float64.(x0m)); maxiter=_m1_num(opts, "MaxIter", 400.0), maxfev=mfe === nothing ? nothing : Int(mfe),
        tolx=_m1_num(opts, "TolX", 1e-6), tolf=_m1_num(opts, "TolFun", 1e-6), central=_m1_str(opts, "FinDiffType", "forward") == "central",
        autoscale=_m1_str(opts, "AutoScaling", "off") == "on", typicalx=(tx === nothing || _isemptyarr(tx)) ? nothing : vec(Float64.(farr(tx))), gradfcn=G)
    st = MStruct()
    st.iterations = Float64(iters); st.successful = Float64(nsuc); st.funcCount = Float64(nfev)
    out = Any[ret(reshape(x, shape)), fval, Float64(info), st]
    nout > 1 ? out[1:max(nout, 1)] : out[1]
end

bi!("fmincon") do I, a, nout
    length(a) >= 2 || merr("Invalid call to fmincon")
    nout > 4 && throw(Unsupported("fmincon with more than four outputs (Dynare's own calls under Octave use four)", "function"))
    arg(i) = length(a) >= i ? a[i] : nothing
    for (i, nm) in ((3, "A"), (4, "b"), (5, "Aeq"), (6, "beq"), (9, "nonlcon"))
        v = arg(i)
        (v === nothing || _isemptyarr(v)) || throw(Unsupported("fmincon with $nm (the port handles bound constraints only)", "function"))
    end
    x0m = farr(a[2]); shape = size(x0m); n = length(x0m)
    bnd(i, d) = (v = arg(i); (v === nothing || _isemptyarr(v)) ? fill(d, n) : vec(Float64.(farr(v))))
    lb, ub = bnd(7, -Inf), bnd(8, Inf)
    opts = _options(arg(10))
    F = _m1_objective(I, a[1], shape, ())
    gather = nothing
    fm_opts = Dict{String,Any}(k => v for (k, v) in opts)
    for (k, v) in fm_opts
        v isa MStruct && throw(Unsupported("fmincon with a structure-valued option ($k)", "function"))
        fm_opts[k] = v isa AbstractString ? v : (v isa AbstractArray && length(v) != 1) ? vec(Float64.(v)) : (v isa AbstractArray ? Float64(scalar(v)) : v)
    end
    x, fval, cvg, outp = try
        fmincon_octave(F, vec(Float64.(x0m)), lb, ub; options=fm_opts)
    catch err
        err isa FminconError ? merr(err.msg) : rethrow()
    end
    st = MStruct()
    # the optim package's output structure (nonlin_min.m: niter, nobjf, lambda, constrviolation)
    st.niter = Float64(outp.niter); st.nobjf = Float64(outp.nobjf); st.lambda = ret(outp.lambda); st.constrviolation = Float64(outp.constrviolation)
    out = Any[ret(reshape(x, shape)), fval, Float64(cvg), st]
    nout > 1 ? out[1:max(nout, 1)] : out[1]
end

bi!("lsqnonlin") do I, a, nout
    throw(Unsupported("lsqnonlin (MATLAB's Optimization Toolbox; Octave 8.4 has none in core): not ported", "function"))
end
