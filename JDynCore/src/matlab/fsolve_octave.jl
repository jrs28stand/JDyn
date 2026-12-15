# Octave 8.4's fsolve.m (optimization/fsolve.m, with its private __fdjac__ and __dogleg__) for MATLAB code run by JDyn (steady-state files and
# the like): the trust-region dogleg method, its defaults and its exit flags, function evaluation for evaluation. The builtin used to hand the
# problem to a generic root finder (a silent method substitution). Options fsolve.m does not read are refused, not ignored.
#
#     [x, fval, info, output, fjac] = fsolve(fcn, x0, options)
#
# Supported: the options of `optimset("fsolve")` (AutoScaling, FinDiffType, FunValCheck, Jacobian, MaxFunEvals, MaxIter, Updating, TolFun, TolX,
# TypicalX), and Display, which fsolve.m never reads (it prints nothing, so it cannot move the result). Refused: OutputFcn, ComplexEqn = "on",
# a cell {fcn, jac}, Updating = "on" with more than 10 unknowns (Octave's qrupdate branch) and every option name that is not Octave's (MATLAB's
# Algorithm, MaxFunctionEvaluations, MaxIterations, FunctionTolerance, StepTolerance, SpecifyObjectiveGradient, ...: Octave's optimset only warns
# about them and fsolve.m then ignores them, which would silently change the method).

const _FSOLVE_DEFAULTS = (("AutoScaling", "off"), ("ComplexEqn", "off"), ("FunValCheck", "off"), ("FinDiffType", "forward"), ("Jacobian", "off"),
                          ("MaxFunEvals", zeros(0, 0)), ("MaxIter", 400.0), ("OutputFcn", zeros(0, 0)), ("Updating", "off"), ("TolFun", 1e-6),
                          ("TolX", 1e-6), ("TypicalX", zeros(0, 0)))
const _FSOLVE_OPTIONS = Set(lowercase(first(p)) for p in _FSOLVE_DEFAULTS)

"`optimset(\"fsolve\")`: fsolve's default options (`fsolve(\"defaults\")`)."
function _fsolve_default_options()
    s = MStruct()
    for (k, v) in _FSOLVE_DEFAULTS
        s[k] = v
    end
    s
end

# optimget: a field that is missing or empty gives the default
function _optget(o::Dict{String,Any}, name::AbstractString, default)
    v = get(o, lowercase(name), nothing)
    (v === nothing || _isemptyarr(v)) ? default : v
end
_onoff(v) = v isa AbstractString && lowercase(strip(v)) == "on"
_numopt(v) = v isa Real ? Float64(v) : Float64(scalar(v))

"Octave's `__dogleg__`: the double-dogleg trust-region step for `min ||r x - b||` subject to `||d .* x|| <= delta`."
function _fsolve_dogleg(r::AbstractMatrix{Float64}, b::Vector{Float64}, d::Vector{Float64}, delta::Float64)
    ox = octave_exact()
    nrm(v) = ox ? _onorm(v) : LinearAlgebra.norm(v)
    sq(v) = ox ? _gpow(v, 2.0) : v^2
    # a sparse Jacobian (fsolve.m disables updating then, so r is the Jacobian itself): `r \\ b` is Octave's sparse solve (UMFPACK), `r' * b` and
    # `r * s` are the sparse products
    x = if r isa SparseArrays.SparseMatrixCSC
        ox ? osparse_mldivide(r, b) : (F = lu(r; check=false); issuccess(F) ? F \ b : pinv(Matrix(r)) * b)
    elseif ox
        omldivide(r, b)
    else
        F = lu(r; check=false)
        issuccess(F) && size(r, 1) == size(r, 2) && rcond_ok(F, r) ? F \ b : pinv(r) * b
    end
    xn = nrm(d .* x)
    if xn > delta
        s = (ox && !(r isa SparseArrays.SparseMatrixCSC) ? vec(omtimes(r, b; ta=true)) : r' * b) ./ d
        sn = nrm(s)
        if sn > 0
            s = (s ./ sn) ./ d
            tn = nrm(ox && !(r isa SparseArrays.SparseMatrixCSC) ? vec(omtimes(r, s)) : r * s)
            snm = (sn / tn) / tn
            if snm < delta
                bn = nrm(b)
                dxn = delta / xn
                snmd = snm / delta
                t = (bn / sn) * (bn / xn) * snmd
                t -= dxn * sq(snmd) - sqrt(sq(t - dxn) + (1 - sq(dxn)) * (1 - sq(snmd)))
                alpha = dxn * (1 - sq(snmd)) / t
            else
                alpha = 0.0
            end
        else
            alpha = delta / xn
            snm = 0.0
        end
        x = alpha .* x .+ ((1 - alpha) * min(snm, delta)) .* s
    end
    x
end

"""
    fsolve_octave(F, x0, options; J=nothing, nargs...) -> (x, fval, info, output, fjac)

Octave 8.4's `fsolve`: `F(x::Vector) -> Vector` (the shape of `x0` is handled by the caller), `J(x) -> (fval, fjac)` when `Jacobian = "on"`.
`options` is the lowercase-keyed dictionary of the optimset structure. `output` is `(iterations, successful, funcCount)`.
"""
function fsolve_octave(F, x0::Vector{Float64}, o::Dict{String,Any}; J=nothing)
    ox = octave_exact()
    nrm(v) = ox ? _onorm(v) : LinearAlgebra.norm(v)
    sq(v) = ox ? _gpow(v, 2.0) : v^2
    pw(a, b) = ox ? _gpow(a, b) : a^b
    n = length(x0)
    has_jac = lowercase(String(_optget(o, "Jacobian", "off"))) == "on"
    cdif = lowercase(String(_optget(o, "FinDiffType", "forward"))) == "central"
    maxiter = _numopt(_optget(o, "MaxIter", 400.0))
    maxfev = _numopt(_optget(o, "MaxFunEvals", 100.0 * n))
    updating = _onoff(_optget(o, "Updating", "off"))
    typicalx = _optget(o, "TypicalX", ones(n))
    typicalx = typicalx isa Real ? fill(Float64(typicalx), n) : typicalx isa AbstractArray{Float64} ? vec(typicalx) : vec(Float64.(farr(typicalx)))
    autoscale = _onoff(_optget(o, "AutoScaling", "off"))
    dg = autoscale ? ones(n) : 1.0 ./ typicalx
    funvalchk = _onoff(_optget(o, "FunValCheck", "off"))
    tolx = _numopt(_optget(o, "TolX", 1e-6))
    tolf = _numopt(_optget(o, "TolFun", 1e-6))
    Fc = if funvalchk
        x -> begin
            fx = F(x)
            any(isnan, fx) && merr("fsolve: NaN value encountered")
            any(isinf, fx) && merr("fsolve: Inf value encountered")
            fx
        end
    else
        F
    end
    factor = 1.0
    niter = 1
    nfev = 1
    x = copy(x0)
    info = 0
    fval = Vector{Float64}(Fc(x))
    fn = nrm(fval)
    m = length(fval)
    macheps = eps(Float64)
    nsuciter = 0
    fjac = zeros(m, n)
    xn = 0.0
    delta = 0.0
    while niter < maxiter && nfev < maxfev && info == 0
        # function value and Jacobian (possibly by finite differences)
        if has_jac
            J === nothing && merr("fsolve: Jacobian = \"on\" needs a function that returns the Jacobian as its second output")
            fval, fjac = J(x)
            fval = Vector{Float64}(fval)
            size(fjac) == (m, n) || merr("fsolve: Jacobian size should be ($m,$n), not ($(size(fjac, 1)),$(size(fjac, 2)))")
            if fjac isa SparseArrays.SparseMatrixCSC
                fjac = SparseArrays.SparseMatrixCSC{Float64,Int}(fjac)
                updating = false                                  # fsolve.m: "If the Jacobian is sparse, disable Broyden updating."
            else
                fjac = Matrix{Float64}(fjac)
            end
            nfev += 1
        else
            fjac = _fsolve_fdjac(Fc, x, fval, typicalx, cdif)
            nfev += (1 + cdif) * length(x)
        end
        if autoscale
            jcn = fjac isa SparseArrays.SparseMatrixCSC ? [nrm(SparseArrays.nonzeros(fjac[:, j])) for j in 1:n] : [nrm(view(fjac, :, j)) for j in 1:n]          # norm (fjac, "columns").'
            if niter == 1
                dg = copy(jcn)
                dg[dg .== 0] .= 1.0
            else
                dg = max.(0.1 .* dg, jcn)
            end
        end
        if niter == 1
            xn = nrm(dg .* x)
            delta = factor * max(xn, 1.0)
        end
        lastratio = 0.0
        nfail = 0
        nsuc = 0
        decfac = 0.5
        while niter <= maxiter && nfev < maxfev && info == 0
            # trust-region model (dogleg) minimiser
            norm1 = maximum(sum(abs, fjac; dims=1); init=0.0)           # norm (fjac, 1)
            if norm1 < macheps * size(fjac, 1)
                info = -2
                break
            end
            s = -_fsolve_dogleg(fjac, fval, dg, delta)
            w = fval .+ (ox && !(fjac isa SparseArrays.SparseMatrixCSC) ? vec(omtimes(fjac, s)) : fjac * s)
            sn = nrm(dg .* s)
            niter == 1 && (delta = min(delta, sn))
            fval1 = Vector{Float64}(Fc(x .+ s))
            fn1 = nrm(fval1)
            nfev += 1
            actred = fn1 < fn ? 1 - sq(fn1 / fn) : -1.0
            t = nrm(w)
            if t < fn
                prered = 1 - sq(t / fn)
                ratio = actred / prered
            else
                prered = 0.0
                ratio = 0.0
            end
            # update delta
            if ratio < min(max(0.1, 0.8 * lastratio), 0.9)
                nsuc = 0
                nfail += 1
                delta *= decfac
                decfac = pw(decfac, 1.4142)
                if fn <= tolf * n * xn
                    info = 1
                elseif delta <= 1e1 * macheps * xn
                    info = -3
                    break
                end
            else
                lastratio = ratio
                decfac = 0.5
                nfail = 0
                nsuc += 1
                if abs(1 - ratio) <= 0.1
                    delta = 1.4142 * sn
                elseif ratio >= 0.5 || nsuc > 1
                    delta = max(delta, 1.4142 * sn)
                end
            end
            if ratio >= 1e-4
                x = x .+ s
                xn = nrm(dg .* x)
                fval = fval1
                fn = fn1
                nsuciter += 1
            end
            niter += 1
            # termination tests
            if fn <= tolf * n * xn
                info = 1
            elseif ratio >= 1e-4
                if sn <= tolx * xn
                    info = 2
                elseif actred < tolf
                    info = 3
                end
            end
            # criterion for recalculating the Jacobian
            (!updating || nfail == 2 || nsuciter < 2) && break
            # the scaled Broyden update
            u = fval1 .- w
            v = dg .* ((dg .* s) ./ sn)
            fjac = fjac .+ u * v'
        end
    end
    x, fval, Float64(info), (iterations=niter, successful=nsuciter, funcCount=nfev), fjac
end

"Octave's private `__fdjac__`: forward (or central) finite-difference Jacobian with the step `sqrt(eps) * sign(x) * max(|x|, typicalx)`."
function _fsolve_fdjac(F, x::Vector{Float64}, fvec::Vector{Float64}, typicalx::Vector{Float64}, cdif::Bool)
    n = length(x)
    fjac = zeros(length(fvec), n)
    if cdif
        err = cbrt(max(eps(Float64), 0.0))
        h = err .* max.(abs.(x), typicalx)
        for i in 1:n
            x1 = copy(x); x2 = copy(x)
            x1[i] += h[i]
            x2[i] -= h[i]
            fjac[:, i] = (F(x1) .- F(x2)) ./ (x1[i] - x2[i])
        end
    else
        err = sqrt(max(eps(Float64), 0.0))
        signp = sign.(x)
        signp[signp .== 0] .= 1.0
        h = err .* signp .* max.(abs.(x), typicalx)
        for i in 1:n
            x1 = copy(x)
            x1[i] += h[i]
            fjac[:, i] = (F(x1) .- fvec) ./ (x1[i] - x[i])
        end
    end
    fjac
end

# The refusals: everything fsolve.m does not read (or this port does not implement)
function _fsolve_check_options(o::Dict{String,Any}, n::Int)
    for k in keys(o)
        k in _FSOLVE_OPTIONS && continue
        k == "display" && continue          # fsolve.m never reads it
        throw(Unsupported("fsolve option '$k': Octave's fsolve.m does not read it (it supports $(join(sort(collect(first.(_FSOLVE_DEFAULTS))), ", ")), and Display, which changes nothing); refused rather than ignored", "function"))
    end
    isempty(_optget(o, "OutputFcn", zeros(0, 0))) || throw(Unsupported("fsolve option OutputFcn", "function"))
    _onoff(_optget(o, "ComplexEqn", "off")) && throw(Unsupported("fsolve option ComplexEqn = 'on' (complex equations in complex variables)", "function"))
    (_onoff(_optget(o, "Updating", "off")) && n > 10) && throw(Unsupported("fsolve option Updating = 'on' with more than 10 unknowns (Octave updates a QR factorisation, qrupdate, there)", "function"))
    for (k, allowed) in (("autoscaling", ("on", "off")), ("finDiffType", ("forward", "central")), ("funvalcheck", ("on", "off")), ("jacobian", ("on", "off")), ("updating", ("on", "off")))
        v = get(o, lowercase(k), nothing)
        (v === nothing || _isemptyarr(v)) && continue
        (v isa AbstractString && lowercase(strip(v)) in allowed) || throw(Unsupported("fsolve option $k = $(repr(v)) (fsolve.m accepts only $(join(allowed, ", ")))", "function"))
    end
    for k in ("tolx", "tolfun", "maxiter", "maxfunevals")
        v = get(o, k, nothing)
        (v === nothing || _isemptyarr(v)) && continue
        (is_num(v) && length(arr(v)) == 1) || throw(Unsupported("fsolve option $k must be a scalar", "function"))
    end
    nothing
end

bi!("fsolve") do I, a, nout
    _nargs(a, 2, 3, "fsolve")
    if length(a) == 1 && a[1] isa AbstractString && a[1] == "defaults"
        return _fsolve_default_options()
    end
    (a[1] isa Handle || a[1] isa AbstractString) ||
        throw(Unsupported("fsolve with a cell {fcn, jac} or another kind of function argument", "function"))
    x0m = farr(a[2])
    opts = _options(length(a) > 2 ? a[3] : nothing)
    shape = size(x0m)
    n = length(x0m)
    _fsolve_check_options(opts, n)
    f = a[1] isa Handle ? (args, no) -> call_handle(I, a[1], collect(Any, args), no) :
        (args, no) -> mcall(I, a[1], collect(Any, args), no, I.scope_stack[end])
    asvec(r) = (v = r isa AbstractArray || r isa Number ? r : farr(r); eltype(v) <: Real || throw(Unsupported("fsolve with complex values", "complex")); vec(Float64.(v)))
    fshape = Ref{Tuple}(())
    evalf(v) = (r = f((ret(reshape(Float64.(v), shape)),), 1); isempty(r) && merr("fsolve: function returns no value");
                fshape[] = size(farr(r[1])); asvec(farr(r[1])))
    has_jac = lowercase(String(_optget(opts, "Jacobian", "off"))) == "on"
    J = has_jac ? (v -> (r = f((ret(reshape(Float64.(v), shape)),), 2); length(r) < 2 && merr("fsolve: the function does not return a Jacobian");
                         (asvec(farr(r[1])), Matrix{Float64}(farr(r[2]))))) : nothing
    x, fval, info, output, fjac = fsolve_octave(evalf, vec(Float64.(x0m)), opts; J=J)
    st = MStruct()
    st.iterations = Float64(output.iterations); st.successful = Float64(output.successful); st.funcCount = Float64(output.funcCount)
    out = Any[ret(reshape(x, shape)), ret(reshape(fval, fshape[])), info, st, ret(fjac)]
    nout > 1 ? out[1:max(nout, 1)] : out[1]
end
