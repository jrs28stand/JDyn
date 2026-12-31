# Likelihood-based estimation of first-order DSGE models (port of pydyn/estimation.py, after Dynare 7.2's
# matlab/estimation/{dsge_likelihood, dynare_estimation_init, dynare_estimation_1, set_prior, posterior_sampler*,
# posterior_moments, marginal_density, check_bounds_and_definiteness_estimation}.m, matlab/hessian.m and
# matlab/optimization/{csminwel1, csminit1, bfgsi1, numgrad2, numgrad3, penalty_objective_function}.m).
#
#     m = JDyn.load("model.mod")
#     est = Estimation(m)                      # options and data file taken from the .mod file
#     est.names, est.x0                        # ordering of Dynare's bayestopt_.name / xparam1
#     log_likelihood(est, θ); log_prior(est, θ); log_posterior(est, θ)
#     mode = posterior_mode(est)               # csminwel (mode_compute=4), Hessian, Laplace approximation
#     mc = sample_posterior(est; mode)         # random-walk Metropolis-Hastings
#     res = estimate(m)                        # what the .mod file's estimation statement asks for
#
# The parameter vector is ordered as in Dynare: standard deviations of structural shocks, standard deviations of
# measurement errors, correlations of structural shocks, correlations of measurement errors, structural parameters;
# within each group in the order of the `estimated_params` block. The model object is never modified by an
# evaluation: every call works on copies of the parameter vector and the covariance matrices, recomputes the steady
# state and uses the parameters returned by the steady state (a `steady_state_model` block may update parameters).

struct EstimationError <: Exception
    msg::String
end
Base.showerror(io::IO, e::EstimationError) = print(io, "EstimationError: ", e.msg)

# ====================================================================== data files
_as_matrix(v::Real) = fill(Float64(v), 1, 1)
_as_matrix(v::AbstractMatrix{<:Real}) = Matrix{Float64}(v)
_as_matrix(v::AbstractVector{<:Real}) = reshape(Float64.(v), :, 1)
_as_matrix(v) = nothing

"""
    read_m_data(path) -> Dict{String,Vector{Float64}}

Run a MATLAB `.m` data file (a script that defines one vector per observed variable) with JDyn's MATLAB interpreter,
as Dynare's `load_m_file_data_legacy.m` does with `eval`, and return the vectors it defines.
"""
function read_m_data(path::AbstractString)
    text = read(path, String)
    out = Dict{String,Vector{Float64}}()
    try
        body, funcs = mparse(text)
        I = Interp(dirname(abspath(path)), nothing)
        sc = Scope(; vars=Dict{String,Any}())
        push!(I.scope_stack, sc)
        run_script(I, Unit(String(path), body, funcs), sc)
        for (k, v) in sc.vars
            M = _as_matrix(v)
            (M !== nothing && min(size(M)...) == 1) && (out[k] = vec(M))
        end
    catch e
        e isa Unsupported && throw(EstimationError("data file $path cannot be interpreted: $(e.msg)"))
        e isa MatlabError && throw(EstimationError("data file $path: MATLAB error: $(e.msg)"))
        e isa ParseError && throw(EstimationError("data file $path cannot be parsed: $(e.msg)"))
        rethrow()
    end
    out
end

function _read_csv(path)
    lines = strip.(readlines(path))
    a, b = findfirst(!isempty, lines), findlast(!isempty, lines)
    a === nothing && throw(EstimationError("empty data file $path"))
    lines = lines[a:b]
    header = strip.(split(lines[1], ','))
    length(header) > 1 && filter!(!isempty, lines)     # with one column an empty line is an empty cell: a missing observation
    rows = [strip.(split(l, ',')) for l in lines[2:end]]
    num(s) = (s == "" || lowercase(s) in ("nan", "na")) ? NaN : parse(Float64, s)
    out = Dict{String,Vector{Float64}}()
    for (j, name) in enumerate(header)
        col = try
            Float64[j <= length(r) ? num(r[j]) : NaN for r in rows]
        catch
            continue                              # a column of dates or labels
        end
        out[String(name)] = col
    end
    out
end

function _read_mat(path)
    d = mat_read(path)
    out = Dict{String,Vector{Float64}}()
    for (k, v) in d
        M = _as_matrix(v)
        (M !== nothing && min(size(M)...) == 1) && (out[String(k)] = vec(M))
    end
    out
end

"""
    load_data(source, varobs; base_dir=nothing) -> Matrix (periods x length(varobs))

`source` may be a Dict `name => series`, a matrix whose columns follow `varobs`, or the name of a `.m`, `.mat` or
`.csv` or `.xlsx` file (extension optional, as in Dynare; relative names are looked up in `base_dir`; `xls_sheet` and `xls_range`
select what is read from a spreadsheet, src/xlsx.jl).
"""
function load_data(source, varobs::AbstractVector{<:AbstractString}; base_dir=nothing, xls_sheet=nothing, xls_range=nothing)
    local table
    if source isa AbstractDict
        table = Dict{String,Vector{Float64}}(String(k) => Float64.(vec(v)) for (k, v) in source)
    elseif source isa AbstractString
        p = String(source)
        (!isabspath(p) && base_dir !== nothing) && (p = joinpath(base_dir, p))
        if !(lowercase(splitext(p)[2]) in (".m", ".mat", ".csv", ".xlsx", ".xls"))
            found = [p * e for e in (".m", ".mat", ".csv", ".xls", ".xlsx") if isfile(p * e)]
            length(found) == 1 || throw(EstimationError("data file $p: $(isempty(found) ? "no" : "more than one") file with extension .m, .mat, .csv, .xls or .xlsx"))
            p = found[1]
        end
        isfile(p) || throw(EstimationError("data file $p not found"))
        ext = lowercase(splitext(p)[2])
        table = if ext == ".m"
            read_m_data(p)
        elseif ext == ".mat"
            _read_mat(p)
        elseif ext in (".xlsx", ".xls")
            try
                read_xlsx_table(p, xls_sheet, xls_range)
            catch e
                e isa XlsxError ? throw(EstimationError("data file $p: $(e.msg)")) : rethrow()
            end
        else
            _read_csv(p)
        end
    elseif source isa AbstractMatrix
        size(source, 2) == length(varobs) || throw(EstimationError("data array must have one column per observed variable ($(length(varobs)))"))
        return Matrix{Float64}(source)
    else
        throw(EstimationError("unsupported data source $(typeof(source))"))
    end
    miss = [v for v in varobs if !haskey(table, v)]
    isempty(miss) || throw(EstimationError("observed variables not found in the data: $miss"))
    cols = [table[v] for v in varobs]
    length(unique(length.(cols))) == 1 || throw(EstimationError("observed variables have different numbers of observations"))
    reduce(hcat, cols)
end

"""
`load_data` with the result kept in the model's cache: Dynare reads the data file once per estimation, while JDyn's smoother asks for the data at
every posterior draw. A file that has changed (time or size) is read again; other sources are not cached.
"""
function _load_data_once(m, source, varobs; kw...)
    source isa AbstractString || return load_data(source, varobs; base_dir=m.mod_dir, kw...)
    p = isabspath(source) ? String(source) : joinpath(m.mod_dir, source)
    st = [(e, mtime(p * e), filesize(p * e)) for e in ("", ".m", ".mat", ".csv", ".xls", ".xlsx") if isfile(p * e)]
    key = (p, st, collect(String, varobs), repr(values(kw)))
    c = get(m.cache, :data_file, nothing)
    c === nothing || !isequal(c[1], key) || return copy(c[2]::Matrix{Float64})
    X = load_data(source, varobs; base_dir=m.mod_dir, kw...)
    X isa Matrix{Float64} && (m.cache[:data_file] = (key, copy(X)))
    X
end

# ====================================================================== numerical Hessian
"""
    hessian(f, x; gstep=(1e-2, 1.0))

Numerical Hessian of a scalar function, the algorithm of Dynare's `hessian.m` (Abramowitz and Stegun 25.3.23 and
25.3.27) with the same step sizes.
"""
function hessian(func, x::AbstractVector, gstep=(1e-2, 1.0))
    x = Float64.(x)
    n = length(x)
    h1 = max.(abs.(x), sqrt(gstep[1])) .* eps()^(1 / 6) .* gstep[2]
    h_1 = copy(h1)
    h1 = (x .+ h1) .- x
    h_1 = x .- (x .- h_1)
    f0 = func(x)
    f1, f_1 = zeros(n), zeros(n)
    for i in 1:n
        xh = copy(x)
        xh[i] = x[i] + h1[i]
        f1[i] = func(xh)
        xh[i] = x[i] - h_1[i]
        f_1[i] = func(xh)
    end
    temp = f1 .+ f_1 .- f0
    hh = zeros(n, n)
    for i in 1:n
        hh[i, i] = (f1[i] + f_1[i] - 2 * f0) / (h1[i] * h_1[i])
        for j in i+1:n
            xp, xm = copy(x), copy(x)
            xp[i] = x[i] + h1[i]; xp[j] = x[j] + h_1[j]
            xm[i] = x[i] - h1[i]; xm[j] = x[j] - h_1[j]
            hh[i, j] = hh[j, i] = -(-func(xp) - func(xm) + temp[i] + temp[j]) / (2 * h1[i] * h_1[j])
        end
    end
    hh
end

# ====================================================================== csminwel (mode_compute=4)
"""
    penalty_objective(fcn, x, base_penalty) -> (f, ok)

`penalty_objective_function.m`: `fcn(x)` returns `(fval, info, penalty)` like `dsge_likelihood`; a rejected point is
valued `base_penalty + penalty`.
"""
function penalty_objective(fcn, x, base_penalty)
    r = fcn(x)
    fval, info, pen = r[1], r[2], r[3]
    # an objective with its own exit_flag (osr.objective: always 1, also at a rejected point) passes it as a fourth element
    ok = (length(r) >= 4 && r[4] isa Union{Bool,Real} && !(r[4] isa AbstractArray)) ? Bool(r[4]) : info == 0
    info != 0 ? (base_penalty + pen, ok) : (fval, ok)
end

# csminwel1.m's get_num_grad: numgrad2 (one-sided), numgrad3 and numgrad5 (central, 2 and 4 points), numgrad3_ and numgrad5_ (as numgrad3 and
# numgrad5, but a component whose point is a local minimum of the objective on the sampled points gets the derivative 0). Ports of
# Dynare 7.2's matlab/optimization/numgrad{2,3,5,3_,5_}.m (step_length_correction with rescale_step_length = 0 is 1: the step is epsilon).
# numgrad5_.m does not restore x(i) at the end of the loop (numgrad5.m does, line 57): every later component is differentiated at a point
# shifted by -2h in the earlier ones. Believed Dynare bug `numgrad5-unrestored-x` (pydyn's id): restored by default, as Dynare has it with
# replicate_dynare_bugs.
function _numgrad(method, fcn, f0, x0, penalty, epsilon; replicate_dynare_bugs::Bool=false)
    method in (2, 3, 5, 13, 15) || throw(EstimationError("csminwel1: Unknown method for gradient evaluation!"))
    n = length(x0)
    g = zeros(n)
    badg = false
    x = copy(x0)
    h = epsilon
    fv(x) = penalty_objective(fcn, x, penalty)[1]
    for i in 1:n
        xi = x[i]
        if method == 2
            x[i] = xi + h
            g0 = (fv(x) - f0) / h
        elseif method == 3 || method == 13
            x[i] = xi + h
            f1 = fv(x)
            x[i] = xi - h
            f2 = fv(x)
            g0 = (method == 13 && f0 < f1 && f0 < f2) ? 0.0 : (f1 - f2) / (2 * h)
        else
            x[i] = xi + h
            f1 = fv(x)
            x[i] = xi - h
            f2 = fv(x)
            x[i] = xi + 2 * h
            f3 = fv(x)
            x[i] = xi - 2 * h
            f4 = fv(x)
            g0 = (method == 15 && f0 < f1 && f1 < f3 && f0 < f2 && f2 < f4) ? 0.0 : (8 * (f1 - f2) + f4 - f3) / (12 * h)
        end
        if abs(g0) < 1e15
            g[i] = g0
        else
            g[i] = 0.0
            badg = true
        end
        # numgrad5_ (method 15) leaves x(i) at xi - 2h: it matters for the components after i only
        (method == 15 && i < n && dynare_bug("numgrad5-unrestored-x", replicate_dynare_bugs)) || (x[i] = xi)
    end
    g, badg, (method == 2 ? n : (method == 3 || method == 13) ? 2n : 4n)
end

# bfgsi1.m. Products as Octave computes them (reference dgemv/ddot, src/octave_arith.jl): the path of csminwel depends on their last bits.
function _bfgsi(H0, dg, dx)
    Hdg = _gemv(H0, dg)
    dgdx = _odot(dg, dx)
    abs(dgdx) > 1e-12 || return H0
    H0 + (1 + _odot(dg, Hdg) / dgdx) * (dx * dx') / dgdx - (dx * Hdg' + Hdg * dx') / dgdx
end

function _csminit(fcn, x0, penalty, f0, g0, badg, H0)
    ANGLE, THETA, FCHANGE, MINLAMB, MINDFAC = 0.005, 0.3, 1000.0, 1e-9, 0.01
    fcount = 0
    lambda = 1.0
    xhat = copy(x0)
    fhat = f0
    g = g0
    gnorm = _onorm(g)               # csminit1.m; norms, products and powers as Octave's (src/octave_arith.jl)
    retcode = 0
    if gnorm < 1e-12 && !badg
        return fhat, xhat, fcount, 1
    end
    dx = _gemv(-H0, g)
    dxnorm = _onorm(dx)
    dxnorm > 1e12 && (dx = dx * FCHANGE / dxnorm)
    dfhat = _odot(dx, g0)
    if !badg
        a = -dfhat / (gnorm * dxnorm)
        if a < ANGLE
            dx = dx - (ANGLE * dxnorm / gnorm + dfhat / (gnorm * gnorm)) * g
            dfhat = _odot(dx, g)
            dxnorm = _onorm(dx)
        end
    end
    done = false
    factor = 3.0
    shrink = true
    lambdaMax = Inf
    lambdaPeak = 0.0
    fPeak = f0
    while !done
        dxtest = x0 + dx * lambda
        f = penalty_objective(fcn, dxtest, penalty)[1]
        if f < fhat
            fhat = f
            xhat = dxtest
        end
        fcount += 1
        shrinkSignal = (!badg && (f0 - f < max(-THETA * dfhat * lambda, 0.0))) || (badg && (f0 - f) < 0)
        growSignal = !badg && (lambda > 0 && (f0 - f > -(1 - THETA) * dfhat * lambda))
        if shrinkSignal && (lambda > lambdaPeak || lambda < 0)
            if lambda > 0 && (!shrink || lambda / factor <= lambdaPeak)
                shrink = true
                factor = _gpow(factor, 0.6)
                while lambda / factor <= lambdaPeak
                    factor = _gpow(factor, 0.6)
                end
                if abs(factor - 1) < MINDFAC
                    retcode = abs(lambda) < 4 ? 2 : 7
                    done = true
                end
            end
            (lambda < lambdaMax && lambda > lambdaPeak) && (lambdaMax = lambda)
            lambda = lambda / factor
            if abs(lambda) < MINLAMB
                if lambda > 0 && f0 <= fhat
                    lambda = -lambda * _gpow(factor, 6.0)          # try going against the gradient, which may be inaccurate
                else
                    retcode = lambda < 0 ? 6 : 3
                    done = true
                end
            end
        elseif (growSignal && lambda > 0) || (shrinkSignal && (lambda <= lambdaPeak && lambda > 0))
            if shrink
                shrink = false
                factor = _gpow(factor, 0.6)
                if abs(factor - 1) < MINDFAC
                    retcode = abs(lambda) < 4 ? 4 : 7
                    done = true
                end
            end
            if f < fPeak && lambda > 0
                fPeak = f
                lambdaPeak = lambda
                lambdaMax <= lambdaPeak && (lambdaMax = lambdaPeak * factor * factor)
            end
            lambda = lambda * factor
            if abs(lambda) > 1e20
                retcode = 5
                done = true
            end
        else
            done = true
            retcode = factor < 1.2 ? 7 : 0
        end
    end
    fhat, xhat, fcount, retcode
end

const _CSMINWEL_MESSAGES = Dict(0 => "normal step", 1 => "zero gradient", 6 => "smallest step still improving too slow, reversed gradient",
    5 => "largest step still improving too fast", 4 => "back and forth on step length never finished",
    2 => "back and forth on step length never finished", 3 => "smallest step still improving too slow",
    7 => "warning: possible inaccuracy in H matrix", 8 => "warning: iteration count termination", -1 => "Bad initial parameter.",
    101 => "stuck")

"""
    csminwel(fcn, x0; H0, crit, nit, method, epsilon, rng) -> (fh, xh, gh, H, itct, fcount, retcode, message)

Sims' csminwel as Dynare's `csminwel1.m` (mode_compute=4) with numerical gradients (`gradient_method` 2 or 3,
`gradient_epsilon`). `fcn(x)` returns `(fval, info, penalty)`.
"""
function csminwel(fcn, x0::AbstractVector; H0=nothing, crit=1e-7, nit=1000, method=2, epsilon=1e-6, rng=Random.default_rng(),
                  gradfcn=nothing, replicate_dynare_bugs::Bool=false)
    # compiled once for every objective function
    fcn isa _Fn && (gradfcn === nothing || gradfcn isa _Fn) ||
        return csminwel(fcn isa _Fn ? fcn : _Fn{Any}(fcn), x0; H0, crit, nit, method, epsilon, rng, gradfcn=gradfcn === nothing ? nothing : _Fn{Any}(gradfcn), replicate_dynare_bugs)
    nx = length(x0)
    H0 = H0 === nothing ? 1e-4 * Matrix{Float64}(I, nx, nx) : H0
    penalty = 1e8
    fcount = 0
    # analytic gradient (csminwel1.m with grad = 1): `gradfcn(x) -> (fval, info, penalty, grad)` (dsge_likelihood's DLIK), and
    # `[~,cost_flag,g] = penalty_objective_function(x, ...)` for a new gradient (badg = ~cost_flag); Dynare takes g2, g3 and gh at x1
    # gradfcn may return a fifth element, badg itself (osr.objective's exit_flag is always 1); otherwise badg = (info != 0)
    gbad(r) = length(r) >= 5 ? Bool(r[5]) : r[2] != 0
    agrad(xg) = (r = gradfcn(xg); fcount += 1; (Vector{Float64}(vec(r[4])), gbad(r)))
    gpt(xp) = (xp != x1 && dynare_bug("csminwel-analytic-gradient", replicate_dynare_bugs)) ? x1 : xp
    x1 = x0
    if gradfcn === nothing
        f0, ok = penalty_objective(fcn, x0, penalty)
        fcount += 1
        ok || return nothing, nothing, nothing, nothing, 0, fcount, -1, _CSMINWEL_MESSAGES[-1]
        g, badg, fcg = _numgrad(method, fcn, f0, x0, penalty, epsilon; replicate_dynare_bugs=replicate_dynare_bugs)
        fcount += fcg
    else
        r0 = gradfcn(x0)
        fcount += 1
        gbad(r0) && return nothing, nothing, nothing, nothing, 0, fcount, -1, _CSMINWEL_MESSAGES[-1]
        f0 = r0[2] != 0 ? penalty + r0[3] : r0[1]; g = Vector{Float64}(vec(r0[4])); badg = false
    end
    x = Float64.(x0); f = f0; H = H0
    done = false
    itct = 0
    fh = f; xh = x; gh = nothing; retcodeh = 0
    while !done
        penalty = f
        g1 = g2 = g3 = nothing
        itct += 1
        f1, x1, fc, retcode1 = _csminit(fcn, x, penalty, f, g, badg, H)
        fcount += fc
        local f2, f3, x2, x3, badg1, badg2, badg3, retcode2, retcode3
        badg1 = true
        if retcode1 != 1
            if retcode1 == 2 || retcode1 == 4
                wall1 = true; badg1 = true
            elseif gradfcn !== nothing
                g1, badg1 = agrad(x1)
                wall1 = badg1
            else
                g1, badg1, fcg = _numgrad(method, fcn, f1, x1, penalty, epsilon; replicate_dynare_bugs=replicate_dynare_bugs)
                fcount += fcg
                wall1 = badg1
            end
            if wall1
                Hcliff = H + Diagonal(diag(H) .* rand(rng, nx))
                f2, x2, fc, retcode2 = _csminit(fcn, x, penalty, f, g, badg, Hcliff)
                fcount += fc
                if f2 < f
                    if retcode2 == 2 || retcode2 == 4
                        wall2 = true; badg2 = true
                    elseif gradfcn !== nothing
                        g2, badg2 = agrad(gpt(x2))
                        wall2 = badg2
                    else
                        g2, badg2, fcg = _numgrad(method, fcn, f2, x2, penalty, epsilon; replicate_dynare_bugs=replicate_dynare_bugs)
                        fcount += fcg
                        wall2 = badg2
                    end
                    if wall2
                        if _onorm(x2 - x1) < 1e-13
                            f3 = f; x3 = x; badg3 = true; retcode3 = 101
                        else
                            gcliff = ((f2 - f1) / _gpow(_onorm(x2 - x1), 2.0)) * (x2 - x1)
                            f3, x3, fc, retcode3 = _csminit(fcn, x, penalty, f, gcliff, false, Matrix{Float64}(I, nx, nx))
                            fcount += fc
                            if retcode3 == 2 || retcode3 == 4
                                badg3 = true
                            elseif gradfcn !== nothing
                                g3, badg3 = agrad(gpt(x3))
                            else
                                g3, badg3, fcg = _numgrad(method, fcn, f3, x3, penalty, epsilon; replicate_dynare_bugs=replicate_dynare_bugs)
                                fcount += fcg
                            end
                        end
                    else
                        f3 = f; x3 = x; badg3 = true; retcode3 = 101
                    end
                else
                    f3 = f; x3 = x; badg3 = true; retcode3 = 101
                end
            else
                f2 = f; f3 = f; x2 = x; x3 = x; badg2 = true; badg3 = true; retcode2 = 101; retcode3 = 101
            end
        else
            f2 = f; f3 = f; f1 = f; retcode2 = retcode1; retcode3 = retcode1
            x1 = x; x2 = x; x3 = x; badg2 = true; badg3 = true
        end
        # how to pick gh and xh
        badgh = true
        if f3 < f - crit && !badg3 && f3 < f2 && f3 < f1
            fh, xh, gh, badgh, retcodeh = f3, x3, g3, badg3, retcode3
        elseif f2 < f - crit && !badg2 && f2 < f1
            fh, xh, gh, badgh, retcodeh = f2, x2, g2, badg2, retcode2
        elseif f1 < f - crit && !badg1
            fh, xh, gh, badgh, retcodeh = f1, x1, g1, badg1, retcode1
        else
            ih = argmin([f1, f2, f3])
            fh = [f1, f2, f3][ih]
            xh = (x1, x2, x3)[ih]
            retcodeh = (retcode1, retcode2, retcode3)[ih]
            badgh = true
            if gh === nothing                   # Dynare recomputes the gradient only when `gh` is empty (first iteration)
                if gradfcn !== nothing
                    gh, badgh = agrad(gpt(xh))
                else
                    gh, badgh, fcg = _numgrad(method, fcn, fh, xh, penalty, epsilon; replicate_dynare_bugs=replicate_dynare_bugs)
                    fcount += fcg
                end
            end
        end
        stuck = abs(fh - f) < crit
        if !badg && !badgh && !stuck
            H = _bfgsi(H, gh - g, xh - x)
        end
        if itct > nit
            done = true
            retcodeh = 8
        elseif stuck
            done = true
        end
        f = fh; x = xh; g = gh; badg = badgh
    end
    fh, xh, gh, H, itct, fcount, retcodeh, get(_CSMINWEL_MESSAGES, retcodeh, "unaccounted case")
end

# ====================================================================== results
"Posterior mode (or maximum-likelihood estimate)."
mutable struct ModeResult
    x::Vector{Float64}                 # mode, ordered as Estimation.names
    names::Vector{String}
    log_posterior::Float64             # log posterior kernel (log likelihood for ML) at the mode
    hessian::Union{Nothing,Matrix{Float64}}      # Hessian of minus the log posterior
    inv_hessian::Union{Nothing,Matrix{Float64}}  # posterior covariance approximation
    laplace::Float64                   # Laplace approximation of the log marginal data density
    success::Bool
    message::String
    nfev::Int
    iterations::Int
    stages::Vector{NamedTuple}         # one entry per optimiser run (mode_compute, then additional_optimizer_steps)
    # Dynare's `invhess` where it is not a usable covariance matrix (a diagonal element <= 0, or a Hessian with a non-positive diagonal:
    # complex then): reported in oo_.posterior.optimization.Variance and as the (complex) standard deviations; `nothing` otherwise
    inv_hessian_dyn::Any
end
ModeResult(x, names, lp, h, ih, lap, ok, msg, nfev, it, st) = ModeResult(x, names, lp, h, ih, lap, ok, msg, nfev, it, st, nothing)
ModeResult(x, names, lp, h, ih, lap, ok, msg, nfev, it) = ModeResult(x, names, lp, h, ih, lap, ok, msg, nfev, it, NamedTuple[], nothing)
ModeResult(x, names, lp; kw...) = ModeResult(x, names, lp, nothing, nothing, NaN, true, "", 0, 0)

"Standard deviations from the inverse Hessian (NaN if it could not be computed)."
mode_std(m::ModeResult) = m.inv_hessian === nothing ? fill(NaN, length(m.x)) : sqrt.(diag(m.inv_hessian))

"""
Dynare's `stdh = sqrt(diag(invhess))` where `invhess` has non-positive diagonal elements (dynare_estimation_1.m takes the square root
of a negative variance in complex arithmetic): a vector of `Any`, real where the imaginary part is zero, `ComplexF64` otherwise.
"""
dynare_std(invhess::AbstractMatrix) = Any[d isa Real && !(d < 0) ? sqrt(d) : (v = sqrt(complex(d)); imag(v) == 0 ? real(v) : v) for d in diag(invhess)]
"""
`invhess` of dynare_estimation_1.m for a Hessian `hh` that does not give a usable covariance matrix: `hsd = sqrt(diag(hh))` is complex
for a negative diagonal element, and `inv(hh./(hsd*hsd'))./(hsd*hsd')` then complex too. `nothing` for a Hessian with NaN / Inf.
"""
function dynare_inverse_hessian(hh::AbstractMatrix)
    all(isfinite, hh) || return nothing
    d = diag(hh)
    all(>(0), d) && return inverse_hessian(hh)
    # sqrt(diag(hh)) is real when no element is negative (a zero gives 0/0 = NaN below), complex otherwise
    hsd = all(>=(0), d) ? sqrt.(d) : sqrt.(complex.(d))
    s = hsd * hsd'                                     # Octave's hsd*hsd' (conjugate transpose)
    eltype(s) <: Complex && all(x -> imag(x) == 0, s) && (s = real.(s))      # every diagonal element is negative: Octave narrows s to a real matrix
    S = hh ./ s
    # Octave's inv of a matrix with a NaN is all NaN, with an Inf (and no NaN) all Inf
    all(isfinite, S) || return fill(any(isnan, S) ? NaN : Inf, size(hh)) ./ s
    eltype(S) <: Real && octave_exact() && return oinv(Matrix{Float64}(S)) ./ s
    inv(S) ./ s
end

# the inverse Hessian a mode carries (nothing where not usable) and Dynare's invhess for the cases it is not
function _set_inv_hessian!(mode::ModeResult, hh::AbstractMatrix)
    mode.inv_hessian = nothing
    mode.inv_hessian_dyn = nothing
    if all(isfinite, hh) && all(>(0), diag(hh))
        ih = inverse_hessian(hh)
        if any(<=(0), diag(ih))                        # not positive definite (noisy Hessians)
            mode.inv_hessian_dyn = ih
        else
            mode.inv_hessian = ih
        end
    elseif all(isfinite, hh)
        mode.inv_hessian_dyn = dynare_inverse_hessian(hh)
    else
        # dynare_estimation_1.m inverts whatever hh is: Octave's inv of a matrix with a NaN is all NaN, with an Inf all Inf
        dg = diag(hh)
        S = all(>=(0), dg) ? hh ./ (sqrt.(dg) * transpose(sqrt.(dg))) : hh ./ (sqrt.(complex.(dg)) * transpose(sqrt.(complex.(dg))))
        mode.inv_hessian_dyn = fill(any(isnan, S) ? NaN : Inf, size(hh))
    end
    mode
end

"Output of the Metropolis-Hastings sampler: draws are (chains, replic, parameters)."
struct MCMCResult
    draws::Array{Float64,3}
    log_posterior::Matrix{Float64}
    acceptance_rate::Vector{Float64}
    names::Vector{String}
    x0::Matrix{Float64}                # initial point of each chain
    drop::Float64
    accepted::Matrix{Bool}
    neval::Union{Nothing,Matrix{Float64}}      # function evaluations per iteration (src/mcmc_driver.jl)
    info::Dict{Symbol,Any}                     # sampler, proposal, generator states of the chains ... (src/mcmc_driver.jl)
end
MCMCResult(draws, log_posterior, acceptance_rate, names, x0, drop, accepted) =
    MCMCResult(draws, log_posterior, acceptance_rate, names, x0, drop, accepted, nothing, Dict{Symbol,Any}())

"Draws after discarding the first `floor(drop*replic)` of every chain (Dynare's `CutSample`), pooled: (draws, parameters)."
function kept_draws(mc::MCMCResult; drop=mc.drop)
    first = floor(Int, drop * size(mc.draws, 2))
    d = mc.draws[:, first+1:end, :]
    reshape(permutedims(d, (2, 1, 3)), :, size(d, 3))
end

"""
    posterior_moments(x, mh_conf_sig) -> (mean, median, var, hpd, deciles)

Dynare's `posterior_moments.m`: the HPD interval is the shortest interval holding `mh_conf_sig` of the sorted draws,
deciles are order statistics at `round(k/10 * N)`.
"""
function posterior_moments(x::AbstractVector, mh_conf_sig=0.9)
    xx = sort(Float64.(x))
    n = length(xx)
    post_mean, post_var = mean_(xx), var_(xx)
    post_median = iseven(n) ? (xx[n÷2] + xx[n÷2+1]) / 2 : xx[(n+1)÷2]
    hpd_draws = round_half_up((1 - mh_conf_sig) * n)
    hpd = fill(NaN, 2)
    if hpd_draws > 2
        # MATLAB: jj = n - hpd_draws, kk(ii) = xx(jj+ii-1) - xx(ii)
        kk = [xx[(n - hpd_draws) + ii - 1] - xx[ii] for ii in 1:hpd_draws]
        kmin, idx = findmin(kk)
        hpd = [xx[idx], xx[idx] + kmin]
    end
    dec = n > 9 ? [xx[max(1, round_half_up(k / 10 * n))] for k in 1:9] : fill(NaN, 9)
    post_mean, post_median, post_var, hpd, dec
end
# Octave's mean and var (mean.m: sum/n; var.m: sumsq(center(x))/(n-1)): sequential sums, as liboctave's reductions (Julia's `sum` of
# an array is pairwise)
mean_(x) = _ssum(x) / length(x)
var_(x) = length(x) == 1 ? (isfinite(x[1]) ? 0.0 : NaN) : (m = mean_(x); _osumsq(x .- m) / (length(x) - 1))     # Octave: var of one finite value is 0, of NaN/Inf NaN
round_half_up(x) = Int(floor(x + 0.5))

# ====================================================================== the estimation object
const _COSMETIC_EST = Set(["nograph", "nodisplay", "graph_format", "TeX", "tex", "nodiagnostic", "console_mode", "silent_optimizer",
    "plot_priors", "debug", "noprint", "no_graph.posterior", "graph_save_formats", "dirname", "verbosity", "mode_check.nolik",
    "mode_check.neighbourhood_size", "mode_check.symmetric_plots",
    "noconstant", "updated_covariance"])     # no effect in Dynare 7.2 (NO_EFFECT_OPTIONS, src/option_policy.jl)
# options the code acts on
const _HONOURED_EST = Set(["first_period", "datafile", "xls_sheet", "xls_range", "first_date", "first_obs", "nobs", "loglinear", "logdata", "prefilter", "presample", "lik_init",
    "diffuse_filter", "kalman_algo", "kalman_tol", "diffuse_kalman_tol", "riccati_tol", "prior_trunc", "mode_compute", "mh_replic",
    "mh_nblck", "mh_jscale", "mh_drop", "mh_init_scale_factor", "order", "use_univariate_filters_if_singularity_is_detected",
    "rescale_prediction_error_covariance", "cova_compute", "mh_conf_sig", "optim_opt", "gstep", "Harvey_scale_factor",
    "lyapunov_complex_threshold", "lyapunov_db", "lyapunov_srs", "lyapunov_doubling_tol", "lyapunov_fp", "lyapunov_fixed_point_tol", "mode_check.status", "nodiagnostic",
    "smoother", "filtered_vars", "filter_step_ahead", "filter_covariance", "smoothed_state_uncertainty", "filter_decomposition", "forecast", "forecasts.conf_sig",
    "smc_posterior_mode_estimation", "sub_draws", "nodecomposition", "ar", "conditional_variance_decomposition", "contemporaneous_correlation", "moments_varendo",
    "bayesian_irf", "irf", "irf_shocks", "relative_irf", "consider_all_endogenous", "consider_all_endogenous_and_auxiliary",
    "consider_only_observed", "posterior_max_subsample_draws", "heteroskedastic_filter",
    "mode_file", "load_mh_file", "mh_recover", "posterior_sampling_method", "posterior_sampler_options", "mcmc_jumping_covariance",
    "mh_tune_jscale", "mh_tune_guess", "load_results_after_load_mh", "dsge_var", "dsge_varlag", "endogenous_prior",
    "endogenous_prior_observations", "endogenous_prior_finite_sample", "endogenous_prior_lags",      # JDyn's own (src/endogenous_prior.jl)
    "mh_posterior_mode_estimation", "selected_variables_only", "fast_kalman_filter", "conditional_likelihood", "gradient_epsilon", "gradient_method",
    "convergence.geweke.geweke_interval", "convergence.geweke.taper_steps", "convergence.rafterylewis.indicator", "convergence.rafterylewis.qrs",
    "convergence.brooksgelman.plotrows", "additional_optimizer_steps", "no_init_estimation_check_first_obs",
    "mh_initialize_from_previous_mcmc.status", "mh_initialize_from_previous_mcmc.directory", "mh_initialize_from_previous_mcmc.record",
    "mh_initialize_from_previous_mcmc.prior", "estimate_initial_states_endogenous_prior",
    # read through the statement's options_ (stoch_options): first_order's QZ threshold, steady-state solver and AIM switch; the smoother's singularity rule
    "qz_zero_threshold", "solve_algo", "aim_solver", "use_univariate_smoother_if_singularity_is_detected", "smoother_redux", "huge_number",
    "mh_tune_jscale.maxiter", "mh_tune_jscale.stepsize", "mh_tune_jscale.rho", "mh_tune_jscale.c1", "mh_tune_jscale.c2", "mh_tune_jscale.c3",
    "estimation.moments_posterior_density.indicator", "estimation.moments_posterior_density.gridpoints",
    "estimation.moments_posterior_density.kernel_function", "estimation.moments_posterior_density.bandwidth",
    "dr_cycle_reduction", "dr_cycle_reduction_tol", "dr_cycle_reduction_maxiter", "dr_logarithmic_reduction", "dr_logarithmic_reduction_tol",
    "dr_logarithmic_reduction_maxiter",
    "skewed_kalman.prune_tol", "skewed_kalman.mvnlogcdf", "skewed_kalman.rank_deficiency_transform",      # kalman_algo=5 (src/skewed_kalman.jl)
    "analytic_Hessian", "conditional_likelihood.order", "initialize_estimated_parameters_with_the_prior_mode",
    "marginal_data_density.harmonic_mean.tolerance", "hessian.use_penalized_objective", "mh_init_scale", "use_calibration_initialization"])
# preprocessor option names -> the names used here
const _EST_ALIASES = Dict("conditional_likelihood.status" => "conditional_likelihood", "posterior_sampler_options.posterior_sampling_method" => "posterior_sampling_method",
    "posterior_sampler_options.sampling_opt" => "posterior_sampler_options", "MCMC_jumping_covariance" => "mcmc_jumping_covariance",
    "mh_tune_jscale.target" => "mh_tune_jscale", "mh_tune_jscale.guess" => "mh_tune_guess",
    "use_penalized_objective_for_hessian" => "hessian.use_penalized_objective")
const _EST_DEFAULTS = Dict{String,Any}("analytic_derivation" => false, "analytic_Hessian" => "", "datafile" => nothing, "first_obs" => 1, "nobs" => nothing, "loglinear" => false,
    "logdata" => false, "prefilter" => 0, "presample" => 0, "lik_init" => 1, "diffuse_filter" => false, "kalman_algo" => 0,
    "kalman_tol" => 1e-10, "diffuse_kalman_tol" => 1e-6, "riccati_tol" => 1e-6, "prior_trunc" => 0.0, "mode_compute" => 5,
    "mh_replic" => 20000, "mh_nblck" => 2, "mh_jscale" => nothing, "mh_drop" => 0.5, "mh_init_scale_factor" => 2.0, "order" => 1,
    "use_univariate_filters_if_singularity_is_detected" => true, "rescale_prediction_error_covariance" => false,
    "cova_compute" => 1, "mh_conf_sig" => 0.9, "optim_opt" => "", "gstep" => (1e-2, 1.0), "Harvey_scale_factor" => 10.0,
    "lyapunov_complex_threshold" => 1e-15, "qz_criterium" => nothing, "heteroskedastic_filter" => false,
    "lyapunov_db" => false, "lyapunov_srs" => false, "lyapunov_doubling_tol" => 1e-16, "lyapunov_fp" => false, "lyapunov_fixed_point_tol" => 1e-10,
    "estimate_initial_states_endogenous_prior" => false)

_est_flag(v) = !(v === false || v === 0 || v === 0.0 || v === nothing || v == "")

"The sampler named in a raw option dictionary."
function _raw_sampling_method(raw::AbstractDict)
    v = get(raw, "posterior_sampling_method", get(raw, "posterior_sampler_options.posterior_sampling_method", ""))
    v isa AbstractString ? String(v) : ""
end

"Evaluations of the piecewise Kalman filter and those with a regime search that cycled. Atomic; the copies of an estimation that other threads use share it."
mutable struct _PeriodicCounts
    evaluated::Threads.Atomic{Int}
    cycled::Threads.Atomic{Int}
    busy::Bool                         # inside a mode search or chains: only the outermost reports
end
_PeriodicCounts() = _PeriodicCounts(Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), false)
Base.deepcopy_internal(c::_PeriodicCounts, ::IdDict) = c

mutable struct Estimation
    model::Model
    options::Dict{String,Any}
    varobs::Vector{String}
    obs_decl::Vector{Int}
    names::Vector{String}
    x0::Vector{Float64}
    lb::Vector{Float64}                # prior support intersected with the bounds of estimated_params
    ub::Vector{Float64}
    prior::Prior
    jscale_individual::Vector{Float64}
    n::Int
    groups::NamedTuple
    Sigma_e0::Matrix{Float64}
    corr0::Matrix{Float64}
    Skew_e0::Matrix{Float64}           # M_.Skew_e
    H0::Matrix{Float64}
    corrME0::Matrix{Float64}           # declared M_.Correlation_matrix_ME
    calibrated_cov_ME::Vector{Tuple{Int,Int}}   # calibrated off-diagonal entries of M_.H that are not estimated (i > j)
    Corr_decl::Matrix{Float64}         # M_.Correlation_matrix as the preprocessor leaves it (identity plus `corr` statements)
    calibrated_cov::Vector{Tuple{Int,Int}}      # estim_params_.calibrated_covariances: entries of Sigma_e kept at their value (i > j)
    Q_check::Vector{Int}
    H_check::Vector{Int}
    restrict::Vector{Int}              # declaration indices of the filter states
    mf::Vector{Int}                    # position of the observed variables in the filter state vector
    restrict_columns::Vector{Int}
    state_var::Vector{Int}
    loggable::BitVector
    trend_expr::Union{Nothing,Vector{Any}}
    rawdata::Matrix{Float64}
    data::Matrix{Float64}              # periods x observed variables
    nobs::Int
    data_index::Union{Nothing,Vector{Vector{Int}}}
    no_more_missing::Int
    unsupported::Vector{String}
    last_info::String
    last_filter::String
    last_info_code::Int
    solve_cache::Any                   # `steady_state_reuse`: the last (key, steady state and first-order solution), see `solve`
    # `<fname>_prior_restrictions.m` (dynare_estimation_init.m sets options_.prior_restrictions): a function (est, theta) -> the routine's
    # value, which dsge_likelihood.m (and dsge_conditional_likelihood_1.m, OccBin's) subtract from fval; `nothing` without the file
    prior_restrictions::Any
    # OccBin's piecewise Kalman filter after a regime search that cycles (src/occbin_estimation.jl): the counts of the evaluations; the last report
    # of a mode search or of chains, nothing or (what, evaluated, cycled, mode_periods); and the parameter vector whose evaluation is the result
    # (dynare() with mode_compute=0 and no chains)
    periodic_counts::_PeriodicCounts
    periodic_report::Any
    periodic_final::Union{Nothing,Vector{Float64}}
end

"The names `Estimation` takes: the options of the statement in Dynare's grammar, JDyn's names for them, and what it reads besides."
_estimation_names() = union(_HONOURED_EST, _COSMETIC_EST, keys(_EST_DEFAULTS), keys(_EST_ALIASES), GRAMMAR_OPTIONS["estimation"], _EST_LINE_OPTIONS, _PARTICLE_KW,
    ("mh_nblocks", "optim", "mh_tune_jscale.status", "particle_rng", "particle_seed", "pruning", "k_order_solver", "endo_vars_for_moment_computations_in_estimation",
     "data", "statement", "occbin", "allow_unsupported", "steady_state_reuse", "partial_information"))

"""
    Estimation(m::Model; data=nothing, allow_unsupported=false, options...)

Estimation problem for the first-order approximation of `m`, which needs a `varobs` statement and an
`estimated_params` block. For a model with `occbin_constraints` the likelihood is OccBin's (piecewise Kalman filter, or the
inversion filter; `occbin=Dict(...)` overrides the options of `occbin_setup`, see src/occbin_estimation.jl). Options are those of the `estimation` statement of the .mod file (the last one), overridden
by keyword arguments with Dynare's names (`first_obs`, `nobs`, `loglinear`, `logdata`, `prefilter`, `presample`,
`lik_init`, `diffuse_filter`, `kalman_algo`, `kalman_tol`, `riccati_tol`, `prior_trunc`, `mode_compute`, `mh_replic`,
`mh_nblck`, `mh_jscale`, `mh_drop`, ...). `data` is a Dict, a matrix (columns in `varobs` order) or a file name,
default the `datafile` option. Options the code does not act on raise an `EstimationError` (listing them) unless
`allow_unsupported=true`, which turns the error into one warning.
"""
Estimation(m::Model; options...) = _make_estimation(m, _kwdict(values(options)))
# one compiled body for every set of options: every estimation command has its own, and compiling this for one takes 5 seconds or more
function _make_estimation(m::Model, options::Dict{String,Any})
    data, statement, occbin = pop!(options, "data", nothing), pop!(options, "statement", nothing), pop!(options, "occbin", nothing)
    allow_unsupported::Bool = pop!(options, "allow_unsupported", false)
    mom = pop!(options, "mom", nothing)                             # method_of_moments: the MomProblem whose objective replaces the likelihood (src/mom.jl)
    obc_method, obc_horizon, obc_selection = pop!(options, "obc_method", nothing), pop!(options, "obc_horizon", nothing), pop!(options, "obc_selection", nothing)
    obc_milp_time_limit, obc_horizon_max = pop!(options, "obc_milp_time_limit", nothing), pop!(options, "obc_horizon_max", nothing)
    obc_formulation = pop!(options, "obc_formulation", nothing)
    raw = Dict{String,Any}()
    ests = [st for st in executed(m) if get(st, "statementName", "") == "estimation"]
    if statement != 0 && _api_route(m)
        ord = max(_est_order(Dict{String,Any}(options)), isempty(ests) ? 1 : _est_order(get_or(ests[statement === nothing ? end : statement], "options", Dict{String,Any}())))
        allowed = union(_HONOURED_EST, _COSMETIC_EST, _EST_LINE_OPTIONS)
        ord in (2, 3) && union!(allowed, ("pruning", "k_order_solver"), _PARTICLE_LINE_OPTIONS)
        merge!(raw, _line_estimation_options(m, allowed))
    end
    if statement === nothing
        length(ests) > 1 && throw(EstimationError("the .mod file has $(length(ests)) estimation statements; pass statement=k to choose one"))
    end
    if !isempty(ests) && statement != 0          # statement=0: the options come from the keywords alone (dynare()'s options_)
        st = ests[statement === nothing ? end : statement]
        merge!(raw, get_or(st, "options", Dict{String,Any}()))
    end
    if mom === nothing
        given = [k for k in keys(options) if !haskey(raw, k) && !startswith(k, r"obc_|particle\.|enkf_|posterior_sampler_options\.|skewed_kalman\.|irf_opt\.")]
        check_names(given, _estimation_names(), "Estimation"; error=EstimationError)
    end
    simkw = Dict{String,Any}()                       # obc_filter, obc_order, obc_enkf_*, obc_pf_* (src/obc_sim_estimation.jl)
    for (ks, v) in options
        if ks == "obc_filter" || ks == "obc_order" || startswith(ks, "obc_enkf_") || startswith(ks, "obc_pf_")
            v === nothing || (simkw[ks] = v)
            continue
        end
        foreach(p -> p[2] == ks && delete!(raw, p[1]), _EST_ALIASES)          # the statement's option of the same meaning under Dynare's name
        raw[ks == "mh_nblocks" ? "mh_nblck" : ks] = v
    end
    opts = copy(_EST_DEFAULTS)
    tune_status = false
    unsupported = String[]
    nlraw = _est_order(raw) in (2, 3) ? _pop_particle_options!(raw) : nothing      # order 2: the nonlinear filters (src/nonlinear_estimation.jl)
    # the online sampler reads options_.particle at order 1 too
    onraw = nlraw === nothing && _raw_sampling_method(raw) == ONLINE ? _pop_particle_options!(raw) : nothing
    for (k, v) in raw
        k == "mh_nblocks" && (k = "mh_nblck")
        k == "optim" && (k = "optim_opt")
        k = get(_EST_ALIASES, k, k)
        k == "mh_tune_jscale.status" && (tune_status = _est_flag(v); continue)
        if v isa AbstractVector && length(v) == 1 && k != "gstep"
            v = v[1]
        end
        if (k == "nobs" || k == "first_obs") && v isa AbstractVector
            throw(EstimationError("recursive estimation ($k given as a vector) is not supported"))
        end
        if k == "endo_vars_for_moment_computations_in_estimation"       # what the preprocessor writes for consider_all_endogenous & co
            sel = Dict("all_endogenous_variables" => "consider_all_endogenous",
                       "all_endogenous_and_auxiliary_variables" => "consider_all_endogenous_and_auxiliary",
                       "only_observed_variables" => "consider_only_observed")
            haskey(sel, string(v)) || throw(EstimationError("Unknown option: endo_vars_for_moment_computations_in_estimation = $(repr(v))"))
            opts[sel[string(v)]] = true                  # written only when one of the consider_* options is given
            continue
        end
        if k == "k_order_solver"
            # options_.k_order_solver (the global flag the preprocessor leaves set after a stoch_simul of order >= 3, or the option itself): the
            # order-2 reduced form of a nonlinear filter then comes from the k-order library (nonlinear_estimation.jl, _nl_reduced_form)
            opts[k] = _est_flag(v)
            continue
        end
        if k == "analytic_derivation"
            # src/analytic_derivation.jl: the analytic score for the optimisers that use a gradient (mode_compute 3, 4, 5, 101) and the
            # analytic Hessian at the mode (analytic_Hessian = 'full', dynare_estimation_1.m)
            opts[k] = _est_flag(v)
            continue
        elseif k == "analytic_Hessian"
            opts[k] = v isa AbstractArray && isempty(v) ? "" : string(v)
            continue
        end
        if k in _HONOURED_EST
            opts[k] = v
        elseif k in _COSMETIC_EST || classify_option("estimation", k) === :harmless
        elseif !_est_flag(v)
        else
            push!(unsupported, k)
        end
    end
    mom === nothing || (opts["mom"] = mom)
    sort!(unsupported)
    if !isempty(unsupported)
        msg = "Estimation does not act on these estimation options: " * join(unsupported, ", ") *
              " (forecasts, posterior IRFs and moments, higher orders, other samplers and optimisers are not implemented)"
        allow_unsupported ? warn_once(m, msg) : throw(EstimationError(msg))
    end
    mom === nothing && haskey(raw, "mode_check.status") && _est_flag(raw["mode_check.status"]) && warn_once(m, "estimation: mode_check only draws figures; dynare() makes them, Estimation and estimate do not")
    Int(opts["order"]) in (1, 2, 3) || throw(EstimationError("estimation is implemented for order=1 (Kalman filter) and order=2 or 3 (nonlinear filters) only"))
    opts["loglinear"] = _est_flag(opts["loglinear"])
    opts["logdata"] = _est_flag(opts["logdata"])
    opts["rescale_prediction_error_covariance"] = _est_flag(opts["rescale_prediction_error_covariance"])
    opts["use_univariate_filters_if_singularity_is_detected"] = _est_flag(opts["use_univariate_filters_if_singularity_is_detected"])
    opts["lik_init"] = Int(opts["lik_init"])
    opts["kalman_algo"] = Int(opts["kalman_algo"])
    if opts["mode_compute"] isa AbstractString
        # a user-defined optimiser (dynare_minimize_objective.m's `otherwise` branch): the .m file next to the .mod file; -1 stands for it
        isfile(joinpath(m.mod_dir, opts["mode_compute"] * ".m")) || throw(EstimationError("mode_compute=$(opts["mode_compute"]): $(opts["mode_compute"]).m was not found next to the .mod file (Dynare: 'Optimization algorithm ... is unknown!')"))
        opts["mode_compute_fun"] = String(opts["mode_compute"])
        opts["mode_compute"] = -1
    else
        opts["mode_compute"] = Int(opts["mode_compute"])
    end
    opts["presample"] = Int(opts["presample"])
    opts["mh_replic"] = Int(opts["mh_replic"])
    opts["mh_nblck"] = Int(opts["mh_nblck"])
    opts["prefilter"] = Int(opts["prefilter"])
    for k in ("mh_drop", "mh_conf_sig", "prior_trunc", "mh_init_scale_factor", "kalman_tol", "diffuse_kalman_tol", "riccati_tol", "Harvey_scale_factor")
        opts[k] = Float64(opts[k])
    end
    opts["dsge_varlag"] = Int(get(opts, "dsge_varlag", 4))          # DSGE-VAR (src/dsge_var.jl): the model is a DSGE-VAR when it has dsge_prior_weight
    opts["endogenous_prior"] = _est_flag(get(opts, "endogenous_prior", false))
    _read_endogenous_prior!(opts, m, k -> statement != 0 && get(options, k, nothing) !== nothing)      # (dynare() hands the lines over as keywords)
    # posterior samplers (src/samplers.jl): mh_tune_jscale defaults to the target .33; slice needs bounded support
    (tune_status && get(opts, "mh_tune_jscale", nothing) === nothing) && (opts["mh_tune_jscale"] = 0.33)
    if _est_flag(get(opts, "mh_tune_jscale", nothing)) && opts["mh_jscale"] !== nothing
        throw(EstimationError("the mh_tune_jscale and mh_jscale options are incompatible"))
    end
    get(opts, "posterior_sampling_method", "random_walk_metropolis_hastings") == "slice" && opts["prior_trunc"] == 0 && (println(_SLICE_TRUNC); opts["prior_trunc"] = 1e-10)
    if get(opts, "posterior_sampling_method", RWMH) in SMC_METHODS
        # dynare_estimation_1.m (issmc) and check_posterior_sampler_options.m: no mode search, no Metropolis-Hastings files
        opts["mode_compute"] = 0; opts["cova_compute"] = 0; opts["mh_replic"] = 0
        for k in ("load_mh_file", "mh_recover", "load_results_after_load_mh", "mh_posterior_mode_estimation")
            haskey(opts, k) && (opts[k] = false)
        end
        if opts["posterior_sampling_method"] == DIME && opts["prior_trunc"] != 0
            println("Estimation::mcmc: DIME requires no prior truncation. Resetting options_.prior_trunc=0.")
            opts["prior_trunc"] = 0.0
        end
    end
    # MATLAB lines: options_.posterior_sampler_options.<sampler>.<field> (src/samplers.jl)
    let psm = get(opts, "posterior_sampling_method", RWMH), mo = m.matlab_options
        use_mh = _est_flag(_jval(get(mo, "use_mh_covariance_matrix", false)))
        fields, notes = sampler_matlab_fields(mom === nothing ? get(mo, "posterior_sampler_options", nothing) : nothing, psm isa AbstractString ? psm : RWMH, use_mh)
        foreach(t -> warn_once(m, t), notes)
        opts["posterior_sampler_fields"] = fields
        opts["use_mh_covariance_matrix_line"] = use_mh
    end
    opts["estimate_initial_states_endogenous_prior"] = _est_flag(opts["estimate_initial_states_endogenous_prior"])
    if opts["estimate_initial_states_endogenous_prior"]
        # dynare_estimation_init.m lines 95-107
        opts["analytic_derivation"] && throw(EstimationError("estimation option conflict: estimate_initial_states_endogenous_prior isn't available for analytic_derivation"))
        get(opts, "posterior_sampling_method", "random_walk_metropolis_hastings") == "slice" ||
            throw(EstimationError("Init state estimation with endogenous prior is only compatible with slice sampler"))
        # combinations Dynare 7.2 stops on (docs/EIS_PROGRESS.md, Octave probes of 16 Dec): its message. The diffuse filter (diffuse_filter, kalman_algo
        # 3, 4) reaches the "contradictory settings" check below once lik_init is 2. The objective functions other than dsge_likelihood
        # (conditional_likelihood, the inversion filter, ...) stop at the first slice iteration (src/mcmc_driver.jl).
        if opts["estimate_initial_states_endogenous_prior"]
            opts["Harvey_scale_factor"] = 0.0
            opts["lik_init"] = 2
        end
    end
    if _est_flag(opts["diffuse_filter"]) || opts["kalman_algo"] in (3, 4)
        opts["lik_init"] == 2 && throw(EstimationError("options diffuse_filter, lik_init and/or kalman_algo have contradictory settings"))
        opts["lik_init"] = 3
    end
    if opts["estimate_initial_states_endogenous_prior"]
        # (after dynare_estimation_init.m's checks, at initial_estimation_checks.m's evaluation of the likelihood)
        # dsge_likelihood.m checks endogenous_prior before the initial states, with lik_init = 2 (initial_estimation_checks.m's evaluation)
        opts["endogenous_prior"] && throw(EstimationError("Endogenous prior not supported with non-stationary models"))
        # dsge_likelihood.m (line 845) passes the heteroskedastic Qvec (n_exo x n_exo x nobs+1) to init_state_endogenous_prior.m, whose lyapunov_solver
        # stops on R*Q*R' (initial_estimation_checks.m's evaluation)
        _est_flag(opts["heteroskedastic_filter"]) &&
            throw(EstimationError("operator *: nonconformant arguments (lyapunov_solver.m: Dynare 7.2's init_state_endogenous_prior.m receives the 3-D Qvec of the heteroskedastic_filter)"))
    end
    opts["fast_kalman_filter"] = _est_flag(get(opts, "fast_kalman_filter", false))
    opts["conditional_likelihood"] = _est_flag(get(opts, "conditional_likelihood", false))
    if opts["conditional_likelihood"] && _unwrap1(get(opts, "conditional_likelihood.order", 1)) != 1
        # dynare_estimation_1.m takes dsge_conditional_likelihood_1 for order 1 only; any other value leaves dsge_likelihood
        warn_once(m, "options_.conditional_likelihood.order is not 1: as in Dynare 7.2, the estimation uses the ordinary (unconditional) likelihood")
        opts["conditional_likelihood"] = false
    end
    if !(opts["analytic_Hessian"] in ("", "full", "opg", "asymptotic"))
        # dynare_estimation_init.m checks the value when analytic_derivation is on; the four values give the same estimates
        opts["analytic_derivation"] && throw(EstimationError("options_.analytic_Hessian must be one of: '', 'full', 'opg', 'asymptotic'"))
        warn_once(m, "options_.analytic_Hessian = '$(opts["analytic_Hessian"])' is none of '', 'full', 'opg', 'asymptotic'; without analytic_derivation nothing reads it")
    end
    # dynare_estimation_init.m
    opts["fast_kalman_filter"] && !(opts["kalman_algo"] in (0, 1, 3)) &&
        throw(EstimationError("estimation option conflict: fast_kalman_filter is only available with kalman_algo = 0, 1 or 3"))
    opts["fast_kalman_filter"] && _est_flag(get(opts, "heteroskedastic_filter", false)) &&
        throw(EstimationError("estimation option conflict: \"heteroskedastic_filter\" incompatible with \"fast_kalman_filter\""))
    opts["kalman_algo"] in (0, 1, 2, 3, 4, 5) || throw(EstimationError("kalman_algo=$(opts["kalman_algo"]) is not implemented"))
    mom === nothing && _skewed_estimation_options!(m, opts, raw)              # src/skewed_kalman.jl (mom/run.m does not call dynare_estimation_init.m)
    (opts["kalman_algo"] in (1, 2) && opts["lik_init"] == 3) && throw(EstimationError("the diffuse filter needs kalman_algo 0, 3 or 4"))
    opts["lik_init"] in (1, 2, 3, 4, 5) || throw(EstimationError("dsge_likelihood:: Unknown initialization approach for the Kalman filter! (lik_init=$(opts["lik_init"]))"))
    # select_qz_criterium_value.m (qz_criterium is a global option, not an estimation option)
    qz = solver_option(m, "qz_criterium", nothing)
    qz = qz === nothing ? nothing : Float64(qz)
    if qz === nothing
        qz = opts["lik_init"] == 1 ? 1 - 1e-6 : 1 + 1e-6
    elseif opts["lik_init"] == 1
        mom === nothing && qz > 1 - eps() && throw(EstimationError("option qz_criterium is too large for estimating a stationary model. If your model contains unit roots, use option diffuse_filter"))
    elseif qz <= 1
        qz = 1 + 1e-6
    end
    opts["qz_criterium"] = mom === nothing ? qz : Float64(solver_option(m, "qz_criterium", 1 - 1e-6))
    opts["Harvey_scale_factor"] = Float64(solver_option(m, "Harvey_scale_factor", opts["Harvey_scale_factor"]))
    opts["estimate_initial_states_endogenous_prior"] && (opts["Harvey_scale_factor"] = 0.0)
    opts["lyapunov_complex_threshold"] = Float64(solver_option(m, "lyapunov_complex_threshold", opts["lyapunov_complex_threshold"]))
    opts["lyapunov_db"] = _est_flag(opts["lyapunov_db"]); opts["lyapunov_srs"] = _est_flag(opts["lyapunov_srs"])
    opts["lyapunov_fp"] = _est_flag(opts["lyapunov_fp"])
    opts["lyapunov_fixed_point_tol"] = Float64(opts["lyapunov_fixed_point_tol"] isa AbstractString ? parse(Float64, opts["lyapunov_fixed_point_tol"]) : _unwrap1(opts["lyapunov_fixed_point_tol"]))
    opts["lyapunov_doubling_tol"] = Float64(opts["lyapunov_doubling_tol"] isa AbstractString ? parse(Float64, opts["lyapunov_doubling_tol"]) : opts["lyapunov_doubling_tol"])
    if opts["gstep"] isa AbstractVector
        opts["gstep"] = Tuple(Float64.(opts["gstep"]))
    end
    varobs = copy(m.varobs)
    isempty(varobs) && throw(EstimationError("the model has no varobs statement"))
    length(unique(varobs)) == length(varobs) || throw(EstimationError("a variable is declared twice in varobs"))
    for v in varobs
        haskey(m.ie, v) || throw(EstimationError("observed variable $v is not an endogenous variable"))
    end
    obs_decl = Int[m.ie[v] for v in varobs]
    est = Estimation(m, opts, varobs, obs_decl, String[], Float64[], Float64[], Float64[], Prior(Int[], Float64[], Float64[]),
                     Float64[], 0, (vx=Any[], vn=Any[], cx=Any[], cn=Any[], sx=Any[], i=Any[], p=Any[]), zeros(0, 0), zeros(0, 0), zeros(0, 4), zeros(0, 0), zeros(0, 0), Tuple{Int,Int}[], zeros(0, 0), Tuple{Int,Int}[],
                     Int[], Int[], Int[], Int[], Int[], Int[], trues(0), nothing, zeros(0, 0), zeros(0, 0), 0, nothing, 1,
                     unsupported, "", "", 0, nothing, nothing, _PeriodicCounts(), nothing, nothing)
    _setup_parameters!(est)
    _setup_state_space!(est)
    if mom !== nothing                                              # mom.run: no trends, no data for IRF matching, none of the filters
        _mom_model!(mom, m, est.obs_decl)
        mom.method == :IRF_MATCHING ? (est.data = est.rawdata = zeros(0, length(varobs))) : _setup_data!(est, data)
        return est
    end
    _setup_trends!(est)
    _setup_data!(est, data)
    if sampling_method(est) in SMC_METHODS && !isempty(String(something(get(opts, "mode_file", nothing), "")))
        est.x0 = match_mode_file(est, read_mode_file(m, String(opts["mode_file"])); mode_compute=0)[1]        # xparam1 (check_mode_file.m); no mode is computed
    end
    if onraw !== nothing
        settings = _pop_nl_settings!(onraw)
        delete!(onraw, "pruning"); delete!(onraw, "k_order_solver")
        opts["online_particle"] = particle_options(onraw; replicate=_model_replicate_bugs(m))
        opts["nl_extensions"] = nl_extensions(est, 1; chosen=settings, online=true)
    end
    if nlraw !== nothing
        isempty(simkw) || throw(EstimationError("$(join(sort(collect(keys(simkw))), ", ")): options of the OccBin estimation filters; a second-order " *
                                                "estimation of a model without constraints takes filter_algorithm='enkf' and enkf_* options"))
        return _setup_nonlinear!(est, nlraw)
    end
    _setup_occbin!(est, occbin; obc=(method=obc_method, horizon=obc_horizon, selection=obc_selection, milp_time_limit=obc_milp_time_limit, horizon_max=obc_horizon_max, formulation=obc_formulation), sim=simkw)      # OccBin models: piecewise Kalman or inversion filter (src/occbin_estimation.jl)
    if _endo_prior(est) !== nothing
        oc = occbin_options(est)
        oc !== nothing && Bool(oc["likelihood.inversion_filter"]) && _dynare_ignores_endogenous_prior(est, "IVF_posterior.m") && (opts["endogenous_prior_data"] = nothing)
    end
    if opts["prefilter"] != 0
        centred = try
            check_prefilter(est)
        catch e
            (e isa SteadyStateError || e isa BlanchardKahnError || e isa LoglinearError) || rethrow()
            true
        end
        centred || throw(EstimationError("the option \"prefilter\" is inconsistent with the non-zero mean measurement equations in the model"))
    end
    est
end

_num(est::Estimation, s) = s isa Real ? Float64(s) : Float64(_value(est.model, s))

# ------------------------------------------------------------------ parameters and priors
"""
Whether an entry of an estimated_params, _init, _bounds or _remove block is a `skew <shock>` line (estim_params_.skew_exo): the preprocessor's JSON gives
those a `"type": "skewness"`, and `stderr` lines none.
"""
_is_skew(e) = (ty = get(e, "type", nothing); ty isa AbstractString && ty == "skewness")

"""
For each `estimated_params` block of the file, in order: does it have the `overwrite` option? Read from the text of the .mod
file (comments removed; after macro processing when it has macro directives, which can include, hide or repeat blocks); `nothing` when the
number of keywords found is not `nblocks`.
"""
function _estimated_params_overwrite_flags(m::Model, nblocks::Int)
    f = joinpath(m.mod_dir, m.name * ".mod")
    isfile(f) || return nothing
    txt = read(f, String)
    if nblocks > 1 && occursin("@#", txt)
        txt = get!(m.cache, :macro_expanded) do
            try macro_expanded_text(f) catch e; e isa InterruptException ? rethrow() : txt end
        end
    end
    txt = replace(txt, r"/\*.*?\*/"s => " ")
    txt = replace(txt, r"(//|%)[^\n]*" => "")
    hits = [occursin(r"overwrite", something(mt.captures[1], "")) for mt in eachmatch(r"(?<![\w.])estimated_params\s*(\([^)]*\))?\s*;", txt)]
    length(hits) == nblocks ? hits : nothing
end

"What an entry of an estimated_params, _init, _bounds or _remove block is about: a parameter, a standard deviation or a (symmetric) correlation."
_entry_key(e) = haskey(e, "param") ? ("param", e["param"]) : _is_skew(e) ? ("skew", e["var"]) :
                 haskey(e, "var1") ? ("corr", minmax(String(e["var1"]), String(e["var2"]))) : ("var", e["var"])
function _entry_text(m::Model, e)
    k = _entry_key(e)
    k[1] == "param" && return "Parameter $(k[2])"
    k[1] == "skew" && return "The skewness of $(k[2])"
    k[1] == "var" && return haskey(m.ix, k[2]) ? "The standard deviation of $(k[2])" : "The standard deviation of the measurement error on $(k[2])"
    haskey(m.ix, e["var1"]) ? "The correlation between $(e["var1"]) and $(e["var2"])" : "The correlation between measurement errors on $(e["var1"]) and $(e["var2"])"
end

"""
    _estimated_entries(m) -> (entries, use_calibration)

`estim_params_` after the blocks run so far, each applied where it stands, as Dynare's driver does: `estimated_params` appends (with `overwrite`
it starts again, so an earlier `estimated_params_init` or `_bounds` is lost), `estimated_params_init` and `estimated_params_bounds` change the
entries that exist at that point (others are left out, with Dynare's message for an initial value), `estimated_params_remove` deletes entries.
"""
function _estimated_entries(m::Model)
    run = executed(m)
    nblocks = count(st -> get(st, "statementName", "") == "estimated_params", run)
    nfile = count(st -> get(st, "statementName", "") == "estimated_params", m.statements)
    flags = _estimated_params_overwrite_flags(m, nfile)                  # the JSON does not have the option: read from the text of the file
    if flags === nothing
        nblocks > 1 && throw(EstimationError("several estimated_params blocks are not supported (the .mod file's `estimated_params(overwrite)` options could not be matched to the blocks)"))
        flags = fill(false, nfile)
    end
    entries = Any[]
    find(e) = (k = _entry_key(e); findfirst(x -> _entry_key(x) == k, entries))
    nb, use_calibration = 0, false
    for st in run
        k = get(st, "statementName", "")
        ps = get_or(st, "params", [])
        if k == "estimated_params"
            nb += 1
            flags[nb] && empty!(entries)
            for e in ps
                find(e) === nothing || throw(EstimationError("$(_entry_text(m, e)) has been specified twice in two concatenated 'estimated_params' blocks. " *
                    "Depending on your intention, you may want to use the 'overwrite' option or an 'estimated_params_remove' block."))
                push!(entries, Dict{String,Any}(e))
            end
        elseif k == "estimated_params_init"
            (get(st, "use_calibration_initialization", 0) in (1, true) || get(st, "use_calibration", 0) in (1, true)) && (use_calibration = true)
            for e in ps
                i = find(e)
                i === nothing ? println(_entry_text(m, e), " is not estimated (the value provided in estimated_params_init is not used).") :
                                (entries[i]["init_val"] = e["init_val"])
            end
        elseif k == "estimated_params_bounds"
            for e in ps
                i = find(e)
                i === nothing && continue
                entries[i]["lower_bound"], entries[i]["upper_bound"] = e["lower_bound"], e["upper_bound"]
            end
        elseif k == "estimated_params_remove"
            for e in ps
                i = find(e)
                i === nothing && throw(EstimationError("estimated_params_remove: $(lowercasefirst(_entry_text(m, e))) is not estimated."))
                deleteat!(entries, i)
            end
        elseif k == "estim_params_ cleared"                # estim_params_ = [] in a MATLAB line
            empty!(entries)
        elseif k == "estim_params_ edit"                   # estim_params_.<table>(...) = ... in a MATLAB line (src/posterior_draws.jl)
            filter!(e -> _estim_params_table(m, e) != st["field"], entries)
            append!(entries, [copy(e) for e in ps])
        end
    end
    entries, use_calibration
end

"Whether an estimated_params block ran (and no `estim_params_ = [];` after it)."
function has_estimated_params(m::Model)
    k = findlast(st -> get(st, "statementName", "") in ("estimated_params", "estim_params_ cleared"), executed(m))
    k !== nothing && executed(m)[k]["statementName"] == "estimated_params"
end

function _setup_parameters!(est::Estimation)
    m = est.model
    has_params = has_estimated_params(m)
    for st in executed(m)
        k = get(st, "statementName", "")
        k in ("prior", "std_prior", "corr_prior") && throw(EstimationError("$k blocks are not supported"))
    end
    has_params || throw(EstimationError("the model has no estimated_params block"))
    entries, use_calibration = _estimated_entries(m)
    use_calibration = line_flag(m, "use_calibration_initialization", use_calibration)      # options_.use_calibration_initialization = 1; in the file
    use_calibration |= _est_flag(_unwrap1(get(est.options, "use_calibration_initialization", false)))       # the block option or the options_ line
    isempty(entries) && throw(EstimationError("the estimated_params block is empty"))
    vx, vn, cx, cn, sx, p = Any[], Any[], Any[], Any[], Any[], Any[]
    for e in entries
        if haskey(e, "param")
            haskey(m.ip, e["param"]) || throw(EstimationError("estimated_params: unknown parameter $(e["param"])"))
            push!(p, (e, m.ip[e["param"]], e["param"]))
        elseif _is_skew(e)
            haskey(m.ix, e["var"]) || throw(EstimationError("skew $(e["var"]): $(e["var"]) is not an exogenous variable"))
            push!(sx, (e, m.ix[e["var"]], "skew $(e["var"])"))
        elseif haskey(e, "var")
            v = e["var"]
            if haskey(m.ix, v)
                push!(vx, (e, m.ix[v], "stderr $v"))
            elseif v in est.varobs
                push!(vn, (e, findfirst(==(v), est.varobs), "stderr $v"))
            else
                throw(EstimationError("the variable $v has to be declared as observable since you assume a measurement error on it"))
            end
        elseif haskey(e, "var1")
            a, b = e["var1"], e["var2"]
            if haskey(m.ix, a) && haskey(m.ix, b)
                push!(cx, (e, (m.ix[a], m.ix[b]), "corr $a, $b"))
            elseif a in est.varobs && b in est.varobs
                push!(cn, (e, (findfirst(==(a), est.varobs), findfirst(==(b), est.varobs)), "corr $a, $b"))
            else
                throw(EstimationError("corr $a, $b: both must be shocks or both observed variables"))
            end
        else
            throw(EstimationError("estimated_params entry not supported: $e"))
        end
    end
    # dynare_estimation_init.m lines 107-122 (estimate_initial_states_endogenous_prior): one 'init <state>' parameter per state variable, in the
    # decision rule's order (oo_.dr.state_var), initialised at the steady state, flat (uniform) prior on [-1e8, 1e8]
    ini = Any[]
    if est.options["estimate_initial_states_endogenous_prior"]
        ys0, _ = steady_state(m)
        for k in dr_ordering(m.lead_lag_incidence)[2]
            push!(ini, (Dict{String,Any}("init_val" => Float64(ys0[k]), "lower_bound" => -Inf, "upper_bound" => Inf, "prior_distribution" => 5,
                                         "mean" => NaN, "std" => NaN, "p3" => -1e8, "p4" => 1e8, "jscale" => NaN), k, "init $(m.endo_names[k])"))
        end
    end
    est.groups = (vx=vx, vn=vn, cx=cx, cn=cn, sx=sx, i=ini, p=p)
    ordered = vcat(vx, vn, cx, cn, sx, ini, p)
    est.names = String[o[3] for o in ordered]
    get_(key) = Float64[_num(est, o[1][key]) for o in ordered]
    init, lb, ub = get_("init_val"), get_("lower_bound"), get_("upper_bound")
    n = length(ordered)
    ncorr0 = length(vx) + length(vn)
    ncorr1 = ncorr0 + length(cx) + length(cn)
    ub[ncorr0+1:ncorr1] = clamp.(ub[ncorr0+1:ncorr1], -1, 1)
    lb[ncorr0+1:ncorr1] = clamp.(lb[ncorr0+1:ncorr1], -1, 1)
    for k in ncorr1+1:ncorr1+length(sx)                                    # set_prior.m: the bound of a skew normal variable (min and max drop a NaN)
        ub[k] = _matlab_max(_matlab_min(ub[k], SKEW_BOUND), -SKEW_BOUND)
        lb[k] = _matlab_min(_matlab_max(lb[k], -SKEW_BOUND), SKEW_BOUND)
    end
    shape = Int[Int(o[1]["prior_distribution"]) for o in ordered]
    (any(==(0), shape) && any(!=(0), shape)) && throw(EstimationError("estimation must be either fully ML or fully Bayesian"))
    est.prior = try
        Prior(shape, get_("mean"), get_("std"), get_("p3"), get_("p4"); names=est.names, replicate_dynare_bugs=_model_replicate_bugs(m))
    catch e
        e isa PriorError && throw(EstimationError(e.msg))
        rethrow()
    end
    est.jscale_individual = get_("jscale")
    est.n = n
    # calibrated covariance structure
    S = Matrix{Float64}(m.Sigma_e)
    sd = sqrt.(diag(S))
    C = S ./ (sd * sd')
    C[.!isfinite.(C)] .= 0.0
    for i in axes(C, 1)
        C[i, i] = 1.0
    end
    est.Sigma_e0, est.corr0 = S, C
    est.Skew_e0 = copy(skew_table(m))
    # check_for_calibrated_covariances.m (called with ncx > 0 only): the calibrated off-diagonal entries of Sigma_e that are not estimated
    # keep their value; set_all_parameters.m rebuilds Sigma_e from the standard deviations and M_.Correlation_matrix (identity plus `corr`
    # statements), so with only standard deviations estimated Dynare drops the covariances a `corr` statement did not set
    # (`check-calibrated-covariances-no-correlation`): corrected by default, they keep their value
    est.Corr_decl = copy(declared_correlation_matrix(m))
    est.calibrated_cov = let est_cx = Set(Set(k) for (_, k, _) in cx),
        calibrated = Tuple{Int,Int}[(i, j) for i in axes(S, 1) for j in 1:i-1 if S[i, j] != 0 && !(Set((i, j)) in est_cx)]
        if !isempty(cx)
            calibrated
        elseif !isempty(vx)
            sd0 = sqrt.(diag(S))
            lost = Tuple{Int,Int}[(i, j) for (i, j) in calibrated if !isapprox(S[i, j], est.Corr_decl[i, j] * sd0[i] * sd0[j]; rtol=1e-12, atol=0)]
            !isempty(lost) && !dynare_bug("check-calibrated-covariances-no-correlation", _model_replicate_bugs(m)) ? lost : Tuple{Int,Int}[]
        else
            Tuple{Int,Int}[]
        end
    end
    pp = length(est.varobs)
    for (name, _) in m.measurement_errors
        name in est.varobs || throw(EstimationError("measurement error on $name, which is not an observed variable"))
    end
    H = try
        me_H(m, est.varobs)
    catch e
        e isa ModelError ? throw(EstimationError(e.msg)) : rethrow()
    end
    est.H0 = H
    est.corrME0 = me_corr_matrix(m, est.varobs)
    # check_for_calibrated_covariances.m: the calibrated off-diagonal entries of M_.H that are not estimated keep their value
    estimated_corrn = Set(Set(k) for (_, k, _) in est.groups.cn)
    est.calibrated_cov_ME = Tuple{Int,Int}[(i, j) for i in 1:pp for j in 1:i-1 if H[i, j] != 0 && !(Set((i, j)) in estimated_corrn)]
    any(s -> occursin("structural shock and a measurement error", s), m.unhandled_statements) &&
        warn_once(m, "calibrated covariances between structural shocks and measurement errors are ignored by estimation")
    nz = .!vec(all(S .== 0; dims=1))
    for (_, k, _) in vx
        nz[k] = true
    end
    est.Q_check = findall(nz)
    nz = .!vec(all(H .== 0; dims=1))
    for (_, k, _) in vn
        nz[k] = true
    end
    est.H_check = findall(nz)
    if use_calibration
        calib = _calibrated_values(est)
        all(==(0), shape) && any(i -> isnan(init[i]) && isnan(calib[i]), 1:n) &&
            throw(EstimationError("When using the use_calibration option with ML, the parameters must be properly initialized."))
        for i in 1:n
            if isnan(init[i]) && !isnan(calib[i])
                (calib[i] == 0 && shape[i] == 4) || (init[i] = calib[i]; ordered[i][1]["init_val"] = calib[i])     # also in estim_params_
            end
        end
    end
    k = isnan.(init)
    any(k) && all(==(0), shape) && throw(EstimationError("ML estimation requires all estimated parameters to be initialized, either in an estimated_params or estimated_params_init-block"))
    init[k] = est.prior.p1[k]
    if _est_flag(_unwrap1(get(est.options, "initialize_estimated_parameters_with_the_prior_mode", false)))
        # set_prior.m: every starting value is replaced by the prior mode (bayestopt_.p5; the prior mean for a uniform, which has none)
        init = is_bayesian(est.prior) ? prior_mode(est.prior) : zeros(n)
        k = isnan.(init)
        init[k] = est.prior.p1[k]
    end
    est.x0 = init
    if is_bayesian(est.prior)
        plb, pub = prior_bounds(est.prior, est.options["prior_trunc"])
        # dynare_estimation_init.m: bounds.lb = max(bounds.lb, lb). MATLAB's max/min ignore NaN, so a bound left blank in
        # estimated_params (`p,,,,normal_pdf,...` gives NaN) falls back to the prior's; Julia's max/min would propagate it.
        est.lb, est.ub = _matlab_max.(plb, lb), _matlab_min.(pub, ub)
    else
        est.lb, est.ub = lb, ub
    end
    bad = findall((init .< est.lb) .| (init .> est.ub))
    # (mom.run sets the bounds of the penalised estimators itself and then checks)
    isempty(bad) || haskey(est.options, "mom") ||
        throw(EstimationError("initial value(s) of $(join(est.names[bad], ", ")) outside the parameter bounds [$(join(["$(est.lb[i]), $(est.ub[i])" for i in bad], "; "))]"))
    est
end

# MATLAB's max/min skip NaN (max(x, NaN) == x; NaN only when both are NaN).
_matlab_max(a, b) = isnan(a) ? b : isnan(b) ? a : max(a, b)
_matlab_min(a, b) = isnan(a) ? b : isnan(b) ? a : min(a, b)

"Position of an estimated parameter; a correlation is symmetric (`corr a, b` is `corr b, a`)."
function _find_estimated(est, nm::AbstractString)
    i = findfirst(==(nm), est.names)
    i === nothing || return i
    mt = match(r"^corr (.+), (.+)$", nm)
    mt === nothing ? nothing : findfirst(==("corr $(mt.captures[2]), $(mt.captures[1])"), est.names)
end

function _entry_name(e)
    haskey(e, "param") ? e["param"] : _is_skew(e) ? "skew $(e["var"])" : haskey(e, "var") ? "stderr $(e["var"])" : "corr $(e["var1"]), $(e["var2"])"
end

"Calibrated values of the estimated parameters (`get_all_parameters.m`)."
function _calibrated_values(est::Estimation)
    m = est.model
    out = fill(NaN, est.n)
    o = 0
    for (_, k, _) in est.groups.vx
        out[o+1] = sqrt(est.Sigma_e0[k, k]); o += 1
    end
    for (_, k, _) in est.groups.vn
        out[o+1] = sqrt(est.H0[k, k]); o += 1
    end
    for (_, (k1, k2), _) in est.groups.cx
        out[o+1] = est.Corr_decl[k1, k2]; o += 1         # M_.Correlation_matrix: `var a, b = value` does not enter it
    end
    for (_, (k1, k2), _) in est.groups.cn
        out[o+1] = est.corrME0[k1, k2]; o += 1
    end
    for (_, k, _) in est.groups.sx                  # get_all_parameters.m: NaN without a calibrated value
        r = findfirst(r -> est.Skew_e0[r, 1] == est.Skew_e0[r, 2] == est.Skew_e0[r, 3] == k, axes(est.Skew_e0, 1))
        r === nothing || (out[o+1] = est.Skew_e0[r, 4])
        o += 1
    end
    for _ in est.groups.i
        o += 1                                  # an 'init' parameter has no calibrated value (NaN)
    end
    for (_, k, _) in est.groups.p
        out[o+1] = m.params[k]; o += 1
    end
    out
end

"Structural-shock and measurement-error covariance matrices implied by `theta` (`set_all_parameters.m`)."
covariances(est::Estimation, theta::AbstractVector) = _covariances(est, theta)[1:2]

"""
The calibrated variances and covariances of the model as they are now (`set_shock_stderr!`, `m.Sigma_e`), when they have changed since `est` was made: a parameter set with
`set_param!` counts at the next evaluation, and so do they. Entries that belong to an estimated shock stay with the estimation.
"""
function _follow_sigma!(est::Estimation)
    m = est.model
    seen, S = get(est.options, "_sigma_seen", est.Sigma_e0)::Matrix{Float64}, m.Sigma_e
    S == seen && return est
    m.session !== nothing && m.session.host.options.results !== nothing && return est              # dynare(): every command makes its own
    own = Set(k for (_, k, _) in est.groups.vx)
    pairs_ = Set(minmax(k[1], k[2]) for (_, k, _) in est.groups.cx)
    new = copy(est.Sigma_e0)
    for i in axes(S, 1), j in axes(S, 2)
        i in own || j in own || minmax(i, j) in pairs_ || S[i, j] == seen[i, j] || (new[i, j] = S[i, j])
    end
    est.options["_sigma_seen"] = copy(S)
    new == est.Sigma_e0 && return est
    est.Sigma_e0 = new
    est.Q_check = findall(k -> k in own || any(!=(0), view(new, :, k)), axes(new, 1))
    est
end

"""
`covariances` as `set_parameters_locally.m` gives them (posterior and prior moments, posterior IRFs, `prior`): this function rebuilds Sigma_e from the
standard deviations and M_.Correlation_matrix also when neither is estimated, and so drops a calibrated covariance that the likelihood has
(`check-calibrated-covariances-no-correlation`).
"""
function local_covariances(est::Estimation, theta::AbstractVector)
    Q, H = covariances(est, theta)
    (isempty(est.groups.vx) && isempty(est.groups.cx) && !isdiag(Q)) || return Q, H
    sd = sqrt.(diag(Q))
    L = (sd .* est.Corr_decl) .* sd'
    isapprox(L, Q; rtol=1e-12) || !dynare_bug("check-calibrated-covariances-no-correlation", _model_replicate_bugs(est.model)) || (Q = L)
    Q, H
end

"`M_.Skew_e` implied by `theta` (`set_all_parameters.m`): the rows of the estimated coefficients go to the end."
function skewness_table(est::Estimation, theta::AbstractVector, A::Matrix{Float64}=est.Skew_e0)
    g = est.groups
    o = length(g.vx) + length(g.vn) + length(g.cx) + length(g.cn)
    for (i, (_, k, _)) in enumerate(g.sx)
        A = with_skewness(A, (k, k, k), theta[o+i])
    end
    A
end

"`(Sigma_e, H, Correlation_matrix_ME)` implied by `theta` (the last as `set_all_parameters.m` stores it)."
function _covariances(est::Estimation, theta::AbstractVector; Sigma_e=est.Sigma_e0, Corr=est.Corr_decl, H0=est.H0, CorrME=est.corrME0)
    g = est.groups
    Q, C = copy(Sigma_e), copy(Corr)
    H, CH = copy(H0), copy(CorrME)
    o = 0
    # set_all_parameters.m: Sigma_e(k,k) = xparam1(i)^2 (Octave's scalar ^ is pow), then diag(sqrt(diag(Sigma_e)))*C*diag(sqrt(...)),
    # i.e. (sd_i * C_ij) * sd_j, in this order
    for (i, (_, k, _)) in enumerate(g.vx)
        Q[k, k] = _opow2(theta[o+i])
    end
    o += length(g.vx)
    for (i, (_, k, _)) in enumerate(g.vn)
        H[k, k] = _opow2(theta[o+i])
    end
    o += length(g.vn)
    for (i, (_, (k1, k2), _)) in enumerate(g.cx)
        C[k1, k2] = C[k2, k1] = theta[o+i]
    end
    o += length(g.cx)
    for (i, (_, (k1, k2), _)) in enumerate(g.cn)
        CH[k1, k2] = CH[k2, k1] = theta[o+i]
    end
    if !isempty(g.vx) || !isempty(g.cx)
        sd = sqrt.(diag(Q))
        Q = (sd .* C) .* sd'
        for (k1, k2) in est.calibrated_cov              # estim_params_.calibrated_covariances
            Q[k1, k2] = Q[k2, k1] = est.Sigma_e0[k1, k2]
        end
    end
    if !isempty(g.vn) || !isempty(g.cn)
        sd = sqrt.(diag(H))
        H = (sd .* CH) .* sd'
        for (k1, k2) in est.calibrated_cov_ME           # estim_params_.calibrated_covariances_ME
            H[k1, k2] = H[k2, k1] = est.H0[k1, k2]
        end
    end
    Q, H, CH
end

"Copy of the model's parameter vector with the estimated structural parameters set."
function model_params(est::Estimation, theta::AbstractVector)
    p = copy(est.model.params)
    o = est.n - length(est.groups.p)
    for (i, (_, k, _)) in enumerate(est.groups.p)
        p[k] = theta[o+i]
    end
    p
end

"`steady_state_reuse` (default on; `JDyn.STEADY_STATE_REUSE[] = false` recomputes at every evaluation, as Dynare does; same name as pydyn)."
const STEADY_STATE_REUSE = Ref(get(ENV, "JDYN_STEADY_STATE_REUSE", "1") != "0")

# ------------------------------------------------------------------ state space
function _setup_state_space!(est::Estimation)
    m = est.model
    order_var, state_var, counts = dr_ordering(m.lead_lag_incidence)
    inv = invperm(order_var)
    obs_dr = inv[est.obs_decl]
    state_dr = collect(counts.nstatic+1:counts.nstatic+counts.npred+counts.nboth)
    k2 = sort(union(obs_dr, state_dr))
    est.restrict = order_var[k2]
    est.mf = Int[findfirst(==(o), k2) for o in obs_dr]
    est.restrict_columns = Int[findfirst(==(s), k2) for s in state_dr]
    est.state_var = state_var
    est.loggable = log_mask(m)
    est
end

"""
    solve(est, theta) -> (ys, G, H, params)

Steady state and first-order solution at `theta`: `y_t - ys = G (y_{t-1} - ys) + H u_t` in declaration order (in logs
under `loglinear`) and the parameter vector actually used. Throws `SteadyStateError` or `BlanchardKahnError`.
"""
function solve(est::Estimation, theta::AbstractVector)
    m = est.model
    o = est.options
    # steady_state_reuse (default on, exact): the steady state and the first-order solution are a function of the model parameters only (the steady
    # state does not start from the previous evaluation: it uses the initial values of the .mod file), so an evaluation that moves only the
    # standard deviations / correlations of the shocks and measurement errors (a coordinate of a numerical gradient or Hessian, a Gibbs-type
    # step) reuses the previous solution bit for bit. The key holds everything the solution reads; arrays are returned as stored.
    pm = model_params(est, theta)
    key = nothing
    # discretionary_policy_1.m starts from the previous solution (persistent Hold): the solution at given parameters depends on the calls
    # before, so every evaluation solves again, as in Dynare
    if STEADY_STATE_REUSE[] && !is_discretionary(m)
        key = (pm, exo_steady(m), _initval_vector(m), o["qz_criterium"], o["loglinear"], qz_zero_threshold(m))
        c = est.solve_cache
        if c !== nothing && isequal(c[1], key)
            return c[2]
        end
    end
    sol = first_order(m; params=pm, qz_criterium=o["qz_criterium"], loglinear=o["loglinear"])
    steady_state_introduced_nan(m, pm, sol.params) &&
        throw(SteadyStateError("the steady-state computation made a parameter NaN (info 24)", 24))
    (all(isfinite, sol.G) && all(isfinite, sol.H)) || throw(BlanchardKahnError("the decision rule contains NaN or Inf"))
    out = (sol.ys, sol.G, sol.H, sol.params)
    key === nothing || (est.solve_cache = (key, out))
    out
end

"Matrices of the filter at `theta`: `T`, `R`, `Q`, `H`, observation index `z`, measurement-equation `constant`, steady state and parameters."
function state_space(est::Estimation, theta::AbstractVector)
    Q, Hm = covariances(est, theta)
    ys, G, Hs, params = solve(est, theta)
    r = est.restrict
    (T=G[r, r], R=Hs[r, :], Q=Q, H=Hm, z=est.mf, constant=ys[est.obs_decl], ys=ys, params=params, G=G, Hfull=Hs,
     state_names=m_names(est, r))
end
m_names(est, r) = est.model.endo_names[r]

# ------------------------------------------------------------------ data
function _setup_trends!(est::Estimation)
    est.trend_expr = nothing
    rep = _est_flag(get(est.options, "replicate_dynare_bugs", false)) || _model_replicate_bugs(est.model)
    for st in _trend_blocks(est.model, rep)
        tr = get_or(st, "trends", Dict{String,Any}())
        unknown = [v for v in keys(tr) if !(v in est.varobs)]
        isempty(unknown) || throw(EstimationError("observation_trends on non-observed variables: $unknown"))
        # several blocks (only under observation-trends-not-reset): the later ones add to the earlier
        old = est.trend_expr === nothing ? fill(nothing, length(est.varobs)) : est.trend_expr
        est.trend_expr = Any[get(tr, v, o) for (v, o) in zip(est.varobs, old)]
    end
end

"""
Number of the first observation used, as the trends and the periods of heteroskedastic_shocks count them: options_.first_obs, which the
`data` command (where the sample starts at another observation) leaves at 1.
"""
_first_period(o) = (v = get(o, "first_period", nothing); Int(v === nothing ? o["first_obs"] : v))

"Whether an observation_trends expression names an estimated parameter."
function _trend_estimated(est::Estimation)
    est.trend_expr === nothing && return false
    names = Set(est.model.param_names[k] for (_, k, _) in est.groups.p)
    any(e -> e !== nothing && any(x -> x.match in names, eachmatch(r"[A-Za-z_]\w*", string(e))), est.trend_expr)
end

function _trend(est::Estimation, params, nobs)
    est.trend_expr === nothing && return nothing
    m = est.model
    locals = nothing
    coeff = zeros(length(est.trend_expr))
    for (i, e) in enumerate(est.trend_expr)
        e === nothing && continue
        k = get(m.ip, e isa AbstractString ? strip(e, ('(', ')', ' ')) : "", 0)
        if k > 0                                                  # a parameter alone, the usual case: no interpreter in every likelihood evaluation
            coeff[i] = params[k]
        else
            locals === nothing && (locals = Dict{String,Float64}(zip(m.param_names, params)))
            coeff[i] = Float64(_value(m, e; locals=locals))
        end
    end
    first = _first_period(est.options)
    add = coeff * collect(Float64, first:first+nobs-1)'
    est.options["prefilter"] != 0 && (add = add .- sum(add; dims=2) ./ nobs)
    add
end

function _setup_data!(est::Estimation, data)
    o = est.options
    if data === nothing
        o["datafile"] === nothing && throw(EstimationError("no data: pass data=... or set the datafile option"))
        data = o["datafile"]
    end
    raw = _load_data_once(est.model, data, est.varobs; xls_sheet=get(o, "xls_sheet", nothing), xls_range=get(o, "xls_range", nothing))
    if o["loglinear"] && !o["logdata"]
        any(x -> !isnan(x) && x <= 0, raw) && throw(EstimationError("loglinear without logdata: the data contain non-positive values, whose logarithm is complex"))
        raw = _mlog.(raw)
    end
    data isa AbstractDict && (o["_data_source"] = data)           # the smoother after this estimation reads the same dataset (the data command's series=...)
    o["_alldata"] = copy(raw)                          # DSGE-VAR: observations before first_obs are initial conditions
    first = Int(o["first_obs"])
    nobs = o["nobs"] === nothing ? size(raw, 1) - first + 1 : Int(o["nobs"])
    (first < 1 || nobs < 1 || first - 1 + nobs > size(raw, 1)) &&
        throw(EstimationError("first_obs=$first and nobs=$nobs are not consistent with the $(size(raw, 1)) observations in the data"))
    raw = raw[first:first+nobs-1, :]
    if !haskey(o, "first_date") || o["first_date"] === nothing
        # dataset_.dates(1): the date of the first observation used (for heteroskedastic_shocks periods given as dates)
        st0 = nothing
        if data isa AbstractString && lowercase(splitext(data)[2]) in (".m", ".mat", ".csv", ".xlsx")
            p0 = isabspath(data) ? data : joinpath(est.model.mod_dir, data)
            st0 = try _data_start_date(p0; xls_sheet=get(o, "xls_sheet", nothing), xls_range=get(o, "xls_range", nothing)) catch; nothing end
        end
        o["first_date"] = st0 === nothing ? nothing : (st0[1], st0[2] + first - 1)
    end
    est.rawdata = copy(raw)
    if o["prefilter"] != 0
        for j in axes(raw, 2)
            c = filter(!isnan, raw[:, j])
            raw[:, j] .-= isempty(c) ? 0.0 : _ssum(c) / length(c)      # nanmean.m: Octave mean, a sequential sum
        end
    end
    est.data = raw
    est.nobs = nobs
    nan = isnan.(raw)
    if any(nan)
        est.data_index = [findall(.!nan[t, :]) for t in 1:nobs]
        rows = findall(vec(any(nan; dims=2)))
        est.no_more_missing = rows[end] + 1
    else
        est.data_index, est.no_more_missing = nothing, 1
    end
    _setup_endogenous_prior!(est)
    est
end

"True if the observed variables have a zero steady state (zero log steady state under `loglinear`); Dynare refuses `prefilter` otherwise."
function check_prefilter(est::Estimation, theta=est.x0)
    ss = state_space(est, theta)
    all(c -> abs(c) < 1e-9, ss.constant)
end

# ------------------------------------------------------------------ likelihood
struct _Rejected <: Exception
    info::Int
    penalty::Float64
    msg::String
end

"check_consistency_covariances.m: no off-diagonal entry exceeds the product of the standard deviations."
function _consistent_covariances(C)
    isempty(C) && return true
    sd = sqrt.(diag(C))
    for i in axes(C, 1), j in 1:i-1
        b = sd[i] * sd[j]
        (C[i, j] > b || C[i, j] < -b) && return false
    end
    true
end
# ispd.m: `[~, info] = chol(A)`. Octave mode: Octave's chol (dpotrf 'U' on the upper triangle), whose success at a correlation of
# exactly +-1 depends on the last bit (pydyn's finding, fs2000_analytic_derivation's CMA-ES at a bound); Julia's Cholesky otherwise
_ispd(A) = isempty(A) || (all(isfinite, A) && (octave_exact() ? _rpotrf(Matrix{Float64}(A), 'U')[2] == 0 : isposdef(Hermitian(A))))
function _ispd_penalty(A)
    _ispd(A) && return 0.0
    all(isfinite, A) || return 1.0
    ev = eigvals(Symmetric((A + A') / 2))
    neg = ev[ev .< 0]
    isempty(neg) ? 0.0 : sum(-neg)
end

"Augmented system for the univariate filter with correlated measurement errors (the errors become states, as in Dynare)."
function _expand_for_univariate(T, R, Q, P, Pinf, Z1, Hm)
    pp = size(Hm, 1)
    mm = size(T, 1)
    Z = hcat(Z1, Matrix{Float64}(I, pp, pp))
    Te = [T zeros(mm, pp); zeros(pp, mm + pp)]
    Qe = [Q zeros(size(Q, 1), pp); zeros(pp, size(Q, 1)) Hm]
    Re = [R zeros(size(R, 1), pp); zeros(pp, size(R, 2)) Matrix{Float64}(I, pp, pp)]
    Pe = P === nothing ? nothing : [P zeros(mm, pp); zeros(pp, mm) Hm]
    Pie = Pinf === nothing ? nothing : [Pinf zeros(mm, pp); zeros(pp, mm + pp)]
    Z, Te, Qe, Re, Pe, Pie
end

function _measurement_matrix(est::Estimation, mm)
    Z = zeros(length(est.mf), mm)
    for (i, k) in enumerate(est.mf)
        Z[i, k] = 1.0
    end
    Z
end

# lik_init = 4 and 5 (dsge_likelihood.m, DsgeSmoother.m).
# kalman_steady_state.mex calls SLICOT's SB02OD for the filtering Riccati equation P = T P T' + R Q R' - T P Z' (Z P Z' + H)^-1 Z P T'
# (A = T', B = Z', jobb 'B', R = H, tolerance 1e-16); MatrixEquations.jl's `ared` solves the same equation with the same extended-pencil
# (generalised Schur) method. Octave mode runs SB02OD itself (`sb02od_discrete`, src/reflapack.jl); the default mode uses `ared`, polished by steps of the
# filter, with a once-per-run warning (methods audit rule).
const _ARED_WARNED = Ref(false)
function _ared_notice()
    _ARED_WARNED[] && return
    _ARED_WARNED[] = true
    @warn "lik_init=4: the steady-state Riccati equation is solved by MatrixEquations.jl's ared; Dynare's kalman_steady_state.mex uses SLICOT's SB02OD. Both solve the same discrete algebraic Riccati equation by the extended matrix pencil and ordered generalised Schur form, so the solutions agree to rounding, but they are different codes (Octave mode runs SB02OD)"
    nothing
end

"kalman_steady_state(T', R Q R', Z', H) of Dynare's mex file: the stabilising solution of the filtering Riccati equation (an exception when none exists)."
function _kalman_steady_state(T::AbstractMatrix, R::AbstractMatrix, Q::AbstractMatrix, mf::AbstractVector{<:Integer}, H::AbstractMatrix)
    mm, p = size(T, 1), length(mf)
    B = zeros(mm, p)
    for (i, k) in enumerate(mf)
        B[k, i] = 1.0
    end
    if octave_exact()                          # Octave mode: SLICOT's SB02OD, as the MEX file (src/reflapack.jl)
        R1 = Matrix{Float64}(R)
        out = sb02od_discrete(permutedims(T), B, omtimes(omtimes(R1, Matrix{Float64}(Q)), R1; tb=true), H)
        if out !== nothing
            out[2] == 0 || error(get(SB02OD_MESSAGES, out[2], "Unknown problem!"))
            return out[1]
        end
    end
    _ared_notice()
    QQ = Matrix{Float64}(R * Q * R')
    QQ = (QQ + QQ') / 2
    Hs = (Matrix{Float64}(H) + Matrix{Float64}(H)') / 2
    ME = Base.require(@__MODULE__, :MatrixEquations)                     # only needed here
    ared = Base.invokelatest(getproperty, ME, :ared)
    P = Matrix{Float64}(Base.invokelatest(ared, Matrix{Float64}(T'), B, Hs, QQ)[1])
    # steps of the filter until they move P by rounding errors only: they take out the solver's error (1e-7 in a log-likelihood of 250 without them)
    TT = Matrix{Float64}(T)
    for _ in 1:50
        F = cholesky(Symmetric(P[mf, mf] + Hs); check=false)
        issuccess(F) || break
        W = P[:, mf] / F.U
        P1 = TT * (P - W * W') * TT' + QQ
        P1 = (P1 + P1') / 2
        d = maximum(abs, P1 - P)
        P = P1
        d <= 1e-3 * eps() * maximum(abs, P1) && break
    end
    P
end

"`(stable, nunit)` of `lik_init = 5`: the states that no eigenvector of a unit root loads on, and the number of eigenvalues on the unit circle."
function _unit_root_stable_states(T::AbstractMatrix)
    F = eigen(Matrix{Float64}(T))
    unit = abs.(abs.(F.values) .- 1) .< 1e-7
    V = F.vectors[:, unit]
    findall(vec(sum(abs.(V); dims=2)) .< 1e-5), length(F.values) - count(x -> abs(abs(x) - 1) > 1e-7, F.values)
end

"""
lik_init = 5 initial covariance (dsge_likelihood.m case 5; DsgeSmoother.m with `smoother=true`): eigenvectors of the unit-root eigenvalues
mark the unstable states, `stable` the states they do not load on, and the Lyapunov solution of the stable block is written into
`Harvey*eye(nunit)` (dsge_likelihood.m; `nunit` = number of unit roots) or `Harvey*eye(np)` (DsgeSmoother.m). Octave's indexed assignment
grows the matrix when an index is beyond its size, which is reproduced; a result that is not np x np makes the filter fail on a
nonconformant product, so that is an error here.
"""
function _lik_init5_pstar(T::AbstractMatrix, R::AbstractMatrix, Q::AbstractMatrix, harvey::Real, lyap::Function; smoother::Bool=false,
                          replicate_dynare_bugs::Bool=false)
    np = size(T, 1)
    stable, nunit = _unit_root_stable_states(T)
    n0 = smoother ? np : nunit
    # believed Dynare bug `lik-init-5-pstar-nunit`: dsge_likelihood.m builds Harvey*eye(nunit) where DsgeSmoother.m has eye(np); by default
    # the likelihood takes the smoother's, whenever the two differ (some state is not a unit root)
    n0 != np && !dynare_bug("lik-init-5-pstar-nunit", replicate_dynare_bugs) && (n0 = np)
    Pstar = harvey * Matrix{Float64}(I, n0, n0)
    Pt = lyap(Matrix{Float64}(T[stable, stable]), Matrix{Float64}(R[stable, :]), Q)
    nr = isempty(stable) ? n0 : max(n0, maximum(stable))
    if nr > n0
        P2 = zeros(nr, nr)
        P2[1:n0, 1:n0] = Pstar
        Pstar = P2
    end
    Pstar[stable, stable] = Pt
    size(Pstar) == (np, np) ||
        throw(EstimationError("lik_init=5: the initial covariance matrix is $(size(Pstar, 1))x$(size(Pstar, 2)) for $np states (Octave: operator *: nonconformant arguments in the Kalman filter); Dynare 7.2 builds it as Harvey_scale_factor*eye(nunit) before filling in the stable block"))
    Pstar
end

"""
    _dsge_likelihood(est, theta; bounds=(est.lb, est.ub), with_lik=false) -> (fval, info, penalty, loglik, logprior, lik)

Dynare's `dsge_likelihood`: `fval` is minus the log posterior kernel (minus the log likelihood for ML) and Inf when the
point is rejected, `info` Dynare's code (0 = fine; 41/42 bounds, 43/44 covariance not positive definite, 3/4/5 Blanchard-Kahn,
20-22 steady state, 45/46/50 likelihood, 40/47 prior), `penalty` Dynare's `info(4)`.
"""
function _dsge_likelihood(est::Estimation, theta::AbstractVector; bounds=(est.lb, est.ub), with_lik=false, base_value=nothing, unconditional::Bool=false)
    _follow_sigma!(est)
    _HINT_SAID[] || _heap_hint_notice()
    tr = _OBJ_TRACE[]
    special = base_value !== nothing || unconditional
    if tr === nothing
        r = _dsge_likelihood_body(est, theta; bounds=bounds, with_lik=with_lik, base_value=base_value, unconditional=unconditional)
        special || _remember_evaluation!(est, theta, r, with_lik)
        return r
    end
    r = _dsge_likelihood_body(est, theta; bounds=bounds, with_lik=with_lik, base_value=base_value, unconditional=unconditional)
    special || _remember_evaluation!(est, theta, r, with_lik)
    _OBJ_TRACE_CTX[] = (base_value, unconditional)
    tr(est, theta, r)
    r
end
# the likelihood_base_value and `unconditional` of the evaluation `_OBJ_TRACE` is called for
const _OBJ_TRACE_CTX = Ref{Any}((nothing, false))
# The value of the objective at the point an optimiser ends at is taken from the evaluation the optimiser made (Dynare takes fval from the
# optimiser and never evaluates there again; under discretion an evaluation would also move discretionary_policy_1.m's persistent Hold).
function _remember_evaluation!(est::Estimation, theta, r, with_lik)
    r[2] == 0 || return nothing
    d = get!(() -> Dict{Vector{Float64},Float64}(), est.model.cache, :disc_evals)::Dict{Vector{Float64},Float64}
    # the values belong to one Estimation (another data set or options at the same point gives another value)
    if get(est.model.cache, :disc_evals_est, nothing) !== objectid(est)
        empty!(d)
        est.model.cache[:disc_evals_est] = objectid(est)
    end
    length(d) > 20000 && empty!(d)
    d[Float64.(theta)] = r[1]
    nothing
end
# Debugging hook (fidelity3): a function (Y, a, P, T, QQ, H, z) called with the inputs of the multivariate Kalman filter of the likelihood
const _KF_INPUT_TRACE = Ref{Any}(nothing)
# Debugging hook (tools/fidelity): a function (est, theta, result) called after every evaluation of `_dsge_likelihood`, to record an
# optimiser's path call by call for the comparison with Dynare's under Octave. `nothing` (the default) costs one load.
const _OBJ_TRACE = Ref{Any}(nothing)

function _dsge_likelihood_body(est::Estimation, theta::AbstractVector; bounds=(est.lb, est.ub), with_lik=false, base_value=nothing, unconditional::Bool=false)
    o = est.options
    theta = Float64.(theta)
    est.last_info = ""
    est.last_info_code = 0
    haskey(o, "nl") && return _nonlinear_dsge_likelihood(est, theta; bounds=bounds, with_lik=with_lik)     # order 2
    reject(info, pen, msg) = (est.last_info = msg; est.last_info_code = info; (Inf, info, pen, NaN, NaN, Float64[]))
    lb, ub = bounds
    if any(theta .< lb)
        k = findall(theta .< lb)
        return reject(41, sum(abs2, lb[k] - theta[k]), "below the lower bound (info 41)")
    end
    if any(theta .> ub)
        k = findall(theta .> ub)
        return reject(42, sum(abs2, theta[k] - ub[k]), "above the upper bound (info 42)")
    end
    Q, Hm = covariances(est, theta)
    if !isempty(est.groups.cx) && !_ispd(Q[est.Q_check, est.Q_check])
        return reject(43, _ispd_penalty(Q[est.Q_check, est.Q_check]), "covariance matrix of the structural shocks is not positive definite (info 43)")
    end
    if (!isempty(est.groups.cn) || !isempty(est.calibrated_cov_ME)) && !_ispd(Hm[est.H_check, est.H_check])
        return reject(44, _ispd_penalty(Hm[est.H_check, est.H_check]), "covariance matrix of the measurement errors is not positive definite (info 44)")
    end
    if !isempty(est.calibrated_cov_ME) && !_consistent_covariances(Hm)
        return reject(72, 2 * sum(Hm[i, j]^2 for (i, j) in est.calibrated_cov_ME),
                      "the calibrated covariances of the measurement errors are inconsistent with their variances (info 72)")
    end
    mom = get(o, "mom", nothing)
    mom === nothing || return _mom_objective(est, mom::MomProblem, theta, Q, Hm, reject, with_lik)   # src/mom.jl
    _occ_likelihood_options(est) === nothing ||                                                  # src/occbin_estimation.jl
        return _occbin_likelihood(est, theta, with_lik; base_value=base_value, unconditional=unconditional)
    # options_.likelihood_base_value only acts on the piecewise Kalman filter; the unconditional likelihood is only asked for with OccBin
    unconditional && throw(EstimationError("the unconditional likelihood (draw_init_state_from_smoother.m) is only evaluated for OccBin models"))
    if dsge_var_active(est)                                                                      # src/dsge_var.jl
        rj = _dvar_precheck(est, theta)
        rj === nothing || return rj
    end
    local ys, G, Hs, params
    try
        ys, G, Hs, params = solve(est, theta)
    catch e
        if e isa SteadyStateError
            # dsge_likelihood.m: codes 19, 20, 21, 23 are penalised by info(2) when it is finite (residuals'*residuals, the squared imaginary parts),
            # every other code by 0.1; a failure without one of Dynare's codes counts as 22 (src/steady.jl: the complex and NaN checkpoints)
            c = e.code in (19, 20, 21, 22, 23, 24) ? e.code : 22
            return reject(c, (c in (19, 20, 21, 23) && isfinite(e.penalty)) ? e.penalty : 0.1, "steady state: $(e.msg)")
        elseif e isa BlanchardKahnError
            iv = bk_info_vector(e)
            # Dynare's codes: 7 an eigenvalue close to 0/0, 5 the rank condition, 3/4 Blanchard-Kahn, 6 a complex Jacobian (info(2): the squared
            # imaginary parts), 8 / 10 NaN / Inf in the Jacobian; dsge_likelihood.m penalises 3, 4, 5, 6 and the reductions' codes by info(2)
            code = Int(iv[1])
            pen = (code in (3, 4, 5, 6) || 401 <= code <= 413) && isfinite(iv[2]) ? iv[2] : 0.1
            return reject(code, pen, "solution: $(e.msg)")
        elseif e isa LoglinearError
            return reject(26, isfinite(e.penalty) ? e.penalty : 0.1, "steady state: $(e.msg)")
        elseif e isa DomainError || e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException
            return reject(22, 0.1, "steady state or solution: $(sprint(showerror, e))")
        end
        rethrow()
    end
    r = est.restrict
    T, R, z = G[r, r], Hs[r, :], est.mf
    (all(isfinite, T) && all(isfinite, R)) || return reject(3, 0.1, "the decision rule contains NaN or Inf")
    restrictions = _endo_restrictions(est.model)                          # irf_calibration / moment_calibration (src/gsa_restrictions.jl)
    if !isempty(restrictions) && !dsge_var_active(est)
        v = _restriction_info(restrictions, est, theta, ys, G, Hs, params, Q)
        v[1] == 0 || return reject(_ENDO_PRIOR_INFO, _restriction_penalty(v), "the endogenous prior restrictions are violated (info 49)")
    end
    dsge_var_active(est) && return _dvar_likelihood(est, theta, ys, T, R, Q, z)
    mm = size(T, 1)
    pp = length(z)
    # dsge_likelihood.m: trend = repmat(constant,1,nobs)+trend_addition; Y = transpose(dataset_.data)-trend (constant and trend first)
    trend = _trend(est, params, est.nobs)
    Y = trend === nothing ? permutedims(est.data) .- ys[est.obs_decl] : permutedims(est.data) .- (ys[est.obs_decl] .+ trend)
    o["kalman_algo"] == 5 && !o["conditional_likelihood"] && return _skewed_dsge_likelihood(est, theta, G, Hs, Q, Hm, Y, ys, params, with_lik, reject)      # src/skewed_kalman.jl
    if o["conditional_likelihood"]
        isempty(est.groups.i) || _model_replicate_bugs(est.model) || throw(EstimationError("conditional_likelihood does not use estimated initial states (Dynare ignores them there without a message): " *
            "drop conditional_likelihood, or give fixed values in a filter_initial_state block"))
        S0 = zeros(mm)                                                    # the known state of period 0: the steady state, or that of a filter_initial_state block
        if _has_initial_state_block(est.model)
            a0 = _fis_state(est.model, dr_ordering(est.model.lead_lag_incidence)[2], ys, params, _est_flag(o["loglinear"]))[r]
            all(iszero, a0) || dynare_bug("initial-state-block-ignored", _model_replicate_bugs(est.model)) || (S0 = a0)
        end
        return _conditional_likelihood(est, theta, T, R, Q, Hm, z, Y, with_lik, reject, S0)
    end
    oct = octave_exact()
    QQ = oct ? omtimes(omtimes(R, Q), R; tb=true) : R * Q * R'
    # heteroskedastic_filter (src/heteroskedastic.jl): the path of R Q_t R'; the initial covariance and the diffuse setup use the constant QQ;
    # `first_period`: what the first prediction then lacks
    het = _est_flag(o["heteroskedastic_filter"])
    Qvec = het ? heteroskedastic_qvec(Q, heteroskedastic_arrays(est.model, est.nobs, _first_period(o); first_date=get(o, "first_date", nothing))...) : nothing
    QQf = het ? heteroskedastic_rqr(R, Qvec) : QQ
    first_period = het ? heteroskedastic_first_period(R, Q, Qvec, _model_replicate_bugs(est.model)) : nothing
    a = zeros(mm)
    # filter_initial_state (set_Kalman_starting_values.m): the prescribed period-0 state a0 enters the likelihood as the first prediction T a0
    a0 = _has_initial_state_block(est.model) ?
         _fis_state(est.model, dr_ordering(est.model.lead_lag_incidence)[2], ys, params, _est_flag(o["loglinear"])) : nothing
    if a0 !== nothing && any(!iszero, a0)
        a = T * a0[r]
    end
    a_tm0 = nothing
    if !isempty(est.groups.i)
        # set_Kalman_starting_values.m with M_.endo_initial_state.status (estimate_initial_states_endogenous_prior): the estimated initial states
        # (the 'init' entries of the parameter vector) are the period-0 state; a_0_given_tm0 is kept for init_state_endogenous_prior.m
        with_lik === false || throw(EstimationError("the per-observation likelihood with estimated initial states is not supported"))
        a0i = _init_state_deviation(est, theta, ys)
        a_tm0 = zeros(mm)
        a_tm0[est.restrict_columns] = a0i[est.state_var]
        a = oct ? vec(omtimes(T, a0i[r])) : T * a0i[r]
    end
    pre = o["presample"]
    kt, rt = o["kalman_tol"], o["riccati_tol"]
    di_all = est.data_index
    algo = o["kalman_algo"]
    dLIK = 0.0
    dp = 0
    dlik = Float64[]
    P = zeros(mm, mm)
    Pinf = nothing
    expanded = double_h = false
    Zu, Tu, Qu, Ru, QQu, Hdiag = nothing, T, Q, R, QQf, nothing
    function prepare_univariate!(P_, Pinf_)
        # diagonal measurement-error covariance: Z is a selector; otherwise the errors are added to the state vector
        if all(abs.(Hm - Diagonal(diag(Hm))) .< 1e-14)
            Zu, Tu, Qu, Ru, QQu, Hdiag = _measurement_matrix(est, mm), T, Q, R, QQf, diag(Hm)
            return P_, Pinf_
        end
        Z, Te, Qe, Re, Pe, Pie = _expand_for_univariate(T, R, Q, P_, Pinf_, _measurement_matrix(est, mm), Hm)
        expanded = true
        QQe = if het       # dsge_likelihood.m: Q(:,:,kv) = blkdiag(Qvec(:,:,kv), H) for every period, then R*Q(:,:,t+1)*R' in the filter
            Qe3 = zeros(size(Q, 1) + pp, size(Q, 1) + pp, size(Qvec, 3))
            for kv in axes(Qvec, 3)
                Qe3[1:size(Q, 1), 1:size(Q, 1), kv] = Qvec[:, :, kv]
                Qe3[size(Q, 1)+1:end, size(Q, 1)+1:end, kv] = Hm
            end
            heteroskedastic_rqr(Re, Qe3)
        else
            oct ? omtimes(omtimes(Re, Qe), Re; tb=true) : Re * Qe * Re'
        end
        Zu, Tu, Qu, Ru, QQu, Hdiag = Z, Te, Qe, Re, QQe, zeros(pp)
        Pe, Pie
    end
    if o["lik_init"] == 1
        algo = algo == 2 ? 2 : 1
        P = lyapunov_solver(T, R, Q, QQ; db=o["lyapunov_db"], srs=o["lyapunov_srs"], doubling_tol=o["lyapunov_doubling_tol"],
                            qz_criterium=o["qz_criterium"], lyapunov_complex_threshold=o["lyapunov_complex_threshold"], oct=oct,
                            fp=o["lyapunov_fp"], fp_tol=o["lyapunov_fixed_point_tol"], fp_state=o["lyapunov_fp"] ? lyapunov_fp_state(est.model) : nothing)
    elseif o["lik_init"] == 2
        algo = algo == 2 ? 2 : 1
        P = o["Harvey_scale_factor"] * Matrix{Float64}(I, mm, mm)
        o["Harvey_scale_factor"] == 0 && (P = T * P * T' + QQ)
    elseif o["lik_init"] == 4
        # dsge_likelihood.m case 4: the steady state of the Riccati equation; when it cannot be solved Dynare says so and uses lik_init=1
        algo = algo == 2 ? 2 : 1
        P = try
            _kalman_steady_state(T, R, Q, z, Hm)
        catch e
            e isa InterruptException && rethrow()
            println(e isa ErrorException ? e.msg : sprint(showerror, e))
            println("dsge_likelihood:: I am not able to solve the Riccati equation, so I switch to lik_init=1!")
            lyapunov_solver(T, R, Q, QQ; db=o["lyapunov_db"], srs=o["lyapunov_srs"], doubling_tol=o["lyapunov_doubling_tol"],
                            qz_criterium=o["qz_criterium"], lyapunov_complex_threshold=o["lyapunov_complex_threshold"], oct=oct,
                            fp=o["lyapunov_fp"], fp_tol=o["lyapunov_fixed_point_tol"], fp_state=o["lyapunov_fp"] ? lyapunov_fp_state(est.model) : nothing)
        end
    elseif o["lik_init"] == 5
        algo = algo == 2 ? 2 : 1
        P = _lik_init5_pstar(T, R, Q, o["Harvey_scale_factor"],
                (Tt, Rt, Qt) -> lyapunov_solver(Tt, Rt, Qt, Rt * Qt * Rt'; db=o["lyapunov_db"], srs=o["lyapunov_srs"], doubling_tol=o["lyapunov_doubling_tol"],
                            qz_criterium=o["qz_criterium"], lyapunov_complex_threshold=o["lyapunov_complex_threshold"], oct=oct,
                            fp=o["lyapunov_fp"], fp_tol=o["lyapunov_fixed_point_tol"], fp_state=o["lyapunov_fp"] ? lyapunov_fp_state(est.model) : nothing), replicate_dynare_bugs=_model_replicate_bugs(est.model))
    else
        algo = algo == 0 ? 3 : algo
        Pstar, Pinf = compute_Pinf_Pstar(z, T, R, Q, o["qz_criterium"], est.restrict_columns)
        first_period === nothing || (Pstar = Pstar .+ first_period)
        singular = false
        P = Pstar
        if algo == 3
            dLIK, dlik, a1, P1 = kalman_filter_d(Y, a, Pinf, Pstar, T, QQf, Hm, z; kalman_tol=kt,
                                                 diffuse_kalman_tol=o["diffuse_kalman_tol"], presample=pre, data_index=di_all)
            if isinf(dLIK)
                singular = true               # as Dynare: redo the diffuse stage observation by observation
            else
                a, P = a1, P1
            end
        end
        if singular || algo == 4
            P0, Pinf0 = prepare_univariate!(Pstar, Pinf)
            a = vcat(a, zeros(size(P0, 1) - length(a)))           # T times the prescribed period-0 state (zero without filter_initial_state)
            dLIK, dlik, a, P = univariate_kalman_filter_d(Y, a, Pinf0, P0, Tu, QQu, Hdiag, Zu; kalman_tol=kt,
                                                          diffuse_kalman_tol=o["diffuse_kalman_tol"], presample=pre, data_index=di_all)
            # correlated measurement errors: they are now states (their covariance is in Q), so the remaining periods go through the filter of the
            # augmented system. Dynare 7.2 (dsge_likelihood.m, kalman_algo 0 or 3) goes on with the multivariate filter on the augmented T, Q, R,
            # Z and P with the original H, which counts the measurement errors twice (`diffuse-corr-me-double-h`)
            if expanded && algo == 3
                double_h = dynare_bug("diffuse-corr-me-double-h", _model_replicate_bugs(est.model))
                double_h || (algo = 4)
            end
        end
        isnan(dLIK) && return reject(45, 0.1, "the diffuse filter did not leave the diffuse stage, or a variance is negative (info 45)")
        dp = length(dlik)
    end
    all(isfinite, P) || return reject(50, 0.1, "initial state covariance is not finite")
    first_period === nothing || o["lik_init"] == 3 || (P = add_first_period(P, first_period, R, Q, o["lik_init"] in (2, 5) && o["Harvey_scale_factor"] != 0))     # (lik_init = 3: before the diffuse periods)
    di = di_all === nothing ? nothing : di_all[dp+1:end]
    nmm = max(est.no_more_missing - dp, 1)
    Ys = Y[:, dp+1:end]
    LIK = 0.0
    lik = Float64[]
    likm = nothing
    fast = o["fast_kalman_filter"] && (algo == 1 || algo == 3) && di === nothing && !het
    if fast
        # dsge_likelihood.m: Chandrasekhar recursions (kalman_filter_fast.m); diffuse periods are penalised (info 55)
        dp > 0 && return reject(55, 0.1, "fast_kalman_filter with diffuse periods (info 55)")
        LIK, lik = kalman_filter_fast(Ys, a, P, T, Hm, z; kalman_tol=kt, presample=pre, diffuse_periods=dp)
        if isinf(LIK)
            o["use_univariate_filters_if_singularity_is_detected"] || return reject(50, 0.1, "the forecast-error covariance is singular (info 50)")
            algo = algo == 1 ? 2 : 4
        end
    elseif algo == 1 || algo == 3
        _KF_INPUT_TRACE[] === nothing || _KF_INPUT_TRACE[](Ys, a, P, T, QQ, Hm, z)
        LIK, lik = double_h ? kalman_filter_zmatrix(Ys, a, P, Tu, het ? QQu[:, :, dp+1:end] : QQu, Hm, Zu; kalman_tol=kt, riccati_tol=rt, presample=pre,
                                                    diffuse_periods=dp, data_index=di, no_more_missing=nmm, rescale=o["rescale_prediction_error_covariance"]) :
                   kalman_filter(Ys, a, P, T, het ? QQf[:, :, dp+1:end] : QQ, Hm, z; kalman_tol=kt, riccati_tol=rt, presample=pre, diffuse_periods=dp,
                                 data_index=di, no_more_missing=nmm, rescale=o["rescale_prediction_error_covariance"],
                                 zflag=o["lik_init"] == 3)
        if isinf(LIK)
            o["use_univariate_filters_if_singularity_is_detected"] || return reject(50, 0.1, "the forecast-error covariance is singular (info 50)")
            algo = algo == 1 ? 2 : 4
        end
    end
    if algo == 2 || algo == 4
        if Zu === nothing
            P, _ = prepare_univariate!(P, nothing)
            expanded && length(a) == mm && (a = vcat(a, zeros(pp)))
        end
        _KF_INPUT_TRACE[] === nothing || _KF_INPUT_TRACE[](Ys, a, P, Tu, QQu, Hdiag, Zu)
        LIK, lik, likm = univariate_kalman_filter(Ys, a, P, Tu, het ? QQu[:, :, dp+1:end] : QQu, Hdiag, Zu; kalman_tol=kt, riccati_tol=rt, presample=pre,
                                                  diffuse_periods=dp, data_index=di, no_more_missing=nmm)
    end
    est.last_filter = Dict(1 => "multivariate", 2 => "univariate", 3 => "multivariate (diffuse)", 4 => "univariate (diffuse)")[algo]
    isnan(LIK) && return reject(45, 0.1, "the likelihood is NaN (info 45)")
    isinf(LIK) && return reject(50, 0.1, "the forecast-error covariance is singular (info 50)")
    LIK += dLIK
    lnprior = logpdf(est.prior, theta)
    if isinf(lnprior) || isnan(lnprior)
        info = isnan(lnprior) ? 47 : 40
        est.last_info = "the prior density is zero, infinite or NaN (info $info)"
        est.last_info_code = info
        return Inf, info, 0.1, -LIK, lnprior, Float64[]
    end
    # dsge_likelihood.m: DLIK = [-lnprior; lik(:)], where lik is the (period, observable) matrix of the univariate filter
    # (with_lik = :opg, newrat's outer-product Hessian); with_lik = true gives the per-period terms
    contrib = with_lik === false ? Float64[] : (with_lik === :opg && likm !== nothing && dp == 0) ? vec(likm[pre+1:end, :]) : vcat(dlik, lik)[pre+1:end]
    if a_tm0 !== nothing
        # dsge_likelihood.m: fval = likelihood - lnpriorendoinitstate - (lnprior - lnpriorinitstate): the declared prior of the 'init' parameters is
        # replaced by the endogenous prior of the initial state
        lnendo, lninit = _init_state_endogenous_prior(est, a_tm0, T, R, Q, theta)
        return _minus_prior_restrictions(est, theta, LIK - lnendo - (lnprior - lninit)), 0, 0.0, -LIK, lnprior, contrib
    end
    if _endo_prior(est) !== nothing
        lnpriormom = _linear_endogenous_prior(est, T, R, Q, z, Hm, Y)
        return _minus_prior_restrictions(est, theta, LIK - lnprior - lnpriormom), 0, 0.0, -LIK, lnprior, contrib
    end
    _minus_prior_restrictions(est, theta, LIK - lnprior), 0, 0.0, -LIK, lnprior, contrib
end

"dsge_likelihood.m: `if options_.prior_restrictions.status, fval = fval - feval(options_.prior_restrictions.routine, ...)`."
_minus_prior_restrictions(est::Estimation, theta, fval) =
    est.prior_restrictions === nothing ? fval : fval - Float64(est.prior_restrictions(est, theta))

"""
`dsge_conditional_likelihood_1.m`: the likelihood of the data conditional on the state `S0` of period 0 (deviations from the steady state; zero in Dynare), the shocks being recovered from the
observations (as many shocks as observed variables, no measurement error, no missing data).
"""
function _conditional_likelihood(est::Estimation, theta, T, R, Q, Hm, z, Y, with_lik, reject, S0::Vector{Float64})
    o = est.options
    if any(Hm .!= 0) || !isempty(est.groups.cn) || !isempty(est.groups.cx)
        throw(EstimationError("Option conditional_likelihood does not support declaration of measurement errors. " *
              "You can specify the measurement errors in the model block directly by adding measurement equations."))
    end
    est.data_index === nothing || throw(EstimationError("Option conditional_likelihood is not compatible with missing observations."))
    pp, rr = size(Y, 1), size(Q, 1)
    pp == rr || throw(EstimationError("With conditional_likelihood the number of innovations must be equal to the number of observed varilables!"))
    pre = o["presample"]
    Qv = _est_flag(o["heteroskedastic_filter"]) ? _conditional_variances(est, Q, size(Y, 2)) : nothing
    if octave_exact() && Qv === nothing
        r = _conditional_likelihood_octave(est, T, R, Q, z, Y, reject, S0)
        r isa Tuple && return r
        LIK, llik = r.LIK, r.llik
        @goto finish
    end
    iQc = cholesky(Hermitian(inv(Q), :U)).U                              # chol(inv(Q))
    A = R[z, :]
    F = lu(A; check=false)
    (any(iszero, diag(F.U)) || !all(isfinite, A)) && return reject(50, 0.1, "R(Z,:) is singular (info 50)")
    # [L,U] = lu(A): A = P'LU, so U\(L\Y) = A\Y up to the permutation, which cancels in the determinant of the constant
    const_ = -0.5 * rr * log(2pi) - log(abs(prod(diag(F.U)))) + sum(log, diag(iQc))
    Ytild = A \ Y
    Ttild = A \ T[z, :]
    S = copy(S0)
    llik = zeros(size(Y, 2))
    made = Dict{Matrix{Float64},Any}()                                    # each period's shocks with their own covariance matrix
    for t in 1:size(Y, 2)
        eps_ = Ytild[:, t] - Ttild * S
        S = T * S + R * eps_
        if t > pre && Qv !== nothing
            C = get!(() -> cholesky(Hermitian(Qv[:, :, t]); check=false), made, Qv[:, :, t])
            issuccess(C) || return reject(43, 0.1, "a period's covariance matrix of the shocks is not positive definite (info 43)")
            llik[t] = const_ - sum(log, diag(iQc)) - 0.5 * (logdet(C) + dot(eps_, C \ eps_))
        elseif t > pre
            u = iQc * eps_
            llik[t] = const_ - 0.5 * dot(u, u)
        end
    end
    LIK = -sum(llik)
    @label finish
    isinf(LIK) && return reject(50, 0.1, "the conditional likelihood is infinite (info 50)")
    isnan(LIK) && return reject(45, 0.1, "the conditional likelihood is NaN (info 45)")
    est.last_filter = "conditional likelihood"
    lnprior = logpdf(est.prior, theta)
    if isinf(lnprior) || isnan(lnprior)
        info = isnan(lnprior) ? 47 : 40
        est.last_info = "the prior density is zero, infinite or NaN (info $info)"
        est.last_info_code = info
        return Inf, info, 0.1, -LIK, lnprior, Float64[]
    end
    if _endo_prior(est) !== nothing
        lnpriormom = _linear_endogenous_prior(est, T, R, Q, z, Hm, Y)
        return _minus_prior_restrictions(est, theta, LIK - lnprior - lnpriormom), 0, 0.0, -LIK, lnprior, with_lik !== false ? -llik[pre+1:end] : Float64[]
    end
    _minus_prior_restrictions(est, theta, LIK - lnprior), 0, 0.0, -LIK, lnprior, with_lik !== false ? -llik[pre+1:end] : Float64[]
end

"The shocks' covariance matrices of all periods for the conditional likelihood, `nothing` where the ordinary one holds (`heteroskedastic_densities`)."
function _conditional_variances(est::Estimation, Q, T::Int)
    m, o = est.model, est.options
    Qv = heteroskedastic_qvec(Q, heteroskedastic_arrays(m, est.nobs, _first_period(o); first_date=get(o, "first_date", nothing))...)
    heteroskedastic_densities(Q, Qv, _model_replicate_bugs(m), m.exo_names, Int(o["presample"]), trues(T, size(Q, 1)))
end

# Octave mode: dsge_conditional_likelihood_1.m in Octave's operations: chol(inv(Q)) (Octave's inv, dpotrf 'U'), [L,U] = lu(R(Z,:))
# (dgetrf; L returned row-permuted, P'*L), U\(L\Y) with Octave's dense `\` (L is a full matrix to its type probe, U upper triangular),
# prod/sum in order, glibc log, reference dgemv/ddot. Returns (LIK=, llik=) or a rejection tuple.
function _conditional_likelihood_octave(est::Estimation, T, R, Q, z, Y, reject, S0::Vector{Float64})
    rr = size(Q, 1)
    iQc = ochol(oinv(Matrix{Float64}(Q)))
    A = Matrix{Float64}(R[z, :])
    all(isfinite, A) || return reject(50, 0.1, "R(Z,:) is not finite (info 50)")
    LU, ipiv, _ = _rgetrf(A)
    n = size(A, 1)
    Lu = Matrix{Float64}(I, n, n)
    for j in 1:n, i in j+1:n
        Lu[i, j] = LU[i, j]
    end
    U = triu(LU)
    perm = collect(1:n)                         # P*A = L*U: apply the row interchanges of ipiv
    for i in 1:n
        k = Int(ipiv[i]); perm[i], perm[k] = perm[k], perm[i]
    end
    L = zeros(n, n)
    for i in 1:n
        L[perm[i], :] = Lu[i, :]                # Octave's two-output lu: L = P' * L
    end
    pd = 1.0
    for i in 1:n
        pd *= U[i, i]
    end
    sl = 0.0
    for i in 1:rr
        sl += _glog(iQc[i, i])
    end
    const_ = -0.5 * rr * _glog(2 * pi) - _glog(abs(pd)) + sl
    Yf = Matrix{Float64}(Y)
    Ytild = omldivide(U, omldivide(L, Yf))
    Ttild = omldivide(U, omldivide(L, Matrix{Float64}(T[z, :])))
    Tm, Rm = Matrix{Float64}(T), Matrix{Float64}(R)
    S = copy(S0)
    llik = zeros(size(Y, 2))
    pre = est.options["presample"]
    for t in 1:size(Y, 2)
        epsv = Ytild[:, t] .- vec(omtimes(Ttild, S))
        if t > pre
            u = vec(omtimes(iQc, epsv))
            S = vec(omtimes(Tm, S)) .+ vec(omtimes(Rm, epsv))
            llik[t] = const_ - 0.5 * _rddot(u, u)
        else
            S = vec(omtimes(Tm, S)) .+ vec(omtimes(Rm, epsv))
        end
    end
    (LIK=-_ssum(llik), llik=llik)
end

"""
    log_likelihood(est, theta) -> Float64

Log likelihood of the data at `theta` (bounds are not checked); `-Inf` if the steady state or the solution fails or
the filter breaks down (the reason is kept in `est.last_info`).
"""
function log_likelihood(est::Estimation, theta::AbstractVector)
    _, info, _, ll = _dsge_likelihood(est, theta; bounds=(fill(-Inf, est.n), fill(Inf, est.n)))
    (info == 0 || info == 40 || info == 47) ? ll : -Inf
end

"Log prior density (0 for maximum likelihood)."
log_prior(est::Estimation, theta::AbstractVector) = logpdf(est.prior, theta)

"""
    log_posterior(est, theta; bounds=nothing) -> Float64

Log posterior kernel, minus the value of Dynare's `dsge_likelihood`: `-Inf` outside the bounds, when the model cannot be
solved, or when the prior density is zero. `bounds=(lb, ub)` replaces the bounds of the mode search (the sampler passes
the prior support alone, as Dynare's Metropolis-Hastings does).
"""
function log_posterior(est::Estimation, theta::AbstractVector; bounds=nothing, base_value=nothing, unconditional::Bool=false)
    fval, info, _ = _dsge_likelihood(est, theta; bounds=bounds === nothing ? (est.lb, est.ub) : bounds, base_value=base_value, unconditional=unconditional)
    info == 0 ? -fval : -Inf
end

"""
`-rejection_objective_function(@dsge_likelihood, x, threshold_val, ...)`: the log posterior with options_.likelihood_base_value =
threshold_val - lnprior (the piecewise Kalman filter stops early when an upper bound of the likelihood is below it; other filters ignore it).
"""
function rejection_log_posterior(est::Estimation, theta::AbstractVector, threshold::Real; bounds=nothing, unconditional::Bool=false)
    lnprior = logpdf(est.prior, Float64.(theta))
    log_posterior(est, theta; bounds=bounds, base_value=threshold - lnprior, unconditional=unconditional)
end

"Log density of each observation after the presample."
function log_likelihood_contributions(est::Estimation, theta::AbstractVector)
    _, info, _, _, _, lik = _dsge_likelihood(est, theta; with_lik=true)
    info == 0 || throw(EstimationError("the likelihood cannot be evaluated: $(est.last_info)"))
    -lik
end

# ------------------------------------------------------------------ mode, Hessian, Laplace
"Hessian of minus the log posterior at `theta` (Dynare's `hessian.m`)."
hessian(est::Estimation, theta::AbstractVector; gstep=est.options["gstep"]) =
    hessian(x -> -log_posterior(est, x), theta, gstep)

"""
`hessian.m` of `penalty_objective_function.m` (use_penalized_objective_for_hessian): where the likelihood cannot be computed the objective is
`fval`, its value at `theta`, plus the penalty.
"""
_penalized_hessian(est::Estimation, theta::AbstractVector, fval::Float64) =
    hessian(x -> penalty_objective(th -> (r = _dsge_likelihood(est, th); (r[1], r[2], r[3])), x, fval)[1], theta, est.options["gstep"])

"Inverse computed after scaling to unit diagonal, as in `dynare_estimation_1.m`."
function inverse_hessian(hh::AbstractMatrix)
    hsd = sqrt.(diag(hh))
    s = hsd * hsd'
    # Octave mode: Octave's inv (an exactly singular matrix gives Inf, as dynare_estimation_1.m then stores std Inf)
    octave_exact() && return oinv(Matrix{Float64}(hh ./ s)) ./ s
    inv(hh ./ s) ./ s
end

"Laplace approximation of the log marginal data density."
function laplace(est::Estimation, theta::AbstractVector, invhess::AbstractMatrix; lp=nothing)
    any(<=(0), diag(invhess)) && return NaN          # not a covariance matrix (a noisy Hessian, e.g. with a particle filter)
    stdh = sqrt.(diag(invhess))
    (any(!isfinite, stdh) || !_ispd(invhess)) && return NaN
    logdet_ = log(det(invhess ./ (stdh * stdh'))) + 2 * sum(log, stdh)
    0.5 * est.n * log(2 * pi) + 0.5 * logdet_ + (lp === nothing ? log_posterior(est, theta) : lp)
end

# optim options of each mode_compute, as dynare_minimize_objective.m reads them ("verbosity"/"SaveFiles": display only)
const _OPTIM_KEYS = Dict(0 => String[], 1 => ["MaxIter", "TolFun", "TolX", "Display", "GradObj", "MaxFunEvals", "Algorithm", "FinDiffType", "FinDiffRelStep", "TypicalX", "UseParallel"], 4 => ["MaxIter", "InitialInverseHessian", "TolFun", "NumgradEpsilon", "NumgradAlgorithm", "verbosity", "SaveFiles"],
    5 => ["MaxIter", "Hessian", "robust", "TolFun", "TolGstep", "TolGstepRel", "verbosity", "SaveFiles"],
    3 => ["MaxIter", "MaxFunEvals", "TolFun", "TolX", "Display", "FinDiffType", "AutoScaling", "TypicalX", "FunValCheck"],
    6 => ["NumberOfMh", "ncov-mh", "nscale-mh", "nclimb-mh", "InitialCovarianceMatrix", "AcceptanceRateTarget"],
    7 => ["MaxIter", "MaxFunEvals", "TolFun", "TolX", "Display"],
    8 => ["MaxIter", "TolFun", "TolX", "MaxFunEvals", "MaxFunEvalFactor", "InitialSimplexSize", "verbosity"],
    9 => ["MaxIter", "TolFun", "TolX", "MaxFunEvals", "verbosity", "SaveFiles"],
    2 => ["neps", "rt", "MaxIter", "TolFun", "verbosity", "initial_temperature", "ns", "nt", "step_length_c", "initial_step_length"],
    10 => ["MaxIter", "TolFun", "TolX", "EndTemperature", "MaxFunEvals", "verbosity"],
    101 => ["TolX", "TolFun", "MaxIter", "verbosity", "SpaceDilation", "LBGradientStep"])

"""
Why an objective that solves `m` cannot be evaluated by several threads at once with the serial results (it carries state from one
evaluation to the next, or runs code that is not known to be reentrant); empty when it can.
"""
function model_parallel_objections(m::Model)
    r = String[]
    is_discretionary(m) && push!(r, "discretionary_policy (the solution carries its Hold matrix from one evaluation to the next)")
    is_ramsey(m) && push!(r, "a Ramsey planner model")
    isdefined(m.fns.mod, :_EXT) && push!(r, "external functions")
    ssm_pure = m.steady_state_model === nothing ||
        _ssm_same(m, m.params, zeros(m.n_exo))
    (m.steady_state_fn !== nothing || m.steady_state_file !== nothing || !ssm_pure || !isempty(m.matlab_functions)) &&
        push!(r, "steady-state or MATLAB function code that is not known to be reentrant")
    !isempty(m.occbin_constraints) && push!(r, "OccBin (the regime guess carries over)")
    r
end

"The same for the objective of an estimation (`optim=('UseParallel', true)` with fmincon): also the options that make it stateful."
function parallel_objections(est)
    r = model_parallel_objections(est.model)
    _est_flag(get(est.options, "lyapunov_fp", false)) && push!(r, "lyapunov=fixed_point (the warm start carries the last solution)")
    est.prior_restrictions !== nothing && push!(r, "prior restrictions (the user's routine)")
    o = get(est.options, "order", 1)
    (o isa Real ? o != 1 : false) && push!(r, "order > 1 (nonlinear filters draw random numbers)")
    r
end

"""
The `gather` function for fmincon's finite-difference gradient (`UseParallel = true`) or `nothing` to stay serial, with the once-per-run warning
that says why. `worker(k)` makes the objective of thread `k` (`k == 1`: the caller's own).
"""
function _fmincon_gather(m::Model, why::Vector{String}, worker, x::Vector{Float64}; gradient_analytic::Bool=false)
    if gradient_analytic
        warn_once(m, "optim UseParallel=true: the gradient is analytic (analytic_derivation), there are no finite-difference points to evaluate in parallel; nothing is run in parallel")
        return nothing
    end
    if !isempty(why)
        warn_once(m, "optim UseParallel=true: the objective is evaluated serially, because it $(join(why, "; ")); the results are the serial ones")
        return nothing
    end
    if Threads.nthreads() < 2
        warn_once(m, "optim UseParallel=true: Julia was started with one thread, so the finite-difference points are evaluated serially (start Julia with -t N or JULIA_NUM_THREADS=N); the results are the same")
        return nothing
    end
    fd_parallel_gather(worker, x)
end

"csminwel's `InitialInverseHessian`: a MATLAB expression (dynare_minimize_objective.m evaluates it) or nothing."
function _initial_inverse_hessian(opt, n::Int)
    haskey(opt, "InitialInverseHessian") || return nothing
    v = opt["InitialInverseHessian"]
    v isa Real && (v = string(v))
    H = try
        Matrix{Float64}(farr(mrun("H0__ = $v;")["H0__"]))
    catch e
        e isa InterruptException && rethrow()
        throw(EstimationError("optim: InitialInverseHessian = $v cannot be evaluated ($(sprint(showerror, e)))"))
    end
    size(H) == (n, n) || throw(EstimationError("optim: InitialInverseHessian is $(size(H, 1))x$(size(H, 2)), the model estimates $n parameters"))
    H
end

function _parse_optim_opt(s)
    out = Dict{String,Any}()
    s = strip(String(s))
    isempty(s) && return out
    # a comma inside quotes or brackets belongs to the value ('InitialInverseHessian', '[1e-4,0;0,1e-4]')
    parts = String[]; buf = IOBuffer(); depth = 0; quoted = false
    for c in s
        c == '\'' && (quoted = !quoted)
        !quoted && c in "([{" && (depth += 1)
        !quoted && c in ")]}" && (depth -= 1)
        c == ',' && depth == 0 && !quoted ? push!(parts, strip(String(take!(buf)))) : print(buf, c)
    end
    push!(parts, strip(String(take!(buf))))
    length(parts) % 2 == 0 || throw(EstimationError("optim: cannot parse $(repr(s))"))
    for i in 1:2:length(parts)
        key = strip(parts[i], ['\'', '"'])
        val = strip(parts[i+1], ['\'', '"'])
        occursin(r"^[-+]?(\d+\.?\d*|\.\d+)[dD][-+]?\d+$", val) && (val = replace(val, r"[dD]" => "e"))          # 1D-6
        out[key] = something(tryparse(Float64, val), val)
    end
    out
end

"The slope of the log posterior above which an optimiser's end point is not called a mode: its change per prior standard deviation of one parameter."
const MODE_SLOPE_LIMIT = 5.0            # converged runs of Dynare's tests end at 0.1 to 0.3, runs cut short after 9 iterations at 5 to 40

"""
The largest `|gradient|` in units of the parameters' prior standard deviations (of the parameter's size without a prior), and the parameter it
belongs to. A parameter at one of its bounds whose slope points out of the bounds does not count.
"""
function _steepest(est, x, g)
    best, at = 0.0, 1
    (g isa AbstractVector && length(g) == length(x)) || return best, at
    for i in eachindex(x)
        sd = i <= length(est.prior.p2) ? est.prior.p2[i] : NaN
        scale = isfinite(sd) && sd > 0 ? sd : max(abs(x[i]), 0.1)
        near = 1e-3 * scale
        (g[i] > 0 && x[i] - est.lb[i] < near) && continue                 # the objective is minus the log posterior: it falls towards the bound
        (g[i] < 0 && est.ub[i] - x[i] < near) && continue
        s = abs(g[i]) * scale
        s > best && ((best, at) = (s, i))
    end
    best, at
end

"""
    posterior_mode(est; x0=est.x0, compute_hessian=true, rng) -> ModeResult

Maximise the log posterior (the log likelihood for ML) from `x0` (default the initial values of the `estimated_params`
block, else the prior means) with Dynare's optimiser `mode_compute`, then the Hessian by `hessian.m` and its inverse and the
Laplace approximation as `dynare_estimation_1.m`. `mode_compute=0` only evaluates the posterior at `x0`.

- 4: `csminwel` (numerical gradient, BFGS, the penalty objective of `penalty_objective_function.m`, `csminwel.tolerance.f`
  1e-7, `gradient_epsilon` 1e-6, initial inverse Hessian 1e-4 I);
- 5 (Dynare's default): `newrat` (src/optimizers.jl), Dynare's iterates;
- 1: the optim package's `fmincon` with Algorithm active-set (Octave's `sqp` / `__qp__`, src/fmincon_octave.jl), or with analytic_derivation its default
  backend lm_feasible (src/analytic_derivation.jl);
- 3: Octave's `fminunc` (src/fminunc_octave.jl; Dynare's options MaxFunEvals 100000, TolFun 1e-8, TolX 1e-6);
- 7: Octave's `fminsearch` (src/fminsearch_octave.jl; Dynare's options MaxIter 6000, MaxFunEvals 1e6, TolFun 1e-8, TolX 1e-6);
- 8: Dynare's `simplex_optimization_routine`;
- 9: Dynare's `cmaes.m` (src/cmaes_dynare.jl; random: `rng`, with an `OctaveRNG` seeded as Dynare's it replays Dynare's run under Octave).
- 2 (simulated annealing), 6 (`gmhmaxlik`), 10 (`simpsa`), 101 (`solvopt`): Dynare's own routines.
Other values (12, 13, 102: MATLAB toolboxes) raise an `EstimationError`.
Optimisers that draw random numbers (4 after a rejected step, 2, 6, 9, 10) use `rng`, by default a generator with a fixed seed, so
that two calls give the same answer. With optimiser 4 `success` is false, with a warning, where the search stopped on a steep slope.
`maxiter`, `tol` and `epsilon` override the optimiser's `MaxIter`, `TolFun` and gradient step.
"""
function posterior_mode(est::Estimation; x0=est.x0, compute_hessian=nothing, mode_compute=est.options["mode_compute"],
                        rng=Random.Xoshiro(DEFAULT_SEED), maxiter=nothing, tol=nothing, epsilon=nothing, gradient_method=2,
                        replicate_dynare_bugs::Bool=false)
    _periodic_reporting(est, "mode search", replicate_dynare_bugs, r -> r.x) do
        _posterior_mode(est, x0, compute_hessian, mode_compute, rng, maxiter, tol, epsilon, gradient_method, replicate_dynare_bugs)
    end
end
function _posterior_mode(est::Estimation, @nospecialize(x0), @nospecialize(compute_hessian), @nospecialize(mode_compute), @nospecialize(rng), @nospecialize(maxiter),
                         @nospecialize(tol), @nospecialize(epsilon), @nospecialize(gradient_method), replicate_dynare_bugs::Bool)
    x = Float64.(x0)
    # No evaluation may be made that Dynare does not make (under discretion each one moves discretionary_policy_1.m's persistent Hold,
    # under a particle filter it draws random numbers, and every other one costs a likelihood): initial_estimation_checks.m has just
    # evaluated the objective at these values (one evaluation, dynare_estimation_1.m line 164), and the optimiser evaluates its own
    # start. The check's own verdict stands: Dynare stops on a failed evaluation there unless noprint (print_info), in which case the
    # optimiser starts from the penalty. Called without a check at the same point (the API), the objective is evaluated here once.
    chk = get(est.model.cache, :initial_check, nothing)
    if chk === nothing || chk[1] != x
        ok_ = _dsge_likelihood(est, x)
        ok_[2] == 0 || throw(EstimationError("the log posterior is not finite at the initial values: $(est.last_info)"))
    end
    compute_hessian = compute_hessian === nothing ? est.options["cova_compute"] != 0 : compute_hessian
    user_opt = _parse_optim_opt(est.options["optim_opt"])
    # additional_optimizer_steps (dynare_estimation_1.m): further optimisers from the previous optimiser's end point, same options_.optim_opt
    steps = Int[]
    let v = get(est.options, "additional_optimizer_steps", nothing)
        v === nothing || (steps = Int.(round.(Float64.(v isa Real ? [v] : vec(collect(v))))))
    end
    stages = mode_compute == 0 ? Int[mode_compute] : vcat(mode_compute, steps)
    # analytic_derivation (dynare_estimation.m sets it for every mode_compute > 0): the optimisers that take a gradient use the
    # analytic score (src/analytic_derivation.jl); the others call dsge_likelihood with one output, which switches it off
    analytic = _est_flag(get(est.options, "analytic_derivation", false))
    analytic && _ad_check_options(est)
    stage_info = NamedTuple[]
    nr_state = nothing
    gm_hessian = nothing
    hh_stage = get(est.options, "initial_hessian", nothing)           # dynare_estimation_1.m's hh
    nfev = 0; iters = 0; msg = "mode_compute=0: no optimisation"; success = true
    for (stage_k, mode_compute) in enumerate(stages)
        t_stage = time()
        stage_exit = NaN
        allowed = mode_compute == -1 ? String[] : get(_OPTIM_KEYS, mode_compute, nothing)
        allowed === nothing && throw(EstimationError("mode_compute=$mode_compute is not implemented (0, 1 fmincon, 2 annealing, 3 fminunc, 4 csminwel, 5 newrat, 6 gmhmaxlik, 7 fminsearch, 8 simplex, 9 cmaes, 10 simpsa, 101 solvopt are)"))
        opt = merge(line_optim(est.model, mode_compute; analytic=analytic), user_opt)     # the optim option wins
        if mode_compute != 1
            try
                refuse_useparallel(user_opt, mode_compute == -1 ? "a user optimiser (mode_compute=-1)" : "mode_compute=$mode_compute")
            catch err
                err isa FminconError ? throw(EstimationError(err.msg)) : rethrow()
            end
        end
        for k in (mode_compute == -1 ? () : keys(user_opt))
            # dynare_minimize_objective.m: an option the optimiser does not read (e.g. NumgradAlgorithm with newrat) only draws a warning
            k in allowed || @warn "optim option $k is not used by mode_compute=$mode_compute (Dynare warns 'Unknown option' and goes on; used: $(join(allowed, ", ")))"
        end
        if mode_compute == -1
            fcn = th -> (r = _dsge_likelihood(est, th); (r[1], r[2], r[3]))
            call = matlab_function_caller(est.model.mod_dir)
            outs = call(est.options["mode_compute_fun"], Any[JuliaObjective(fcn), ret(reshape(Float64.(x), :, 1))], 4)
            xh = vec(Float64.(farr(outs[1])))
            length(xh) == length(x) || throw(EstimationError("$(est.options["mode_compute_fun"]) returned $(length(xh)) parameters, expected $(length(x))"))
            x = xh
            ef = length(outs) >= 3 && !isempty(farr(outs[3])) ? Float64(scalar(outs[3])) : 0.0
            success = ef in (0.0, 1.0, 3.0, 6.0, 7.0)
            if length(outs) >= 4 && outs[4] isa MStruct
                haskey(outs[4], "iterations") && (iters = Int(scalar(outs[4]["iterations"])))
                haskey(outs[4], "funcCount") && (nfev = Int(scalar(outs[4]["funcCount"])))
                msg = haskey(outs[4], "message") ? string(outs[4]["message"]) : "user optimiser"
            end
        elseif mode_compute == 1
            # Dynare under Octave (dynare_minimize_objective.m, case 1): the optim package's fmincon with optimset('display','iter',
            # 'MaxFunEvals',100000,'TolFun',1e-8,'TolX',1e-6,'Algorithm','active-set') = the octave_sqp backend (Octave's sqp / __qp__ and
            # __dfdp__'s finite differences: src/fmincon_octave.jl). With analytic_derivation the options are replaced by
            # optimset('GradObj','on','TolX',1e-7), so the default backend lm_feasible runs with the analytic gradient (src/analytic_derivation.jl);
            # the user's optim_opt are merged in either way (Algorithm 'active-set' then selects octave_sqp with the analytic gradient)
            fm_opts = analytic ? Dict{String,Any}("GradObj" => "on", "TolX" => 1e-7) :
                Dict{String,Any}("Display" => "iter", "MaxFunEvals" => 100000, "TolFun" => 1e-8, "TolX" => 1e-6, "Algorithm" => "active-set")
            for (k, v) in opt
                fm_opts[k] = v
            end
            fm_algo = lowercase(string(get(fm_opts, "Algorithm", "lm_feasible")))
            fcn = th -> _dsge_likelihood(est, th)[1]
            if fm_algo == "active-set"
                gfcn = analytic ? (th -> objective_score(est, th)[4]) : nothing
                gather = nothing
                if optim_useparallel(fm_opts)
                    gather = _fmincon_gather(est.model, parallel_objections(est),
                        k -> k == 1 ? fcn : (e2 = deepcopy(est); th -> _dsge_likelihood(e2, th)[1]), x; gradient_analytic=analytic)
                end
                xh, fh, cvg, outp = try
                    fmincon_octave(fcn, x, est.lb, est.ub; options=fm_opts, grad=gfcn, gather=gather)
                catch err
                    err isa FminconError ? throw(EstimationError(err.msg)) : rethrow()
                end
                x = xh
                iters = outp.niter; nfev = outp.nobjf
                success = cvg > 0
                stage_exit = Float64(cvg)
                msg = "fmincon (octave_sqp): cvg $cvg"
            else
                optim_useparallel(fm_opts) && warn_once(est.model, "optim UseParallel=true: the gradient is analytic (analytic_derivation), there are no finite-difference points to evaluate in parallel; nothing is run in parallel")
                analytic || throw(EstimationError("mode_compute=1 with Algorithm '$fm_algo': only 'active-set' (octave_sqp) and, with analytic_derivation, the default lm_feasible backend are supported"))
                for k in keys(fm_opts)
                    k in ("MaxIter", "TolFun", "TolX", "Display", "GradObj", "Algorithm", "UseParallel") || throw(EstimationError("mode_compute=1: optim option $k is not supported by JDyn's fmincon (lm_feasible) port"))
                end
                gfcn = th -> objective_score(est, th)[4]
                xh, fh, cvg, it_, nobjf_ = fmincon_lm_feasible(fcn, gfcn, x, est.lb, est.ub; ftol=Float64(get(fm_opts, "TolFun", 1e-6)),
                    maxiter=get(fm_opts, "MaxIter", nothing))
                x = xh
                iters = it_; nfev = nobjf_
                success = cvg > 0
                stage_exit = Float64(cvg)
                msg = "fmincon (lm_feasible): cvg $cvg"
            end
        elseif mode_compute == 4
            fcn = th -> (r = _dsge_likelihood(est, th); (r[1], r[2], r[3]))
            # analytic_derivation: csminwel1(..., analytic_grad = 1, ...): the gradient is dsge_likelihood's DLIK (src/analytic_derivation.jl)
            gfcn = analytic ? (th -> (r = objective_score(est, th); (r[1], r[2], r[3], r[4]))) : nothing
            fh, xh, gh, _, iters, nfev, retcode, msg = csminwel(fcn, x; H0=_initial_inverse_hessian(opt, length(x)), crit=Float64(something(tol, get(opt, "TolFun", 1e-7))),
                nit=Int(something(maxiter, get(opt, "MaxIter", 1000))), method=Int(get(opt, "NumgradAlgorithm", get(est.options, "gradient_method", gradient_method))),
                epsilon=Float64(something(epsilon, get(opt, "NumgradEpsilon", get(est.options, "gradient_epsilon", 1e-6)))), rng=rng, gradfcn=gfcn,
                replicate_dynare_bugs=replicate_dynare_bugs)
            xh === nothing && throw(EstimationError("csminwel: bad initial parameter"))
            x = xh
            success = retcode in (0, 1, 3, 6, 7)
            slope, at = _steepest(est, x, gh)
            if success && slope > MODE_SLOPE_LIMIT
                success = false
                msg = "stopped on a steep slope ($msg)"
                @warn "posterior_mode: the optimiser (mode_compute=4) stopped at a log posterior of $(round(-fh; digits=2)) although the slope is still steep: " *
                      "moving $(est.names[at]) by one prior standard deviation would change it by about $(round(slope; sigdigits=2)). This is probably not " *
                      "the mode. Dynare's optimiser stops in the same way, without a warning. Start again from this point or from other values, or use another mode_compute."
            end
        elseif mode_compute == 3
            # Dynare's case 3 under Octave: Octave's fminunc with optimset('MaxFunEvals',100000,'TolFun',1e-8,'TolX',1e-6) (src/fminunc_octave.jl)
            fcn = th -> _dsge_likelihood(est, th)[1]
            # analytic_derivation: optimset(optim_options, 'GradObj', 'on') with analytic_gradient_wrapper (fval, DLIK')
            gfcn = analytic ? (th -> (r = objective_score(est, th); (r[1], r[4]))) : nothing
            xh, _, info, out = fminunc_octave(fcn, x; maxiter=something(maxiter, get(opt, "MaxIter", 400)), maxfev=get(opt, "MaxFunEvals", 100000),
                tolx=Float64(get(opt, "TolX", 1e-6)), tolf=Float64(something(tol, get(opt, "TolFun", 1e-8))),
                central=lowercase(string(get(opt, "FinDiffType", "forward"))) == "central",
                autoscale=lowercase(string(get(opt, "AutoScaling", "off"))) == "on", gradfcn=gfcn)
            x = xh
            iters, nfev = out[1], out[3]
            success = info in (1, 2, 3)
            msg = Dict(1 => "gradient small", 2 => "step size small", 3 => "function change small", 0 => "iteration or function-evaluation limit reached",
                       -3 => "trust region radius excessively small")[info]
            msg = "fminunc: " * msg
        elseif mode_compute == 5
            # analytic_derivation: newratflag 0 (analytic Hessian), crit = options_.newrat.tolerance.f_analytic, the optim 'Hessian' refused
            newratflag = analytic ? 0 : Int(get(opt, "Hessian", 1))
            (analytic && haskey(opt, "Hessian") && opt["Hessian"] != 0) &&
                throw(EstimationError("newrat: analytic_derivation is incompatible with numerical Hessian. Using analytic Hessian"))
            newratflag in (0, 1, 2) || throw(EstimationError("newrat: optim 'Hessian' must be 0, 1 or 2"))
            # dsge_likelihood's fourth output: [-log prior; minus the log-likelihood contribution of each period]
            # (mom.objective_function has none: its fourth output is empty)
            # nor have the objectives other than dsge_likelihood (DLIK = [])
            none = haskey(est.options, "mom") || _other_objective(est)
            fcn = th -> (r = _dsge_likelihood(est, th; with_lik=:opg); (r[1], r[2], r[3], r[2] == 0 && !none ? vcat(-r[5], r[6]) : Float64[]))
            sfcn = analytic ? (th -> objective_score(est, th; hessian="opg")) : nothing
            xh, hh_nr, _, fval_nr, _, iters, nfev, exitflag, msg, hi_nr = newrat(fcn, x, est.lb, est.ub; scorefcn=sfcn,
                ftol=Float64(something(tol, get(opt, "TolFun", analytic ? 1e-7 : 1e-5))),
                nit=Int(something(maxiter, get(opt, "MaxIter", 1000))), htol=Float64(get(opt, "TolGstep", NaN)),
                htol_rel=Float64(get(opt, "TolGstepRel", NaN)), robust=get(opt, "robust", 0) in (1, 1.0, true, "true"),
                gradient_epsilon=Float64(something(epsilon, get(est.options, "gradient_epsilon", 1e-6))))
            exitflag == -2 && throw(EstimationError("newrat: bad initial parameter"))
            x = xh
            nr_state = (flag=newratflag, hh=hh_nr, fval=fval_nr, hi=hi_nr, fcn=fcn)
            success = exitflag in (1, -1)
            haskey(est.options, "mom") && (est.options["optimizer_hessian"] = hh_nr)
        elseif mode_compute == 6
            # dynare_minimize_objective.m case 6: gmhmaxlik.m (src/gmhmaxlik.jl) on dsge_likelihood's fval with options_.gmhmaxlik, the mh_jscale and
            # the prior standard deviations; it returns the inverse of the posterior covariance it estimated (no Hessian is computed afterwards)
            gopts = Dict{String,Any}(GMHMAXLIK_DEFAULTS)
            _est_flag(get(est.options, "silent_optimizer", false)) && (gopts["silent"] = true)
            optkv = Dict{String,Any}(k => (v isa AbstractString ? strip(String(v), ['\'', '"']) : v) for (k, v) in opt)
            jsc = est.options["mh_jscale"] === nothing ? 2.38 / sqrt(length(x)) : Float64(est.options["mh_jscale"])
            fcn = th -> _dsge_likelihood(est, th)[1]
            # (from the Hessian of the stage before, or of the mode file; mom.run hands its own on)
            xh, hh6, scale6, fval6, nfev = gmhmaxlik(fcn, Vector{Float64}(x), hh_stage, jsc, hcat(est.lb, est.ub), Vector{Float64}(est.prior.p2), gopts, optkv, rng; replicate_dynare_bugs=replicate_dynare_bugs)
            x = xh
            est.options["mh_jscale"] = scale6
            gm_hessian = hh6
            haskey(est.options, "mom") && (est.options["optimizer_hessian"] = hh6)
            iters = 0
            success = true
            msg = "Optimization successful."
        elseif mode_compute == 7
            # Dynare under Octave: Octave's fminsearch (src/fminsearch_octave.jl) with optimset('MaxFunEvals',1000000,'MaxIter',6000,'TolFun',1e-8,'TolX',1e-6)
            fcn = th -> _dsge_likelihood(est, th)[1]
            xh, _, exitflag, info = fminsearch_octave(fcn, x; max_iter=Int(something(maxiter, get(opt, "MaxIter", 6000))),
                max_fun_evals=Int(get(opt, "MaxFunEvals", 1_000_000)), tol_x=Float64(get(opt, "TolX", 1e-6)),
                tol_f=Float64(something(tol, get(opt, "TolFun", 1e-8))))
            x = xh
            iters, nfev = info.iterations, info.funcCount
            success = exitflag == 1
            msg = "fminsearch: " * strip(info.message)
        elseif mode_compute == 8
            fcn = th -> (r = _dsge_likelihood(est, th); (r[1], r[2] == 0))
            mf = get(opt, "MaxFunEvals", nothing)
            xh, _, exitflag, iters, nfev, msg = simplex_optimization(fcn, x; maxiter=Int(something(maxiter, get(opt, "MaxIter", 10000))),
                tolx=Float64(get(opt, "TolX", 1e-4)), tolf=Float64(something(tol, get(opt, "TolFun", 1e-4))),
                maxfcall=mf === nothing ? nothing : Int(mf), maxfcallfactor=Float64(get(opt, "MaxFunEvalFactor", 500)),
                delta_factor=Float64(get(opt, "InitialSimplexSize", 0.05)))
            x = xh
            success = exitflag == 1
        elseif mode_compute == 2
            # simulated annealing (src/sa_dynare.jl) on dsge_likelihood's fval, bounds made finite with options_.huge_number
            huge = Float64(get(est.options, "huge_number", 1e7))
            sa = Dict{String,Any}(k => get(opt, k, v) for (k, v) in SAOPT_DYNARE_DEFAULTS)
            n_ = length(x)
            sa["initial_step_length"] = fill(Float64(sa["initial_step_length"]), n_)
            sa["step_length_c"] = fill(Float64(sa["step_length_c"]), n_)
            fcn = th -> _dsge_likelihood(est, th)[1]
            lbf = [isinf(v) ? -huge : v for v in est.lb]; ubf = [isinf(v) ? huge : v for v in est.ub]
            xh, _, exitflag_, n_acc, n_tot, n_oob, _, _, msg = simulated_annealing(fcn, x, sa, lbf, ubf; rng=rng)
            x = xh
            iters = nfev = n_tot
            success = exitflag_ == 0
            stage_exit = Float64(exitflag_)
        elseif mode_compute == 10
            # simpsa (src/sa_dynare.jl) on dsge_likelihood's fval; bounds made finite with options_.huge_number
            huge = Float64(get(est.options, "huge_number", 1e7))
            so = Dict{String,Any}(k => v for (k, v) in SIMPSA_DEFAULTS)
            haskey(opt, "MaxIter") && (so["MAX_ITER_TOTAL"] = opt["MaxIter"])
            haskey(opt, "TolFun") && (so["TOLFUN"] = opt["TolFun"])
            if haskey(opt, "TolX")
                opt["TolX"] < 0 ? (so["TOLX"] = 1e-6) : (so["TOLX"] = opt["TolX"])      # a negative TolX removes the field: simpsa's own default 1e-6
            end
            haskey(opt, "EndTemperature") && (so["TEMP_END"] = opt["EndTemperature"])
            haskey(opt, "MaxFunEvals") && (so["MAX_FUN_EVALS"] = opt["MaxFunEvals"])
            for k in _SIMPSA_LINE_FIELDS                                   # options_.simpsa.<k> = ... of a MATLAB line (no optim key sets them)
                haskey(opt, k) && (so[k] = opt[k])
            end
            fcn = th -> _dsge_likelihood(est, th)[1]
            lbf = [isinf(v) ? -huge : v for v in est.lb]; ubf = [isinf(v) ? huge : v for v in est.ub]
            xh, _, exitflag_, out_ = simpsa(fcn, x, lbf, ubf, so; rng=rng, replicate_dynare_bugs=replicate_dynare_bugs)
            x = xh
            iters = out_.nITERATIONS; nfev = out_.nFUN_EVALS; msg = out_.MESSAGE
            success = exitflag_ > 0
            stage_exit = Float64(exitflag_)
        elseif mode_compute == 101
            # solvopt (src/solvopt_dynare.jl): Dynare's options_.solveopt (minimizer), difference-approximated gradients
            fcn = th -> _dsge_likelihood(est, th)[1]
            if length(x) == 1 && dynare_bug("solvopt-one-parameter", _model_replicate_bugs(est.model))
                # solvopt.m: disp(errmes); disp(error2); exitflag=-2; return -- before f is set, so the caller stops
                println("SolvOpt error:"); println("Argument X has to be a row or column vector of dimension > 1.")
                throw(EstimationError("'f' undefined near line 1, column 13"))
            end
            # analytic_derivation: solvopt(x, analytic_gradient_wrapper, 1, ...) (exact gradients; n_grad_evals - 1 in funcCount)
            gfcn = analytic ? (th -> (r = objective_score(est, th); (r[1], r[4]))) : nothing
            xh, fh, exitflag_, nf_, ng_, it_, msg = solvopt(fcn, x; minimizer_indicator=-1.0, TolX=get(opt, "TolX", 1e-6), TolFun=get(opt, "TolFun", 1e-6),
                MaxIter=get(opt, "MaxIter", 15000), SpaceDilation=get(opt, "SpaceDilation", 2.5), LBGradientStep=get(opt, "LBGradientStep", 1e-11),
                verbosity=-1, gradfcn=gfcn)
            analytic && (ng_ -= 1)
            x = xh
            iters = it_; nfev = nf_ + ng_
            success = exitflag_ > 0
            stage_exit = exitflag_ > 0 ? 1.0 : Float64(exitflag_)
        elseif mode_compute == 9
            fcn = th -> _dsge_likelihood(est, th)[1]
            xh, _, iters, nfev, msg, success = cmaes(fcn, x, est.lb, est.ub; rng=rng, maxiter=maxiter === nothing ? get(opt, "MaxIter", nothing) : maxiter,
                tolfun=Float64(something(tol, get(opt, "TolFun", 1e-7))), tolx=Float64(get(opt, "TolX", 1e-7)),
                maxfunevals=get(opt, "MaxFunEvals", nothing))
            x = xh
        end
        push!(stage_info, (mode_compute=mode_compute, runtime=time() - t_stage, iterations=iters, nfev=nfev, message=msg, success=success, exitflag=stage_exit))
        # dynare_estimation_1.m computes the Hessian after EVERY optimiser (cova_compute = 1) and only the last one is kept, but the
        # evaluations are made (under discretion they move discretionary_policy_1.m's persistent Hold, with a particle filter they draw
        # random numbers). Reproduced, result discarded, for the numerical-Hessian branch: not mode 6, not newrat with its own outer-product
        # Hessians, not analytic_derivation (whose Hessian comes from dsge_likelihood).
        # mode_compute=6 starts from the Hessian of the stage before it.
        if stage_k < length(stages) && mode_compute != 0 && compute_hessian && mode_compute != 6 &&
           (stages[stage_k+1] == 6 || (!analytic && (mode_compute != 5 || (nr_state !== nothing && nr_state.flag == 1))))
            hh_stage = _given_hessian(est, x, mode_compute, analytic, nr_state)
            hh_stage === nothing && (hh_stage = _numerical_mode_hessian(est, x))
        elseif mode_compute == 6
            hh_stage = gm_hessian
        elseif stage_k < length(stages) && stages[stage_k+1] == 6 && !compute_hessian
            # cova_compute=0: Dynare hands on what the optimiser itself returned
            mode_compute in (-1, 1, 3, 4) && throw(EstimationError("additional_optimizer_steps: mode_compute=6 after mode_compute=$mode_compute with cova_compute=0 (gmhmaxlik would start from that optimiser's own Hessian) is not supported; use cova_compute=1"))
            hh_stage = mode_compute == 5 && nr_state !== nothing && nr_state.hh !== nothing ? Matrix{Float64}(nr_state.hh) : nothing
        else
            hh_stage = nothing
        end
    end
    dev = get(est.model.cache, :disc_evals_est, nothing) === objectid(est) ? get(est.model.cache, :disc_evals, nothing) : nothing
    lp_mode = (dev !== nothing && haskey(dev, Float64.(x))) ? -dev[Float64.(x)] : log_posterior(est, x)
    out = ModeResult(copy(x), est.names, lp_mode, nothing, nothing, NaN, success, msg, nfev, iters)
    out.stages = stage_info
    if mode_compute != 0 && compute_hessian
        hh_given = _given_hessian(est, x, last(stages), analytic, nr_state)
        last(stages) == 6 && gm_hessian !== nothing && (hh_given = gm_hessian)       # gmhmaxlik always computes the covariance matrix
        add_hessian!(est, out; hh=hh_given)
    end
    out
end

"""
Whether Dynare's objective function is another one than `dsge_likelihood` (`dsge_conditional_likelihood_1`, `dsge_var_likelihood`,
`non_linear_dsge_likelihood`, `occbin.IVF_posterior`): these return no contributions of the periods and take no analytic derivatives.
"""
function _other_objective(est::Estimation)
    o = est.options
    oc = occbin_options(est)
    _est_flag(get(o, "conditional_likelihood", false)) || dsge_var_active(est) || haskey(o, "nl") ||
        (oc !== nothing && _est_flag(oc["likelihood.inversion_filter"]))
end

"""
The Hessian at the end of an optimiser stage where dynare_estimation_1.m does not take the numerical one: the analytic Hessian, or that of newrat
(`nr`: what the stage left); `nothing` where it does.
"""
function _given_hessian(est::Estimation, x, stage_mode, analytic::Bool, nr_state)
    hh_given = nothing
    if analytic
        # dynare_estimation_1.m: with analytic_derivation the Hessian at the mode is dsge_likelihood's analytic_Hessian = 'full'
        hh_given = analytic_hessian_full(est, x)
    elseif stage_mode == 5 && nr_state !== nothing && nr_state.flag != 1 && !_other_objective(est)
        # dynare_estimation_1.m, newrat with optim('Hessian', 0 or 2): the Hessian from mr_hessian.m run with the univariate filter
        # (kalman_algo 2, or 4 with lik_init=3), unless that filter was already in use and the flag is 0 (then the optimiser's outer product)
        ka0 = est.options["kalman_algo"]
        do_it = true
        if !(ka0 in (2, 4))
            est.options["kalman_algo"] = est.options["lik_init"] == 3 ? 4 : 2
        elseif nr_state.flag == 0
            do_it = false
            hh_given = Matrix{Float64}(nr_state.hh)
        end
        if do_it
            try
                crit = get(line_optim(est.model, 5), "TolFun", 1e-5)        # options_.newrat.tolerance.f, whatever optim says
                hi = _HessInfo(copy(nr_state.hi.h1), nr_state.hi.htol, nr_state.hi.htol_rel, nr_state.hi.robust)
                pr_std = est.prior.p2
                hm, = _mr_hessian(nr_state.fcn, x, nr_state.fval, nr_state.flag > 0 ? 1 : 0, crit, hi, est.lb, est.ub; prior_std=pr_std)
                hh_given = reshape(hm, length(x), length(x))
            finally
                est.options["kalman_algo"] = ka0
            end
        end
    end
    hh_given
end

"hessian.m at the mode, with the penalised objective when `use_penalized_objective_for_hessian` is set (`fval`: the objective at `x`)."
function _numerical_mode_hessian(est::Estimation, x, fval=nothing)
    _mode_hessian_init_states_bug(est)
    _est_flag(_unwrap1(get(est.options, "hessian.use_penalized_objective", false))) || return hessian(est, x)
    _penalized_hessian(est, x, fval === nothing ? -log_posterior(est, x) : fval)
end

"The objective Dynare passes to a user-defined optimiser (`mode_compute` = a function name): `f(x) -> (fval, info, penalty)`."
struct JuliaObjective
    f::Function
end

# csminwel1.m as the MATLAB-level call of a user optimiser wrapper (tests/optimizers/optimizer_function_wrapper.m):
# [fval, x, grad, hessian, itct, fcount, retcode, message] = csminwel1(objective, x0, H0, grad, crit, nit, numgrad, epsilon, verbose, save_files, ...)
BUILTINS["csminwel1"] = function (I, a, nout)
    length(a) >= 10 || merr("csminwel1: not enough input arguments")
    obj = a[1]
    obj isa JuliaObjective || throw(Unsupported("csminwel1 on an objective other than the estimation objective", "feature"))
    isempty(farr(a[4])) || throw(Unsupported("csminwel1 with an analytic gradient (the user optimiser passes one)", "feature"))
    x0 = vec(Float64.(farr(a[2])))
    H0 = Matrix{Float64}(farr(a[3]))
    fh, xh, gh, H, itct, fcount, retcode, msg = csminwel(obj.f, x0; H0=H0, crit=Float64(scalar(a[5])), nit=Int(scalar(a[6])),
        method=Int(scalar(a[7])), epsilon=Float64(scalar(a[8])))
    xh === nothing && return Any[ret(Float64(NaN)), ret(reshape(x0, :, 1)), ret(zeros(length(x0), 1)), ret(H0), 0.0, Float64(fcount), Float64(retcode), msg]
    Any[ret(fh), ret(reshape(xh, :, 1)), ret(reshape(gh === nothing ? zeros(length(xh)) : gh, :, 1)), ret(H), Float64(itct), Float64(fcount), Float64(retcode), msg]
end

"""
dynare_estimation_1.m reshapes the numerical Hessian at the mode with nx = nvx+nvn+ncx+ncn+nsx+np, which leaves out the estimated initial states
(estim_params_.nendoinit): with estimate_initial_states_endogenous_prior Octave stops there.
"""
function _mode_hessian_init_states_bug(est::Estimation)
    isempty(est.groups.i) && return
    if dynare_bug("mode-hessian-init-states", _model_replicate_bugs(est.model))
        n = length(est.x0); nx = n - length(est.groups.i)
        throw(EstimationError("reshape: can't reshape 1x$(n * n) array to $(nx)x$(nx) array (dynare_estimation_1.m: the Hessian at the mode with estimated initial states)"))
    end
end

"Hessian, its inverse and the Laplace approximation at `mode.x`."
function add_hessian!(est::Estimation, mode::ModeResult; hh=nothing)
    if hh === nothing
        hh = _numerical_mode_hessian(est, mode.x, -mode.log_posterior)
    end
    mode.hessian = hh
    _set_inv_hessian!(mode, hh)
    mode.inv_hessian !== nothing && is_bayesian(est.prior) && (mode.laplace = laplace(est, mode.x, mode.inv_hessian))   # dynare_estimation_1.m evaluates the likelihood once more here
    mode
end

# ------------------------------------------------------------------ Metropolis-Hastings
"""
    metropolis_hastings(log_post, x0, logpost0, chol_upper, lb, ub, innovations, uniforms) -> (draws, logpost, accepted)

One random-walk Metropolis-Hastings chain driven by given random numbers (`posterior_sampler_iteration.m`): the proposal is
`last + innovations[i,:]' * chol_upper` (the upper Cholesky factor of the scaled proposal covariance); it is evaluated only if it lies strictly
inside the bounds and accepted if its log posterior is finite and `log(u) < log_post(proposal) - log_post(last)`. A failure
of `log_post` rejects the proposal, as Dynare's `try ... catch`. `uniforms` may be a function `() -> u` (drawn only when
needed, as Dynare calls `rand` only for finite proposals) or a vector.
"""
function metropolis_hastings(log_post, x0, logpost0, chol_upper, lb, ub, innovations::AbstractMatrix, uniforms)
    n_draws, n = size(innovations)
    draws = zeros(n_draws, n)
    logpo = zeros(n_draws)
    acc = falses(n_draws)
    last = Float64.(x0)
    last_lp = Float64(logpost0)
    for i in 1:n_draws
        par = last + vec(transpose(innovations[i, :]) * chol_upper)
        lp = -Inf
        if all(par .> lb) && all(par .< ub)
            lp = try
                Float64(log_post(par))
            catch
                -Inf
            end
        end
        if lp > -Inf
            u = uniforms isa AbstractVector ? uniforms[i] : uniforms()
            if log(u) < lp - last_lp
                last, last_lp = par, lp
                acc[i] = true
            end
        end
        draws[i, :] = last
        logpo[i] = last_lp
    end
    draws, logpo, acc
end

"Scale of the jumping distribution for every parameter (`bayestopt_.jscale`): the individual `jscale` of the block, else `mh_jscale` (default 2.38/sqrt(n))."
function jscale(est::Estimation, mh_jscale=nothing)
    base = mh_jscale !== nothing ? mh_jscale : est.options["mh_jscale"]
    base = base === nothing ? 2.38 / sqrt(est.n) : Float64(base)
    js = copy(est.jscale_individual)
    js[isnan.(js)] .= base
    js, base
end

"""
    sample_posterior(est; replic, nblocks, mode, cov, jscale, seed, x0, drop, init_scale_factor, innovations, uniforms) -> MCMCResult

Random-walk Metropolis-Hastings (Dynare's default posterior sampler). The proposal is `last + randn(1,n) * chol(V) * diag(jscale)`
with `V` the inverse Hessian at the mode (`cov`, or `mode.inv_hessian`). The chains live in the support of the priors
(`prior_trunc` applies; the bounds of `estimated_params` restrict the mode search only: `set_mcmc_prior_bounds.m`). With several
chains each starts from `mode + randn(1,n) * chol(V) * (mh_init_scale_factor * mh_jscale)` inside the bounds with a finite
posterior (`posterior_sampler_initialization.m`, with the 10 percent reduction of the factor after 100 failed trials); a
single chain starts at the mode. `x0` (chains x parameters) overrides the starting points. `innovations` (chains, replic,
n) and `uniforms` (chains, replic) replace the random numbers (tests, replication). `seed` seeds one Xoshiro stream per chain.
The draws cannot reproduce Dynare's run draw for draw: Octave's and MATLAB's generators are not available.
"""
function sample_posterior(est::Estimation; mode=nothing, replicate_dynare_bugs::Bool=false, kw...)
    _periodic_reporting(est, "chains", replicate_dynare_bugs, _ -> _chain_mode(est, mode)) do
        _sample_posterior(est; mode=mode, replicate_dynare_bugs=replicate_dynare_bugs, kw...)
    end
end
function _sample_posterior(est::Estimation; replic=nothing, nblocks=nothing, mode=nothing, cov=nothing, jscale=nothing,
                          seed=0, x0=nothing, drop=nothing, init_scale_factor=nothing, innovations=nothing, uniforms=nothing,
                          replicate_dynare_bugs::Bool=false)
    o = est.options
    is_bayesian(est.prior) || throw(EstimationError("the sampler needs priors"))
    replic = Int(replic === nothing ? o["mh_replic"] : replic)
    nblocks = Int(nblocks === nothing ? o["mh_nblck"] : nblocks)
    drop = drop === nothing ? o["mh_drop"] : Float64(drop)
    xmode = mode isa ModeResult ? mode.x : mode === nothing ? est.x0 : Float64.(mode)
    if cov === nothing
        (mode isa ModeResult && mode.inv_hessian !== nothing) || throw(EstimationError("pass cov=... or a ModeResult with an inverse Hessian"))
        cov = mode.inv_hessian
    end
    js, base = JDynCore.jscale(est, jscale)
    d = Matrix(cholesky(Symmetric(Matrix{Float64}(cov))).U)       # upper factor, d' d = cov
    chol_prop = d * Diagonal(js)
    lb, ub = prior_bounds(est.prior, o["prior_trunc"])
    (any(xmode .< lb) || any(xmode .> ub)) && throw(EstimationError("the mode is outside the prior bounds"))
    log_post(x) = log_posterior(est, x; bounds=(lb, ub))
    rngs = [Random.Xoshiro(seed * 7919 + j) for j in 1:nblocks]
    scale0 = (init_scale_factor === nothing ? o["mh_init_scale_factor"] : init_scale_factor) * base
    init_scale_factor === nothing && !isnan(_init_scale(o)) && (scale0 = _init_scale(o))
    starts = zeros(nblocks, est.n)
    lp0 = zeros(nblocks)
    for j in 1:nblocks
        if x0 !== nothing
            starts[j, :] = reshape(Float64.(x0), nblocks, est.n)[j, :]
            lp0[j] = log_post(starts[j, :])
            isfinite(lp0[j]) || throw(EstimationError("chain $j: the log posterior is not finite at the starting point"))
        elseif nblocks == 1
            starts[j, :] = xmode
            lp0[j] = log_post(xmode)
        else
            factor = scale0
            valid = false
            init_iter, trial = 0, 1
            while !valid && trial <= 10
                cand = xmode + vec(randn(rngs[j], 1, est.n) * (d * factor))
                if all(cand .>= lb) && all(cand .<= ub)
                    lp = log_post(cand)
                    if isfinite(lp)
                        starts[j, :] = cand; lp0[j] = lp; valid = true
                    end
                end
                init_iter += 1
                if !valid && init_iter > 100
                    factor *= 0.9               # Dynare (nointeractive): reduce the scale factor by 10 percent
                    trial += 1
                end
            end
            valid || throw(EstimationError("chain $j: no valid starting point found"))
        end
    end
    slb_, sub_ = _sampler_default_bounds(est, prior_bounds(est.prior, o["prior_trunc"])..., replicate_dynare_bugs)
    draws = zeros(nblocks, replic, est.n)
    logpo = zeros(nblocks, replic)
    acc = falses(nblocks, replic)
    for j in 1:nblocks
        eps = innovations === nothing ? randn(rngs[j], replic, est.n) : Float64.(innovations[j, :, :])
        u = uniforms === nothing ? (() -> rand(rngs[j])) : Float64.(uniforms[j, :])
        dr, lp, ac = metropolis_hastings(log_post, starts[j, :], lp0[j], chol_prop, slb_, sub_, eps, u)     # proposals are checked against the estimated_params bounds too (posterior_sampler_iteration.m: sampler_options.bounds)
        draws[j, :, :] = dr; logpo[j, :] = lp; acc[j, :] = ac
    end
    MCMCResult(draws, logpo, vec(sum(acc; dims=2)) ./ replic, est.names, starts, drop, acc)
end

"`options_.mh_init_scale` (deprecated in Dynare: the scale of the starting points itself), NaN when it is not set."
_init_scale(o) = (v = _unwrap1(get(o, "mh_init_scale", NaN)); v isa Real ? Float64(v) : v isa AbstractString ? parse(Float64, v) : NaN)

"`options_.marginal_data_density.harmonic_mean.tolerance`"
_mhm_tolerance(est::Estimation) = Float64(_unwrap1(get(est.options, "marginal_data_density.harmonic_mean.tolerance", 0.01)))

"""
    marginal_density_mhm(mc; tolerance=0.01) -> Float64

Geweke's modified harmonic mean estimator of the log marginal data density, `marginal_density.m`: the kept draws' mean
and covariance, the posterior kernel at the highest draw, nine coverage probabilities, a widening of the weighting
distribution while the nine estimates disagree.
"""
function marginal_density_mhm(mc::MCMCResult; tolerance=0.01)
    nblck, replic, npar = size(mc.draws)
    first = floor(Int, mc.drop * replic)
    x = reshape(permutedims(mc.draws[:, first+1:end, :], (2, 1, 3)), :, npar)
    lp = vec(permutedims(mc.log_posterior[:, first+1:end]))
    N = size(x, 1)
    lpost_mode = maximum(mc.log_posterior)
    octave_exact() && return _marginal_density_mhm_octave(x, lp, lpost_mode, npar; tolerance=tolerance)
    MU = vec(sum(x; dims=1)) ./ N
    xc = x .- MU'
    SIGMA = (xc' * xc) / N
    invS = try
        inv(SIGMA)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        # fewer kept draws than parameters: Octave's inv warns and gives an all-Inf matrix, every deviation is NaN, no
        # draw passes `deviation <= critval`, so tmp stays 0 and marginal = lpost_mode - log(0) = +Inf for every p;
        # marginal_density.m's increase loop gives up and the mean is +Inf (checked in Octave 8.4 by the Python port)
        return Inf
    end
    logdet = try
        2 * sum(log, diag(cholesky(Symmetric(SIGMA)).U))
    catch
        return NaN
    end
    dev0 = vec(sum((xc * invS) .* xc; dims=2))
    increase = 1.0
    marginal = zeros(9)
    while true
        for (k, p) in enumerate(0.1:0.1:0.9)
            critval = 2 * SpecialFunctions.gamma_inc_inv(npar / 2, p, 1 - p)
            dev = dev0 ./ increase
            sel = dev .<= critval
            lft = -log(p) .- (npar * log(2pi) .+ (npar * log(increase) + logdet) .+ dev[sel]) ./ 2
            terms = lft .- lp[sel] .+ lpost_mode
            tmp = sum(exp.(terms))
            norm_proba = 0.0
            if isinf(tmp)
                norm_proba = maximum(terms)
                tmp = sum(exp.(terms .- norm_proba))
            end
            marginal[k] = lpost_mode - log(tmp / N) - norm_proba
        end
        if abs((marginal[9] - marginal[1]) / marginal[9]) > tolerance || any(isinf, marginal)
            increase *= 1.2
            increase > 20 && break
        else
            break
        end
    end
    sum(marginal) / 9
end

# Octave mode: marginal_density.m with compute_mh_covariance_matrix.m's moments (recursive_moments.m, draw by draw, chain after chain):
# with draws that hardly move (mh_jscale=1e-4) that covariance can have negative diagonal entries, Octave's chol fails and Dynare
# carries on with logdetSIGMA = NaN (the estimate is then NaN); inv is Octave's
function _marginal_density_mhm_octave(x, lp, lpost_mode, npar; tolerance=0.01)
    N = size(x, 1)
    m0 = zeros(npar); s0 = zeros(npar, npar)
    for t in 1:N
        d = x[t, :]
        m1 = m0 .+ (d .- m0) ./ t
        qq = m1 * m1'
        s0 = s0 .+ ((d * d' .- qq .- s0) .+ (t - 1) .* (m0 * m0' .- qq')) ./ t
        m0 = m1
    end
    MU, SIGMA = m0, s0
    invS = oinv(SIGMA)
    L = Matrix(LowerTriangular(SIGMA))
    logdet = _ola_potrf2_lower!(L) == 0 ? 2 * _seqsum([_mlog(L[i, i]) for i in 1:npar]) : NaN
    increase = 1.0
    marginal = zeros(9)
    while true
        for (k, p) in enumerate(0.1:0.1:0.9)
            critval = 2 * SpecialFunctions.gamma_inc_inv(npar / 2, p, 1 - p)
            tmp = 0.0
            cov = Float64[]
            for i in 1:N
                dv = x[i, :] .- MU
                deviation = dot(dv, invS * dv) / increase
                if deviation <= critval
                    lft = -_mlog(p) - (npar * _mlog(2pi) + (npar * _mlog(increase) + logdet) + deviation) / 2
                    tmp += _mexp(lft - lp[i] + lpost_mode)
                    push!(cov, lft - lp[i] + lpost_mode)
                end
            end
            norm_proba = 0.0
            if isinf(tmp)
                norm_proba = maximum(cov)
                tmp = sum(_mexp.(cov .- norm_proba))
            end
            marginal[k] = lpost_mode - _mlog(tmp / N) - norm_proba
        end
        if abs((marginal[9] - marginal[1]) / marginal[9]) > tolerance || any(isinf, marginal)
            increase *= 1.2
            increase > 20 && break
        else
            break
        end
    end
    _seqsum(marginal) / 9
end

# ====================================================================== what the .mod file asks for
"Result of `estimate`."
struct EstimationResult
    est::Estimation
    x0::Vector{Float64}
    mode::Union{Nothing,ModeResult}
    mcmc::Union{Nothing,MCMCResult}
    log_posterior::Float64             # at the mode (or at the initial values when no mode search was requested)
    marginal_density_laplace::Float64
    marginal_density_mhm::Float64
    posterior::Union{Nothing,Dict{String,Any}}   # posterior statistics from the draws
    smoother::Any                      # SmootherResult at the mode (smoother, filtered_vars, filter_step_ahead options), else nothing
    forecast::Any                      # ForecastResult of the `forecast` option (oo_.forecast; src/forecast.jl), else nothing
end
EstimationResult(est, x0, mode, mcmc, lp, lap, mhm, post, sm) = EstimationResult(est, x0, mode, mcmc, lp, lap, mhm, post, sm, nothing)

"""
    posterior_statistics(est, mc; mh_conf_sig=est.options["mh_conf_sig"]) -> Dict

Mean, median, variance, std, HPD interval and deciles of every parameter from the kept draws (`posterior_moments.m`).
"""
function posterior_statistics(est::Estimation, mc::MCMCResult; mh_conf_sig=est.options["mh_conf_sig"])
    X = kept_draws(mc)
    out = Dict{String,Any}()
    for (j, nm) in enumerate(est.names)
        mu, med, v, hpd, dec = posterior_moments(X[:, j], mh_conf_sig)
        out[nm] = (mean=mu, median=med, var=v, std=sqrt(v), hpd=hpd, deciles=dec)
    end
    out
end

"""
    estimate(m::Model; statement=nothing, allow_unsupported=false, seed=<model seed>, rng=<model stream>, data=nothing, options...) -> EstimationResult

Run what the .mod file's `estimation` statement asks for within the implemented scope (first order): the posterior mode with
csminwel unless `mode_compute=0`, the Hessian, the Laplace approximation, and a random-walk Metropolis-Hastings run when
`mh_replic > 0` (with posterior statistics and the modified harmonic mean). Keyword options override the statement's
options; the model is not modified. Options for outputs not implemented (forecasts, posterior IRFs, ...) raise an
`EstimationError` unless `allow_unsupported=true`. With no `estimation` statement in the file, pass options as keywords.
The `smoother` (and `filtered_vars`, `filter_step_ahead`) options run `smooth` at the mode (at the initial values with
`mode_compute=0`) and return it in the `smoother` field; with `mh_replic > 0` the fields `smoother` and `forecast` hold the distributions over the
posterior draws (`posterior_smoother_statistics`, `posterior_forecast`).
"""
function estimate(m::Model; seed=nothing, rng=nothing, kw...)
    seed === nothing && (seed = _streams(m).seed)          # the model's seed (set_dynare_seed; default 0) seeds the chains
    rng === nothing && (rng = dynare_rng(m))
    est = Estimation(m; kw...)
    o = est.options
    haskey(o, "nl") && _check_nonlinear_options!(est; smoother=_est_flag(get(o, "smoother", false)),
        filtered=_est_flag(get(o, "filtered_vars", false)) || !isempty(something(get(o, "filter_step_ahead", nothing), [])),
        forecast=Int(something(get(o, "forecast", 0), 0)), mh=o["mh_replic"] > 0)
    initial_estimation_checks(est)
    mode = nothing
    lp = NaN
    if o["mode_compute"] != 0
        mode = posterior_mode(est; rng=rng)
        lp = mode.log_posterior
    elseif get(o, "mode_file", nothing) !== nothing && !samples_without_mode(est)
        mode = mode_from_file(est, String(o["mode_file"]))         # mode_compute=0 with mode_file: Dynare's mode and Hessian (src/mcmc_stage.jl)
        lp = mode.log_posterior
    else
        lp = log_posterior(est, est.x0)       # only here: with an optimiser the start was evaluated by the checks and the optimiser (one call each)
    end
    mc = nothing
    post = nothing
    mhm = NaN
    if o["mh_replic"] > 0 && is_bayesian(est.prior) || (sampling_method(est) in SMC_METHODS && is_bayesian(est.prior))
        method = sampling_method(est)
        if method in SMC_METHODS
            smc = sample_smc(est; seed=method == ONLINE ? nothing : seed)         # the particles as one chain, no modified harmonic mean
            mc = as_mcmc(smc)
            mhm = smc isa SMCResult ? smc.log_marginal_density : NaN
        else
            samples_without_mode(est) || (mode !== nothing && mode.inv_hessian !== nothing) ||
                throw(EstimationError("mh_replic > 0 needs a posterior mode and its Hessian (mode_compute != 0 and cova_compute != 0, or a mode_file)"))
            spec = get(o, "posterior_sampler_options", nothing)
            plain = method == RWMH && spec === nothing && _tune_target(o) === nothing && String(get(o, "mcmc_jumping_covariance", "hessian")) == "hessian" &&
                    _mcmc_kind(est, nothing) == :julia && mode !== nothing && mode.inv_hessian !== nothing
            mc = plain ? sample_posterior(est; mode=mode, seed=seed) : sample_mcmc(est; as_dynare=true, mode=mode, seed=seed, rng=_mcmc_kind(est, nothing))
            mhm = marginal_density_mhm(mc; tolerance=_mhm_tolerance(est))
        end
        post = posterior_statistics(est, mc)
    end
    lap = mode === nothing ? NaN : mode.laplace
    sm = nothing
    smooths = !haskey(o, "nl")                      # (a nonlinear filter has neither smoother nor forecast: _check_nonlinear_options!)
    if smooths && (_est_flag(get(o, "smoother", false)) || _est_flag(get(o, "filtered_vars", false)) || !isempty(something(get(o, "filter_step_ahead", nothing), [])))
        # over the posterior draws when there are some, else Dynare's frequentist smoother at the mode (xparam1)
        if mc !== nothing
            sm = posterior_smoother_statistics(est, mc; rng=rng)
        else
            sm = smooth(m; estimation=est, theta=mode === nothing ? est.x0 : mode.x)
        end
    end
    fc = nothing
    nf = Int(something(get(o, "forecast", 0), 0))
    if nf > 0 && smooths
        # over the posterior draws when there are some; else dynare_estimation_1.m's classical forecast from the smoother at the mode, with
        # mode_compute=0 only when the smoother option is set
        if mc !== nothing
            fc = posterior_forecast(est, mc; horizon=nf, rng=rng)
        elseif mode !== nothing || sm !== nothing
            sm === nothing && (sm = smooth(m; estimation=est, theta=mode.x))
            fc = forecast(sm, m; periods=nf, conf_sig=Float64(get(o, "forecasts.conf_sig", 0.9)), var_list=_estimation_var_list(m, kw))
        end
    end
    EstimationResult(est, est.x0, mode, mc, lp, lap, mhm, post, sm, fc)
end

"Variables listed after the estimation statement (Dynare's var_list_)."
function _estimation_var_list(m::Model, kw)
    ests = [st for st in executed(m) if get(st, "statementName", "") == "estimation"]
    isempty(ests) && return String[]
    k = get(kw, :statement, nothing)
    String.(get_or(ests[k === nothing ? end : k], "symbol_list", String[]))
end

"""
    initial_estimation_checks(est)

The stochastic-singularity check of Dynare's `initial_estimation_checks.m`: evaluate the likelihood at the initial values
with the automatic switch to the univariate filter turned off; a singular forecast-error variance is an error.
"""
function initial_estimation_checks(est::Estimation, theta=est.x0)
    o = est.options
    haskey(o, "nl") && return _initial_checks_nonlinear(est)
    old = o["use_univariate_filters_if_singularity_is_detected"]
    o["use_univariate_filters_if_singularity_is_detected"] = false
    fval, info, pen = try
        r = _dsge_likelihood(est, theta; bounds=(fill(-Inf, est.n), fill(Inf, est.n)))
        (r[1], r[2], r[3])
    finally
        o["use_univariate_filters_if_singularity_is_detected"] = old
    end
    est.model.cache[:initial_check] = (Float64.(theta), info)
    info == 50 && throw(EstimationError("initial_estimation_checks: The forecast error variance in the multivariate Kalman filter became singular. " *
        "This is often a sign of stochastic singularity, but can also sometimes happen by chance for a particular combination of parameters and data realizations. " *
        "If you think the latter is the case, you should try with different initial values for the estimated parameters."))
    # initial_estimation_checks.m: `if isnan(fval) error('The initial value of the likelihood is NaN')`, then, for info(1) > 0 (order 1),
    # disp('Error in computing likelihood for initial parameter values') and print_info(info, options_.noprint, options_): Dynare's message
    # of the code stops the run unless noprint (then the optimiser starts from the penalty)
    isnan(fval) && throw(EstimationError("The initial value of the likelihood is NaN"))
    if info > 0
        println("Error in computing likelihood for initial parameter values")
        # info(2) of the codes whose message quotes it (20: resid'*resid, which dsge_likelihood passes on as the penalty info(4))
        infov = Float64[info, info == 20 ? pen : NaN]
        _est_flag(get(o, "noprint", get(est.model.matlab_options, "noprint", false))) ||
            throw(EstimationError(dynare_error_message(infov; linear=_est_flag(get(o, "linear", false)),
                                                       qz_zero_threshold=Float64(get(o, "qz_zero_threshold", 1e-6)))))
    end
    nothing
end

"Set the estimated parameters and standard deviations of `m` to `theta` (Dynare leaves the model at the estimates)."
function apply_estimates!(m::Model, est::Estimation, theta::AbstractVector)
    p = model_params(est, theta)
    Q, H, CME = _covariances(est, theta)
    m.params .= p
    m.Sigma_e .= Q
    set_skew_table!(m, skewness_table(est, theta))
    for (nm, _) in collect(m.measurement_errors)
        k = findfirst(==(nm), est.varobs)
        m.measurement_errors[nm] = H[k, k]
    end
    for (_, k, _) in est.groups.vn
        m.measurement_errors[est.varobs[k]] = H[k, k]
    end
    # M_.H and M_.Correlation_matrix_ME off the diagonal (set_all_parameters.m)
    for i in eachindex(est.varobs), j in eachindex(est.varobs)
        i == j && continue
        key = (est.varobs[i], est.varobs[j])
        (H[i, j] != 0 || haskey(me_offdiag(m), key)) && (me_offdiag(m)[key] = H[i, j])
        (CME[i, j] != 0 || haskey(me_corr_entries(m), key)) && (me_corr_entries(m)[key] = CME[i, j])
    end
    # what depends on the parameters is dropped; the state of the run stays: the statements executed so far, the paths of varexo_det variables,
    # the loaded steady-state file (a _steadystate.jl is included once per Model), discretionary_policy_1.m's persistent Hold
    kept = Dict{Symbol,Any}(k => m.cache[k] for k in (:executed, :calibrated_me, :macro_expanded, :det_shocks_exo_det, :sigma_e_is_diagonal, :dynare_driver, :params_after_file, :semi_M, :ssfile, :dp_Hold) if haskey(m.cache, k))
    empty!(m.cache)
    merge!(m.cache, kept)
    m
end
