# Dynare functions that are not rewritten in Julia:
#   - the .m files of Dynare 7.2 in JDynCore/matlab/ (unchanged, GPL-3 like JDyn) that the interpreter runs as they are, when a name is neither a
#     function of the model's folder nor one of JDyn's;
#   - a message that names Dynare's file for the functions JDyn does not have (src/data/dynare_functions.txt: all of Dynare 7.2's).

const SHIPPED_DIR = normpath(joinpath(@__DIR__, "..", "..", "matlab"))
"The shipped files, by function name (test/test_dynare_callable.jl checks the list against the folder)."
const SHIPPED_MFILES = Set{String}(split("""
add_filter_subtitle beta_specification betacdf betainv betapdf build_selection_matrix cellofchararraymaxlength
check_measurement_error_requested_vars check_name chi2cdf chi2inv chol_SE compare_vectors compute_decision_rules
compute_prior_mode compute_variance_decomposition conditional_variance_decomposition demean disp_th_moments disp_verbose
display_conditional_variance_decomposition display_unconditional_variance_decomposition dyn_unvech dyn_vech dynare_resolve
dynare_solve dynare_squeeze dynsec2hms evaluate_static_model exactcontains exactstrrep fastgensylv gamcdf gaminv
gamma_specification gampdf get_all_parameters get_cells_id get_file_extension get_irf get_labels_transformed_vars
get_lower_cholesky_covariance get_mean get_mean_no_globals get_parameter_set_name get_posterior_parameters
get_shock_stderr_by_name ig1fun inverse_gamma_specification isaletter isanynan isbayes isconst iseven isint isodd ispd isquare
jacobian lagged lnsrch1 long_run_variance lpdfgam lpdfgbeta lpdfgweibull lpdfig1 lpdfig2 lpdfnorm mh_optimal_bandwidth moments
multivariate_normal_pdf multivariate_sample_autocovariance multivariate_student_pdf name2index nanautocovariance nancovariance
nandemean nanvariance ndim one_sided_hp_filter prior_dist_names quadratic_matrix_equation_solver quarterly2annual
rand_matrix_normal rand_multivariate_normal rand_multivariate_student recursive_moments set_param_value_locally set_parameters
set_shock_stderr_value_locally size_of_the_reduced_form_model solve1 symmetric_matrix_index th_autocovariances trust_region vec
ver_greater_than ver_greater_than_equal ver_less_than wblcdf wblinv
"""))
is_shipped(name) = name in SHIPPED_MFILES

"Where a function of this name is defined as an .m file: the model's folder first, then the shipped files."
has_mfile(I, name) = haskey(dir_files(I), name) || (is_shipped(name) && !haskey(BUILTINS, name) && !haskey(LAZY, name))

const _DYNARE_NAMES = Ref{Union{Nothing,Set{String}}}(nothing)
function dynare_names()
    _DYNARE_NAMES[] === nothing && (_DYNARE_NAMES[] = Set{String}(eachline(joinpath(@__DIR__, "..", "data", "dynare_functions.txt"))))
    _DYNARE_NAMES[]
end

"What to do instead, for the functions whose work JDyn does in another way."
const _JDYN_WAY = Dict{String,String}(
    "dynare_estimation" => "use the estimation command", "dynare_estimation_1" => "use the estimation command",
    "dsge_likelihood" => "estimation(mode_compute=0, ...) evaluates it at given values", "evaluate_likelihood" => "estimation(mode_compute=0, ...) evaluates it at given values",
    "shock_decomposition" => "use the shock_decomposition command", "realtime_shock_decomposition" => "use the realtime_shock_decomposition command",
    "plot_shock_decomposition" => "use the plot_shock_decomposition command", "initial_condition_decomposition" => "use the initial_condition_decomposition command",
    "dyn_first_order_solver" => "resol(0, ...) returns the decision rules", "stochastic_solvers" => "resol(0, ...) returns the decision rules",
    "disp_dr" => "stoch_simul prints the decision rules", "disp_moments" => "stoch_simul with periods prints the simulated moments",
    "disp_steady_state" => "the steady command prints it", "simult" => "simult_ simulates for the shocks given",
    "dyn_latex_table" => "LaTeX tables come from the write_latex_* commands and the TeX option", "dynatype" => "use fprintf", "conditional_forecasts.run" => "use the conditional_forecast command",
    "occbin.plot_irfs" => "use the occbin_graph command", "occbin.plot_regimes" => "use the occbin_graph command")
_not_available(name) = "Dynare's $name.m is not available in JDyn" * (haskey(_JDYN_WAY, name) ? ": $(_JDYN_WAY[name])" : "")

function _unknown_function(name, args)
    name in dynare_names() || return Unsupported("unknown function or variable '$name'", "function")
    # without arguments the name may as well be a variable that was never assigned
    Unsupported(isempty(args) ? "unknown function or variable '$name' ($(_not_available(name)))" : _not_available(name), "function")
end

"`pkg.f(...)` of one of Dynare's packages that JDyn does not have."
function _check_package_function(I, sc, base)
    chain = _pkg_chain(base)
    (chain === nothing || getvar(I, sc, chain[1]) !== MISSING_) && return
    name = join(chain, ".")
    name in dynare_names() && throw(Unsupported(_not_available(name), "function"))
end

# ---- builtins the shipped files need (matlab_specfun: Octave's gammainc.m and betainc.m, src/octave_specfun.jl)
"`f.(x...)` with scalars broadcast to the size of the arrays."
function _scalar_map(f, name, args...)
    A = map(a -> a isa Real ? Float64(a) : Matrix{Float64}(farr(a)), args)
    all(x -> x isa Float64, A) && return f(A...)
    sizes = unique(size(x) for x in A if !(x isa Float64 || length(x) == 1))
    length(sizes) <= 1 || merr("$name: the arguments must be of common size or scalars")
    d = isempty(sizes) ? (1, 1) : sizes[1]
    ret(Float64[f((x isa Float64 ? x : length(x) == 1 ? x[1] : x[i] for x in A)...) for i in LinearIndices(d)])
end
bi!("gammainc") do I, a, nout
    _nargs(a, 2, 3, "gammainc")
    tail = length(a) == 3 ? Symbol(lowercase(_str(a[3], "gammainc"))) : :lower
    tail in (:lower, :upper) && nout <= 1 || _unsup("gammainc with this tail or two outputs")
    _scalar_map((x, s) -> _o_gammainc(x, s, tail), "gammainc", a[1], a[2])
end
bi!("betainc") do I, a, nout
    length(a) == 3 && nout <= 1 || _unsup("betainc with a tail or two outputs")
    _scalar_map((x, p, q) -> _o_betainc(x, p, q), "betainc", a...)
end
bi!("isletter") do I, a, nout
    _nargs(a, 1, 1, "isletter")
    s = _str(a[1], "isletter")
    ret(reshape(Bool[isascii(c) && isletter(c) for c in s], 1, :))
end
bi!("fftshift") do I, a, nout
    _nargs(a, 1, 1, "fftshift")
    x = farr(a[1])
    ret(circshift(Matrix(x), (size(x, 1) ÷ 2, size(x, 2) ÷ 2)))
end
bi!("bsxfun") do I, a, nout
    length(a) == 3 && a[1] isa Handle && nout <= 1 || _unsup("bsxfun with these arguments")
    x, y = farr(a[2]), farr(a[3])
    ndims(x) <= 2 && ndims(y) <= 2 && all(k -> size(x, k) == size(y, k) || size(x, k) == 1 || size(y, k) == 1, 1:2) ||
        merr("bsxfun: dimensions of A and B must match")
    d = ntuple(k -> size(x, k) == 1 ? size(y, k) : size(x, k), 2)
    full(z) = ret(repeat(Matrix(z), d[1] ÷ max(size(z, 1), 1), d[2] ÷ max(size(z, 2), 1)))
    call_handle(I, a[1], Any[full(x), full(y)], 1)[1]
end

# kernel_density_estimate.m: ported because it convolves with fft/ifft (complex numbers); the Gaussian kernel as the estimation commands (`_ss_kde`), the others by
# a direct sum of the circular convolution
bi!("kernel_density_estimate") do I, a, nout
    _nargs(a, 5, 5, "kernel_density_estimate")
    d = farr(a[1])
    minimum(size(d)) > 1 && merr("kernel_density_estimate:: data must be a one dimensional array.")
    x = Float64.(vec(d))
    n, N, h = Int(scalar(a[2], "number_of_grid_points")), Int(scalar(a[3], "number_of_draws")), Float64(scalar(a[4], "bandwidth"))
    ispow2(n) || merr("kernel_density_estimate:: The number of grid points must be a power of 2.")
    k = lowercase(_str(a[5], "kernel_function"))
    K = k == "gaussian" ? (u -> 1 / sqrt(2 * pi) * exp(-0.5 * u^2)) : k == "uniform" ? (u -> 0.5 * (abs(u) <= 1)) :
        k == "triangle" ? (u -> (1 - abs(u)) * (abs(u) <= 1)) : k == "epanechnikov" ? (u -> 0.75 * (1 - u^2) * (abs(u) <= 1)) :
        k == "quartic" ? (u -> 0.9375 * (1 - u^2)^2 * (abs(u) <= 1)) : k == "triweight" ? (u -> 1.09375 * (1 - u^2)^3 * (abs(u) <= 1)) :
        k == "cosinus" ? (u -> (pi / 4) * cos((pi / 2) * u) * (abs(u) <= 1)) : merr("Undefined function or variable 'kernel'.")
    rep = _host_replicates(I)
    if k == "gaussian" && N == length(x)
        d = _ss_kde(x, h, n; replicate=rep)
        return Any[ret(d[:, 1:1]), ret(d[:, 2:2])][1:max(nout, 1)]
    end
    lo, hi = minimum(x) - (maximum(x) - minimum(x)) / 3, maximum(x) + (maximum(x) - minimum(x)) / 3
    steps = dynare_bug("kernel-density-grid-shift", rep) ? n : n - 1
    grid = BUILTINS["linspace"](I, Any[lo, hi, Float64(n)], 1)
    grid = vec(Matrix{Float64}(farr(grid isa Vector{Any} ? grid[1] : grid)))
    inc = grid[2] - grid[1]
    xi = zeros(2n)
    for i in 1:N
        u = (x[i] - lo) / (hi - lo) * steps
        j = floor(Int, u)
        xi[j+1] += 1 - (u - j); xi[j+2] += u - j
    end
    kk = [K(j * inc / h) for j in -n:n-1]
    kk ./= sum(kk) * inc * N
    ks = circshift(kk, n)
    f = [sum(ks[mod(i - j + 1, 2n)+1] * xi[j] for j in 1:min(n + 2, 2n)) for i in 0:n-1]      # xi is zero beyond n+2
    Any[ret(reshape(grid, :, 1)), ret(reshape(f, :, 1))][1:max(nout, 1)]
end

bi!("dmperm") do I, a, nout                                      # src/dmperm.jl (CSparse's, as Octave's)
    _nargs(a, 1, 1, "dmperm")
    A = farr(a[1])
    nout >= 3 || (nout <= 1 && size(A, 1) == size(A, 2)) || _unsup("dmperm with this number of outputs")
    r = dmperm(Matrix{Float64}(A))
    Any[ret(reshape(Float64.(v), 1, :)) for v in r[1:max(nout, 1)]]
end

bi!("issparse") do I, a, nout
    _nargs(a, 1, 1, "issparse")
    farr(a[1]) isa SparseMatrixCSC
end
bi!("rcond") do I, a, nout                                       # LAPACK's estimate in the 1-norm, as Octave's
    _nargs(a, 1, 1, "rcond")
    A = Matrix{Float64}(farr(a[1]))
    size(A, 1) == size(A, 2) || merr("rcond: matrix must be square")
    isempty(A) && return Inf
    any(isnan, A) && return NaN
    F = lu(A; check=false)
    any(iszero, diag(F.U)) ? 0.0 : LinearAlgebra.LAPACK.gecon!('1', F.factors, opnorm(A, 1))
end
