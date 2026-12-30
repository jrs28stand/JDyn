# The `sensitivity` (`dynare_sensitivity`) command: matlab/+gsa/{run,stability_mapping,stability_mapping_univariate,
# stability_mapping_bivariate,monte_carlo_filtering_analysis,scatter_mcf,scatter_plots,map_calibration}.m and the 'gsa' branch of
# dynare_estimation_init.m of Dynare 7.2 (Copyright (C) 2012-2016 European Commission, Copyright (C) 2012-2025 Dynare Team,
# GPL-3.0-or-later; written by Marco Ratto, Joint Research Centre), ported from pydyn's results_gsa.py and gsa_stability.py.
#
# Files under <dname>/gsa (gsa/screen for morris = 1) with Dynare's names. The mapping and screening are in gsa_mapping.jl, the fit
# analysis in gsa_rmse.jl.

const _GSA_MATLAB_FIELDS = ("glue", "irf_calibration", "moment_calibration", "trans_ident", "varobs_tex", "var_rmse_tex")
const _GSA_INIT_OPTIONS = ("first_obs", "presample", "prefilter", "loglinear", "lik_init", "diffuse_filter", "kalman_algo", "kalman_tol",
                           "use_univariate_filters_if_singularity_is_detected", "diffuse_kalman_tol", "heteroskedastic_filter", "smoother_redux",
                           "filter_decomposition", "smoothed_state_uncertainty", "filter_covariance", "updated_covariance",
                           "use_univariate_smoother_if_singularity_is_detected")
const _GSA_BLUE, _GSA_RED, _GSA_GREEN, _GSA_SHADE, _GSA_BLACK = "#0000ff", "#ff0000", "#00bf00", "#b3ccff", "#000000"

mutable struct GsaRun
    ws::Any
    og::Dict{String,Any}                 # options_gsa
    m::Model
    est::Any
    name::String
    out::String                          # <dname>/gsa or <dname>/gsa/screen
    rng::Any
    order_var::Vector{Int}
    state_var::Vector{Int}
    counts::Any
    has_moments::Bool
    replicate::Bool
    nshock::Int
    np::Int
    plain::Vector{String}
    tex_names::Vector{String}
    tex::Bool
    graph_eps::Bool
    qz::Float64
    first::Any                           # the solution at the parameters as they stand, or nothing
    files::Dict{String,Vector{Pair{String,Any}}}
end

# ---------------------------------------------------------------------------------------------- files
_gsa_load_path(path) = isfile(path) ? path : isfile(path * ".mat") ? path * ".mat" : nothing

"`save(path, ...)`: a name without extension stays as it is (Octave)."
function _gsa_save(r::GsaRun, path::AbstractString, vars::Vector{Pair{String,Any}})
    mkpath(dirname(path))
    _mat5_write(path, vars)
    r.files[path] = vars
    nothing
end

function _gsa_load(r::GsaRun, path::AbstractString)
    haskey(r.files, path) && return Dict{String,Any}(r.files[path])
    found = _gsa_load_path(path)
    found === nothing && throw(ModelError("load: unable to find file $(_gsa_rel(r, path))"))
    Dict{String,Any}(mat_read(found))
end

function _gsa_append(r::GsaRun, path::AbstractString, vars::Vector{Pair{String,Any}})
    old = haskey(r.files, path) ? copy(r.files[path]) : Pair{String,Any}[k => v for (k, v) in _gsa_load(r, path)]
    for (k, v) in vars
        i = findfirst(p -> first(p) == k, old)
        i === nothing ? push!(old, k => v) : (old[i] = k => v)
    end
    _gsa_save(r, path, old)
end

"`delete([folder pattern])`, `*` the only wildcard."
function _gsa_clean(r::GsaRun, folder::AbstractString, pattern::AbstractString)
    isdir(folder) || return nothing
    re = Regex("^" * join([replace(p, r"[^A-Za-z0-9_]" => s -> "\\" * s) for p in split(pattern, '*')], ".*") * "\$")
    for f in readdir(folder)
        path = joinpath(folder, f)
        if isfile(path) && occursin(re, f)
            rm(path)
            delete!(r.files, path)
        end
    end
    nothing
end

_gsa_root(r::GsaRun) = output_folder(r.m)
_gsa_rel(r::GsaRun, path) = relpath(path, r.m.mod_dir)
_gsa_sample_file(r::GsaRun) = joinpath(r.out, "$(r.name)_$(r.og["pprior"] != 0 ? "prior" : "mc").mat")

_garr(v) = v isa Number ? fill(Float64(v), 1, 1) : v isa AbstractVector ? reshape(Float64.(v), :, 1) : Float64.(v)
_gsa_vec(v) = v isa Number ? Float64[v] : Float64.(vec(v))
_gidx(v) = Int[Int(x) for x in _gsa_vec(v)]
_grow(v) = reshape(Float64.(v), 1, :)
_gcol(v) = reshape(Float64.(v), :, 1)
function _gsa_names_cell(names)
    c = Matrix{Any}(undef, length(names), 1)
    c[:, 1] = String[String(n) for n in names]
    c
end

"`lpmat0` and `lpmat` of a saved sample side by side, and the two apart."
function _gsa_saved_sample(d)
    lpmat = _garr(d["lpmat"])
    l0 = d["lpmat0"]
    lpmat0 = l0 isa AbstractArray && isempty(l0) ? zeros(size(lpmat, 1), 0) : reshape(_garr(l0), size(lpmat, 1), :)
    lpmat, lpmat0
end

# ---------------------------------------------------------------------------------------------- options
_gsa_isempty(v) = v === nothing || (v isa Union{AbstractString,AbstractArray} && isempty(v)) || (v isa AbstractFloat && isnan(v))
"`set_default_option`: a field that is absent or empty gets the default."
function _gsa_default!(r::GsaRun; kw...)
    for (k, v) in kw
        _gsa_isempty(get(r.og, String(k), nothing)) && (r.og[String(k)] = v)
    end
end
"`isfield(options_gsa, name) && options_gsa.name`."
function _gsa_given(r::GsaRun, name)
    v = get(r.og, name, nothing)
    v === nothing && return false
    v isa AbstractString && return !isempty(v)
    v isa AbstractArray && return !isempty(v) && all(x -> x != 0, v)
    v != 0
end
_gopt(r::GsaRun, name, d=nothing) = _optf(r.ws, name, d)
_gflag(r::GsaRun, name) = _optb(r.ws, name, false)
_gsa_fig(r::GsaRun) = _figs_on(r.ws) && !_gflag(r, "nograph")
_gf(r::GsaRun, k) = Float64(r.og[k] isa AbstractArray ? only(r.og[k]) : r.og[k])
_gi(r::GsaRun, k) = Int(_gf(r, k))

"A value of options_gsa as the code reads it (a name list as a vector of strings)."
function _gsa_value(v)
    v isa MStruct && haskey(v, "symbol_list") && (v = v["symbol_list"])
    v isa Cell && return String[String(x) for x in vec(v.items)]
    v isa AbstractArray{<:Real} && length(v) == 1 && return Float64(first(v))
    v
end

# ---------------------------------------------------------------------------------------------- figures
mutable struct _GsaFigure
    title::String
    nrows::Int
    ncols::Int
    panels::Vector{Tuple{String,Vector{Curve}}}
end
_GsaFigure(title, nr, nc) = _GsaFigure(title, nr, nc, [("", Curve[]) for _ in 1:nr*nc])
_gpanel!(f::_GsaFigure, k::Int, title::AbstractString) = (f.panels[k] = (String(title), f.panels[k][2]); f.panels[k][2])

"`dyn_saveas`: the figure as `<stem>.<graph_format>`."
function _gsa_saveas(r::GsaRun, stem::AbstractString, f::_GsaFigure; legend=Tuple{String,String}[])
    _gsa_fig(r) || return nothing
    fig = Figure(basename(stem), f.title, f.nrows, f.ncols, [Panel(t, c) for (t, c) in f.panels]; legend=legend)
    sub = relpath(joinpath(r.m.mod_dir, dirname(stem)), _gsa_root(r))
    _emit_figures!(r.ws, [fig]; sub=sub)
    nothing
end
_gsa_stem(r::GsaRun, folder, name) = _gsa_rel(r, joinpath(folder, name))

"The TeX eps loader of a figure."
function _gsa_tex_loader(r::GsaRun, stem, program, width, caption, label)
    (r.tex && r.graph_eps && !_gflag(r, "nograph")) || return nothing
    path = joinpath(r.m.mod_dir, stem * ".tex")
    mkpath(dirname(path))
    w = width isa AbstractString ? width : @sprintf("%2.2f", width)
    open(path, "w") do io
        print(io, "% TeX eps-loader file generated by ", program, " (Dynare).\n")
        print(io, "% ", _tex_datestr(), "\n\n")
        print(io, "\\begin{figure}[H]\n\\centering \n")
        print(io, "\\includegraphics[width=", w, "\\textwidth]{", replace(stem, "\\" => "/"), "}\n")
        print(io, "\\caption{", caption, ".}")
        print(io, "\\label{Fig:", label, "}\n\\end{figure}\n\n% End Of TeX file. \n")
    end
    nothing
end
_gsa_textwidth(r::GsaRun) = Float64(_gopt(r, "figures.textwidth", 0.8))
_gsa_escape(s) = replace(s, "_" => "\\_")

function _gsa_cumplot!(curves, x, color; kind=:line)
    a, b = _cumplot_xy(x)
    n = length(a)
    xs, ys = Float64[], Float64[]
    for i in 2:n-2                                              # stairs, without the infinite ends
        push!(xs, a[i], a[i+1]); push!(ys, b[i], b[i])
    end
    n >= 3 && (push!(xs, a[n-1]); push!(ys, b[n-1]))
    push!(curves, Curve(xs, ys; kind=kind, color=color))
end

# cdf of the draws with the calibration interval shaded (map_calibration.m, reduced_form_mapping.m): the patch is drawn first with the
# default data [0 1], which stay part of the automatic limits
function _gsa_shaded_cdf!(curves, x, lo, hi)
    a = _gsa_axis_limits(vcat(vec(x), 0.0, 1.0))
    x1, x2 = max(lo, a[1]), min(hi, a[2])
    push!(curves, Curve([x1, x2], [0.0, 0.0]; kind=:band, y2=[1.0, 1.0], color=_GSA_SHADE))
    _gsa_cumplot!(curves, x, _GSA_BLACK)
end

# graphics.cc: the automatic axis limits, rounded twice
function _gsa_tick_separation(lo, hi)
    ticks = (hi - lo) / 5
    ticks == 0 && return 0.0
    n = floor(Int, log10(abs(ticks)))
    a = ticks / 10.0^n
    a = a < sqrt(2) ? 1.0 : a < sqrt(10) ? 2.0 : a < sqrt(50) ? 5.0 : 10.0
    a * 10.0^n
end
function _gsa_axis_limits(values)
    v = filter(isfinite, Float64.(vec(values)))
    isempty(v) && return (0.0, 1.0)
    lo, hi = extrema(v)
    if lo == 0 && hi == 0
        lo, hi = -1.0, 1.0
    elseif abs(lo - hi) < sqrt(eps())
        lo -= 0.1 * abs(lo); hi += 0.1 * abs(hi)
    end
    for _ in 1:2
        sep = _gsa_tick_separation(lo, hi)
        sep > 0 && ((lo, hi) = (min(sep * floor(lo / sep), lo), max(sep * ceil(hi / sep), hi)))
    end
    (lo, hi)
end

"`scatter_mcf.m`: distribution functions on the diagonal, the two sub-samples' points off it."
function _gsa_scatter_mcf(r::GsaRun, X, Y, names, fnam, folder, title, xparam1)
    p = size(X, 2)
    f = _GsaFigure(title, p, p)
    for i in 1:p, j in 1:p                                      # column i, row j from the top
        k = (j - 1) * p + i
        c = f.panels[k][2]
        if i == j
            _gsa_cumplot!(c, X[:, j], _GSA_BLUE); _gsa_cumplot!(c, Y[:, j], _GSA_RED)
            xparam1 === nothing || push!(c, Curve([xparam1[j], xparam1[j]], [0.0, 1.0]; kind=:dashed, color=_GSA_BLACK))
        else
            pair = [(X, _GSA_BLUE), (Y, _GSA_RED)]
            for (Z, col) in (j > i ? pair : reverse(pair))
                push!(c, Curve(Z[:, i], Z[:, j]; kind=:scatter, color=col))
            end
            xparam1 === nothing || push!(c, Curve([xparam1[i]], [xparam1[j]]; kind=:scatter, color=_GSA_GREEN))
        end
        j == 1 && _gpanel!(f, k, names[i])
        i == 1 && j > 1 && _gpanel!(f, k, names[j])
    end
    stem = _gsa_stem(r, folder, fnam)
    _gsa_saveas(r, stem, f)
    _gsa_tex_loader(r, stem, "scatter_mcf.m", "0.8", _gsa_escape(title), fnam)
end

"`scatter_plots.m`."
function _gsa_scatter_plots(r::GsaRun, X, names, fnam, folder, title)
    p = size(X, 2)
    f = _GsaFigure(title, p, p)
    for i in 1:p, j in 1:p
        k = (j - 1) * p + i
        c = f.panels[k][2]
        i == j ? _gsa_cumplot!(c, X[:, j], _GSA_BLUE) : push!(c, Curve(X[:, i], X[:, j]; kind=:scatter, color=_GSA_BLUE))
        j == 1 && _gpanel!(f, k, names[i])
        i == 1 && j > 1 && _gpanel!(f, k, names[j])
    end
    stem = _gsa_stem(r, folder, fnam)
    _gsa_saveas(r, stem, f)
    _gsa_tex_loader(r, stem, "scatter_plots.m", "0.8", _gsa_escape(title), fnam)
end

# ---------------------------------------------------------------------------------------------- the statements
"`sensitivity(...)`: the driver's lines (`options_gsa = struct(); options_gsa.<option> = ...`), then `gsa.run`."
function _sensitivity_statement!(ws, st, rng)
    opts = get_or(st, "options", Dict{String,Any}())
    og = Dict{String,Any}()
    for (k, v) in opts
        k = String(k)
        startswith(k, "skewed_kalman.") && !_unset_value(v) &&
            warn_once(ws.model, "sensitivity($(replace(k, '.' => '_'))): the option has no effect: only the pruned skewed Kalman filter (kalman_algo=5) reads it, and Dynare's sensitivity analysis stops with that filter")
        occursin('.', k) && continue
        og[k] = _gsa_value(_mval(v))
    end
    for k in ("nodisplay", "nograph", "graph_format")
        haskey(opts, k) && _setpath!(ws.options_, k, _option_value(k, opts[k]))
    end
    # Dynare's driver leaves the statement's options in the variable `options_gsa`: a later gsa.run in MATLAB lines starts from them
    sess = ws.model.session
    if sess !== nothing
        v = MStruct()
        for (k, x) in opts
            _setpath!(v, String(k), _option_value(String(k), x))
        end
        sess.sc.vars["options_gsa"] = v
    end
    _gsa_run(ws, og, rng)
    nothing
end

"The fields of a struct written in MATLAB lines: the command's options and the ones only gsa.run knows."
function _gsa_check_fields(ws, options_gsa)
    spec = get(OPTION_SPECS, "sensitivity", nothing)
    for k in keys(options_gsa)
        (k in _GSA_MATLAB_FIELDS || (spec !== nothing && (k in spec.honoured || k in spec.harmless))) && continue
        spec !== nothing && k in spec.refused && throw(Unsupported("options_gsa.$k", "function"))
        k in ("namendo_tex", "namexo_tex", "namlagendo_tex") &&
            throw(Unsupported("options_gsa.$k: the TeX names are taken from the model", "function"))
        @warn "gsa.run: options_gsa.$k has no effect: no code of matlab/+gsa reads this field"
    end
end

"One `gsa.run` on a copy of `options_` (M_, oo_ and options_ are not changed)."
function _gsa_run(ws, og::Dict{String,Any}, rng)
    m = ws.model
    _model_to_M!(ws)
    saved = clone(ws.options_)
    est_init = get(ws.state, :est_init, nothing)
    try
        order_var, state_var, counts = dr_ordering(m.lead_lag_incidence)
        _sync_restrictions!(ws)
        r = GsaRun(ws, og, m, nothing, m.name, output_folder(m, "gsa"), rng === nothing ? dynare_rng(ws) : rng, order_var, state_var,
                   counts, !isempty(_endo_restrictions(m).moment), _model_replicate_bugs(m), 0, 0, String[], String[], false, false,
                   1.0, nothing, Dict{String,Vector{Pair{String,Any}}}())
        _gsa_main(r)
    catch e
        e isa EstimationError && throw(ModelError("sensitivity: " * e.msg))
        rethrow()
    finally
        _gsa_restore!(ws.options_, saved)
        est_init === nothing ? delete!(ws.state, :est_init) : (ws.state[:est_init] = est_init)
    end
    nothing
end

"Put the fields of `saved` (a clone) back into `O`."
function _gsa_restore!(O::MStruct, saved::MStruct)
    O._keys, O._vals = saved._keys, saved._vals
    nothing
end

_gsa_stop(msg) = throw(ModelError("sensitivity: " * msg))

"run.m: the prior saved with the sample that load_stab / load_rmse / load_redform reads against the current one."
function _gsa_check_saved_prior(r::GsaRun, path)
    d = _gsa_load(r, path)
    if !haskey(d, "bkpprior")
        println("Warning! Missing prior info for saved sample")
        println("The saved files are generated with previous version of GSA package")
        return
    end
    bk, p = d["bkpprior"], r.est.prior
    same = length(_gsa_vec(bk["p1"])) == length(p.p1)
    if same
        for (k, v) in (("pshape", p.shape), ("p1", p.p1), ("p2", p.p2), ("p3", p.p3), ("p4", p.p4))
            a, b = Float64.(v), _gsa_vec(bk[k])
            ok = k in ("p3", "p4") ? findall(i -> !isnan(a[i]) && !isnan(b[i]), eachindex(a)) : eachindex(a)
            same &= all(a[ok] .== b[ok])
        end
    end
    if !same
        println("WARNING!")
        println("The saved sample has different priors w.r.t. to current ones!!")
        println()
        @warn "sensitivity: the saved sample has different priors with respect to the current ones (Dynare waits for ENTER here)"
    end
    nothing
end

function _gsa_main(r::GsaRun)
    og, m, ws = r.og, r.m, r.ws
    _gflag(r, "dsge_var") && _gsa_stop("Identification does not support DSGE-VARs at the current stage")
    if _gsa_given(r, "neighborhood_width")
        _gsa_given(r, "pprior") && _gsa_stop("sensitivity:: neighborhood_width is incompatible with prior sampling")
        _gsa_given(r, "ppost") && _gsa_stop("sensitivity:: neighborhood_width is incompatible with posterior sampling")
    end
    if get(og, "morris", nothing) == 1
        _gsa_given(r, "ppost") && _gsa_stop("sensitivity:: Morris is incompatible with posterior sampling")
        get(og, "pprior", nothing) == 0 && !_gsa_given(r, "neighborhood_width") &&
            _gsa_stop("sensitivity:: Morris is incompatible with MC sampling with correlation matrix")
        _gsa_given(r, "rmse") && _gsa_stop("sensitivity:: Morris is incompatible with rmse analysis")
        ((haskey(og, "alpha2_stab") && og["alpha2_stab"] < 1) || _gsa_given(r, "pvalue_ks") || _gsa_given(r, "pvalue_corr")) &&
            _gsa_stop("sensitivity:: Morris is incompatible with Monte Carlo filtering")
    end
    given = copy(og)
    _gsa_default!(r; datafile="", rmse=0, useautocorr=0)
    R = _endo_restrictions(m)
    _gsa_default!(r; moment_calibration=R.moment, irf_calibration=R.irf)
    for k in ("nograph", "nodisplay", "graph_format", "mode_file")
        haskey(og, k) && _setpath!(ws.options_, k, _mval(og[k]))
    end
    !haskey(og, "mode_file") && _gsa_given(r, "neighborhood_width") && (ws.options_["mode_file"] = "")
    _opti(ws, "order", 2) != 1 && @warn "sensitivity: sensitivity does only support order=1, resetting to order=1."
    ws.options_["order"] = 1.0
    estimation_init = _gsa_setup!(r)
    isempty(m.exo_names) && _gsa_stop("sensitivity does not support having no varexo in the model. As a workaround you could define a dummy exogenous variable.")
    _gsa_first_solution!(r)

    _gsa_default!(r; identification=0)
    if og["identification"] != 0
        og["redform"] = 0
        _gsa_default!(r; morris=1, trans_ident=0, load_ident_files=0, ar=1)
        ws.options_["ar"] = _gf(r, "ar")
        if og["morris"] == 0
            println("The option morris = 0 is no longer supported (Type I errors)")
            println("This option is reset at morris = 2 (local identification analysis).")
            og["morris"] = 2
        end
    end
    _gsa_default!(r; stab=1, pprior=1, prior_range=1, ppost=0, neighborhood_width=0, ilptau=1, morris=0, glue=0, morris_nliv=6, morris_ntra=20,
                  Nsam=2048, load_stab=0, alpha2_stab=0, pvalue_ks=0.001, pvalue_corr=1e-5)
    _gsa_default!(r; redform=0, load_redform=0, logtrans_redform=0, threshold_redform=Float64[], ksstat_redform=0.001, alpha2_redform=1e-5,
                  namendo=String[], namlagendo=String[], namexo=String[])
    endo = m.endo_names[1:orig_endo_nbr(m)]
    for (k, full) in (("namendo", endo), ("namexo", m.exo_names), ("namlagendo", endo))
        v = og[k]
        v = v isa AbstractString ? [String(v)] : String[String(x) for x in v]
        og[k] = ":" in v ? copy(full) : v
    end
    _gsa_default!(r; load_rmse=0, lik_only=0, var_rmse=copy(m.varobs), pfilt_rmse=0.1, istart_rmse=_opti(ws, "presample", 0) + 1,
                  alpha_rmse=0.001, alpha2_rmse=1e-5)
    og["var_rmse"] isa AbstractString && (og["var_rmse"] = [String(og["var_rmse"])])
    for v in og["var_rmse"]
        v in m.endo_names && continue
        _gsa_stop(v != ":" ? "some elements undefined in argument list" : "var_rmse=(:): Dynare 7.2 looks for a variable named ':' and stops")
    end
    og["neighborhood_width"] != 0 && (og["pprior"] = og["ppost"] = 0)
    og["redform"] != 0 && og["neighborhood_width"] == 0 && isempty(_gsa_vec(og["threshold_redform"])) && (og["pprior"] = 1; og["ppost"] = 0)
    if og["morris"] > 2
        println("The option morris = 3 is no longer supported")
        println("the option is reset at morris = 1 .")
        og["morris"] = 1
    end
    if og["morris"] == 1
        og["identification"] == 0 && (og["redform"] = 1)
        og["pprior"] = og["neighborhood_width"] != 0 ? 0 : 1
        for k in ("ppost", "glue", "rmse", "load_rmse", "pvalue_ks", "pvalue_corr")
            og[k] = 0
        end
        og["alpha2_stab"] = 1
        r.out = joinpath(r.out, "screen")
    end
    _gsa_say_unused(r, given, estimation_init)
    if (og["load_stab"] != 0 || og["load_rmse"] != 0 || og["load_redform"] != 0) && og["pprior"] != 0
        path = _gsa_sample_file(r)
        if !isfile(path)
            println("$(_gsa_rel(r, path)) not found!")
            println("You asked to load a non existent analysis")
            return
        end
        _gsa_check_saved_prior(r, path)
    end
    if og["stab"] != 0 && og["ppost"] == 0
        if stability_mapping!(r) === nothing
            println()
            println("Sensitivity computations stopped: no parameter set provided a unique solution")
            return
        end
    end
    (!isempty(og["moment_calibration"]) || !isempty(og["irf_calibration"])) && _gsa_map_calibration(r)
    og["identification"] != 0 && _gsa_map_identification(r)
    if og["redform"] != 0 && !isempty(og["namendo"])
        if og["ppost"] != 0
            x = _gsa_posterior_draws(r)
            ns = r.nshock
            _gsa_save(r, joinpath(r.out, "$(r.name)_mc.mat"), Pair{String,Any}["lpmat" => x[:, ns+1:end], "lpmat0" => x[:, 1:ns],
                      "istable" => _grow(1:size(x, 1)), "iunstable" => zeros(0, 0), "iwrong" => zeros(0, 0), "iindeterm" => zeros(0, 0)])
            og["load_stab"] = 1
            stability_mapping!(r)
        end
        if og["morris"] == 1
            _gsa_reduced_form_screening(r)
        else
            if isempty(_gsa_vec(og["threshold_redform"]))
                println("\nThe \"SS-ANOVA-R: MATLAB Toolbox for the estimation of Smoothing Spline ANOVA models with Recursive algorithms\" is missing.")
                println("To obtain it, go to:\n")
                println("https://joint-research-centre.ec.europa.eu/system/files/2025-01/ss_anova_recurs.zip \n")
                println("and follow the instructions there.")
                println("After obtaining the files, you need to unpack them and set a MATLAB Path to those files.")
                _gsa_stop("SS-ANOVA-R Toolbox missing! (the reduced-form mapping without threshold_redform uses this external MATLAB toolbox, which is not part of Dynare; JDyn has the mapping with threshold_redform and the screening with morris=1)")
            end
            _gsa_reduced_form_mapping(r)
        end
    end
    if og["rmse"] != 0
        if og["ppost"] == 0 && !haskey(_gsa_load(r, _gsa_sample_file(r)), "logpo2")
            _gsa_posterior_statistics(r)
            og["load_rmse"] = 0
        end
        _gsa_monte_carlo_filtering(r)
    end
    og["glue"] != 0 && _gsa_glue(r)
    nothing
end

# ---------------------------------------------------------------------------------------------- dynare_estimation_init.m with gsa_flag
function _gsa_new_estimation(ws)
    _with_options(ws, _SOLVE_KINDS) do
        Estimation(ws.model; statement=0, _estimation_kwargs(ws, ())...)
    end
end

"""
Options that are written and that this run does not read, or resets (as Dynare 7.2, which is silent): one message for each reason. `given`: the fields of options_gsa before the
defaults; `estimation_init`: whether run.m calls dynare_estimation_init.
"""
function _gsa_say_unused(r::GsaRun, given::AbstractDict, estimation_init::Bool)
    og = r.og
    nonzero(v) = !(v === nothing || v === false || v isa Real && v == 0 || v isa Union{AbstractArray,AbstractString} && isempty(v))
    on(k) = nonzero(og[k])
    morris, ident, rmse = og["morris"] == 1, on("identification"), on("rmse")
    redform = on("redform") && !isempty(og["namendo"])
    flags = ("load_redform", "load_rmse", "load_stab", "lik_only", "logtrans_redform", "useautocorr", "rmse", "glue", "ppost", "redform", "identification")     # 0 is what the run does anyway
    said, seen = Pair{String,Vector{String}}[], Set{String}()
    function unused(why, names...)
        ks = String[k for k in names if haskey(given, k) && !(k in seen) && !(k in flags && !nonzero(given[k]))]
        isempty(ks) && return
        union!(seen, ks); push!(said, why => ks)
    end
    if morris
        why = ident ? "identification=1 runs the Morris screening (morris=1), which resets it" : "morris=1 resets it"
        unused(why, (k for k in ("rmse", "load_rmse", "ppost", "glue") if nonzero(get(given, k, 0)))...,
               (k for k in ("pprior", "alpha2_stab", "pvalue_ks", "pvalue_corr", "redform") if haskey(given, k) && given[k] != og[k])...)
    elseif ident && nonzero(get(given, "redform", 0))
        unused("identification=1 resets it", "redform")
    end
    rmse || unused("read only with rmse=1", "lik_only", "load_rmse", "pfilt_rmse", "istart_rmse", "alpha_rmse", "alpha2_rmse", "var_rmse")
    ident || unused("read only with identification=1", "load_ident_files", "useautocorr", "ar")
    if !morris
        unused("read only with morris=1", "morris_ntra")
        ident || unused("read only with morris=1 or identification=1", "morris_nliv")
    else
        unused("morris=1 takes the points of the Morris design", "Nsam", "ilptau")
    end
    if on("ppost")
        unused("ppost=1 takes the draws of the posterior", "Nsam", "ilptau", "pprior", "prior_range", "load_stab")
    elseif !on("stab")
        unused("stab=0 draws no sample", "Nsam", "ilptau")
    elseif on("load_stab")
        unused("load_stab=1 loads the sample", "Nsam", "ilptau")
    end
    if !on("redform") || morris
        unused("read only by the reduced-form mapping (redform=1, without morris=1)", "threshold_redform", "ksstat_redform", "alpha2_redform", "load_redform", "logtrans_redform")
    else
        unused("read only by the SS-ANOVA mapping, without threshold_redform", "logtrans_redform")
    end
    if !redform
        unused("read only with redform=1", "namendo", "namlagendo", "namexo")
        on("pprior") || unused("this sample is not drawn from the prior ranges", "prior_range")
    end
    on("pprior") && !on("neighborhood_width") && !estimation_init && unused("read only with pprior=0 or neighborhood_width", "mode_file")
    if !rmse && estimation_init && !(ident && og["morris"] == 2)        # dynare_estimation_init.m takes them; no likelihood is computed
        unused("they concern the likelihood and the smoother, which only rmse=1 computes", "datafile", "nobs",
               (k for k in _GSA_INIT_OPTIONS if !(k in ("loglinear", "prefilter", "diffuse_filter")) && !(k == "lik_init" && get(given, k, 0) == 3))...)
    end
    for (why, names) in said
        @warn "sensitivity: $(join(names, ", ")): no effect here ($why)"
    end
end

"Prepares the estimation that the command works on; true where run.m calls dynare_estimation_init for it."
function _gsa_setup!(r::GsaRun)
    og, ws, m = r.og, r.ws, r.m
    datafile = og["datafile"]
    first_ = get(ws.state, :est_last, nothing) === nothing && get(ws.state, :est_init, nothing) === nothing
    estimation_init = !isempty(datafile) || first_ || og["rmse"] != 0
    if estimation_init
        if isempty(datafile) && og["rmse"] != 0
            println("The data file and all relevant estimation options ")
            println("[first_obs, nobs, presample, prefilter, loglinear, lik_init, kalman_algo, ...]")
            println("must be specified for RMSE analysis!")
            _gsa_stop("Sensitivity anaysis error!")
        end
        haskey(og, "nobs") && (ws.options_["nobs"] = _mval(og["nobs"]))
        n = _gopt(r, "nobs")
        n isa AbstractArray && length(n) > 1 && _gsa_stop("sensitivity does not support recursive estimation. Please specify nobs as a scalar, not a vector.")
        isempty(datafile) || (ws.options_["datafile"] = String(datafile))
        for k in _GSA_INIT_OPTIONS
            haskey(og, k) && (ws.options_[k] = _mval(og[k]))
        end
        ws.options_["mode_compute"] = 0.0
        ws.options_["filtered_vars"] = true
        ws.options_["plot_priors"] = 0.0
        if !isempty(datafile)
            r.est = _gsa_new_estimation(ws)
            ws.options_["nobs"] = Float64(r.est.nobs)
        else
            r.est = _pp_est(ws)
        end
    else
        unused = [k for k in ("nobs", _GSA_INIT_OPTIONS...) if haskey(og, k)]
        isempty(unused) || @warn "sensitivity: $(join(unused, ", ")): without the datafile option the command uses the settings of the estimation before it (as Dynare 7.2); these options have no effect"
        _isnan_scalar(_gopt(r, "qz_criterium", NaN)) && (ws.options_["qz_criterium"] = 1 + 1e-6)
        _gopt(r, "prior_trunc", 0) == 0 && (ws.options_["prior_trunc"] = 1e-10)
        r.est = _pp_est(ws)
    end
    est = r.est
    ws.options_["qz_criterium"] = est.options["qz_criterium"]
    r.qz = Float64(est.options["qz_criterium"])
    g = est.groups
    isempty(g.i) || _gsa_stop("the sensitivity analysis with estimated initial states is not supported")
    (est.options["kalman_algo"] == 5 || _has_skewness(est)) &&
        _gsa_stop("the sensitivity analysis with skewed shocks or the pruned skewed Kalman filter (kalman_algo = 5) is not supported (Dynare 7.2 stops: that filter " *
                  "is not compatible with the filtered_vars option, which the command sets)")
    r.nshock = length(g.vx) + length(g.vn) + length(g.cx) + length(g.cn)
    r.np = length(g.p)
    r.plain = String[dynare_parameter_name(est, i) for i in 1:est.n]
    r.tex = _optb(ws, "TeX", false)
    r.tex_names = r.tex ? String[_tex_estimated_name(m, est, i) for i in 1:est.n] : String[]
    gf = get(ws.options_, "graph_format", nothing)
    r.graph_eps = gf === nothing || (gf isa AbstractArray && isempty(gf)) || occursin("eps", lowercase(string(_graph_format_option(ws))))
    estimation_init
end

"`prior_bounds(bayestopt_, trunc)` within the bounds of the estimated_params block."
function _gsa_bounds(r::GsaRun, trunc)
    est = r.est
    is_bayesian(est.prior) || return copy(est.lb), copy(est.ub)
    lb, ub = prior_bounds(est.prior, trunc)
    Float64[max(lb[i], est.lb[i]) for i in eachindex(lb)], Float64[min(ub[i], est.ub[i]) for i in eachindex(ub)]
end

# ---------------------------------------------------------------------------------------------- the model at a draw
struct _GsaSolution
    info::Int
    ys::Union{Nothing,Vector{Float64}}
    eig::Union{Nothing,Vector{ComplexF64}}
    theta::Union{Nothing,Vector{Float64}}
    params::Vector{Float64}
    Q::Matrix{Float64}
    G::Matrix{Float64}
    H::Matrix{Float64}
    sol::Any
end

"`dynare_resolve` at the estimated parameters `theta` (`nothing`: the parameters as they stand)."
function _gsa_solve(r::GsaRun, theta)
    m, est = r.m, r.est
    p = theta === nothing ? Float64.(m.params) : model_params(est, theta)
    Q = theta === nothing ? Matrix{Float64}(m.Sigma_e) : Matrix{Float64}(covariances(est, theta)[1])
    none = zeros(0, 0)
    try
        sol = first_order(m; params=p, qz_criterium=r.qz, loglinear=est.options["loglinear"])
        ys = Float64.(sol.steady_state)
        if !(all(isfinite, sol.G) && all(isfinite, sol.H))
            return _GsaSolution(6, ys, nothing, theta, p, Q, none, none, nothing)
        end
        return _GsaSolution(0, ys, ComplexF64.(sol.eigenvalues), theta, p, Q, sol.G, sol.H, sol)
    catch e
        e isa Union{SteadyStateError,BlanchardKahnError,LoglinearError,DomainError,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException} || rethrow()
        code = Int(_prior_solve_infovec(est, theta === nothing ? _calibrated_values(est) : theta)[1])
        code in (0, _ENDO_PRIOR_INFO) && (code = e isa BlanchardKahnError ? Int(bk_info_vector(e)[1]) : 20)
        eig = e isa BlanchardKahnError && !isempty(e.eigenvalues) ? ComplexF64.(e.eigenvalues) : nothing
        ys = nothing
        if e isa BlanchardKahnError
            try
                ys = Float64.(first(steady_state(m; params=p)))
                length(ys) == m.n_endo || (ys = nothing)
            catch
            end
        end
        return _GsaSolution(code, ys, eig, theta, p, Q, none, none, nothing)
    end
end

"The restrictions at a solution (`restrict`: dynare_resolve was called with 'restrict')."
function _gsa_restrictions(r::GsaRun, s::_GsaSolution; data::Bool=false, restrict::Bool=true)
    R = _endo_restrictions(r.m)
    isempty(R) && return data ? ((0.0, 0.0), nothing, nothing, nothing, nothing) : (0.0, 0.0)
    rules = options = nothing
    if !isempty(R.moment)
        rules = Rules(r.m, as_dr(s.sol))
        options = _moment_options(r.est, 0)
        options["qz_criterium"] = r.qz
    end
    _restriction_info(R, r.m, s.G, s.H, s.Q; rules=rules, options=options, restrict=restrict ? r.est.restrict : nothing, data=data)
end

function _gsa_first_solution!(r::GsaRun)
    s = _gsa_solve(r, nothing)
    r.first = s.info == 0 ? s : nothing
    if s.eig !== nothing && r.qz < 1 && any(z -> abs(z - 1) < abs(1 - r.qz), s.eig)
        print("\ngsa: The model features a unit root, but qz_criterium<1. Check whether that is intended.")
        println("\ngsa: If not, use the diffuse_filter option.")
    end
end

"The draws of `<dname>/metropolis/<fname>_param_irf*.mat` (written by the posterior impulse responses, `bayesian_irf`)."
function _gsa_posterior_draws(r::GsaRun)
    d = joinpath(_gsa_root(r), "metropolis")
    n = 0
    while isfile(joinpath(d, "$(r.name)_param_irf$(n + 1).mat"))
        n += 1
    end
    n > 0 || _gsa_stop("ppost=1 reads $(_gsa_rel(r, d))/$(r.name)_param_irf*.mat, the draws of an estimation with bayesian_irf in this .mod file: there is none")
    reduce(vcat, [(x = _gsa_load(r, joinpath(d, "$(r.name)_param_irf$j.mat"))["stock"]; x isa AbstractMatrix ? Float64.(x) : _garr(x)) for j in 1:n])
end

# ---------------------------------------------------------------------------------------------- stability_mapping.m
const _GSA_INFO_TEXT = ((1, "The model doesn't determine the current variables uniquely."), (2, "MJDGGES returned an error code."),
    (6, "The Jacobian evaluated at the deterministic steady state is complex."),
    (19, "The steadystate routine has thrown an exception (inconsistent deep parameters)."), (20, "Cannot find the steady state."),
    (21, "The steady state is complex."), (22, "The steady has NaNs."),
    (23, "M_.params has been updated in the steadystate routine and has complex valued scalars."),
    (24, "M_.params has been updated in the steadystate routine and has some NaNs."), (30, "Ergodic variance can't be computed."))

"`load(mode_file)`: `xparam1` and `hh`."
function _gsa_load_mode(r::GsaRun, mode_file; hessian::Bool=true)
    name = mode_file isa AbstractString ? String(mode_file) : ""
    isempty(name) && _gsa_stop("load: unable to find file .mat")
    base = r.m.mod_dir
    path = isfile(joinpath(base, name * ".mat")) ? joinpath(base, name * ".mat") : joinpath(base, name)
    isfile(path) || _gsa_stop("load: unable to find file $name.mat")
    d = mat_read(path)
    haskey(d, "xparam1") || _gsa_stop("load: $name.mat has no variable xparam1")
    x = _gsa_vec(d["xparam1"])
    length(x) == r.est.n || _gsa_stop("the mode file $name.mat holds $(length(x)) parameters, the model has $(r.est.n) estimated parameters")
    x, (haskey(d, "hh") && hessian ? _garr(d["hh"]) : nothing)
end
_gsa_mode_file(r::GsaRun) = (v = _gopt(r, "mode_file", ""); v isa AbstractString ? String(v) : "")

"`_rand` of `n` uniforms as Octave fills `rand(n, 1)`; `randn(n, k)` column by column."
_gsa_randn(rng, n, k) = (A = Matrix{Float64}(undef, n, k); Random.randn!(rng, A); A)

function _gsa_sample(r::GsaRun, lb, ub)
    og, rng = r.og, r.rng
    N, npar, ns = _gi(r, "Nsam"), r.np, r.nshock
    local x0::Matrix{Float64}, x::Matrix{Float64}
    if og["morris"] == 1
        nliv = _gf(r, "morris_nliv")
        u = _morris_sampling(nliv, npar + ns, _gi(r, "morris_ntra"), rng)
        u = u .* (nliv - 1) ./ nliv .+ 1 / nliv / 2
        N = size(u, 1)
        x0, x = u[:, 1:ns], u[:, ns+1:end]
    else
        x0 = zeros(N, ns)
        if npar < 1112 && og["ilptau"] > 0
            x = npar > 0 ? permutedims(qmc_sequence(npar, 1, 0, N)[1]) : zeros(N, 0)
            if npar > 30 || og["ilptau"] == 2                       # scrambled lptau
                for j in 1:npar
                    x[:, j] = x[octave_randperm(rng, N), j]
                end
            end
        else                                                        # latin hypercube
            x = fill(NaN, N, npar)
            for j in 1:npar
                x[:, j] = Float64.(octave_randperm(rng, N)) ./ (N + 1)
            end
        end
    end
    hypercube!(j) = og["morris"] != 1 && (x0[:, j] = Float64.(octave_randperm(rng, N)) ./ (N + 1))
    if og["pprior"] != 0
        for j in 1:ns
            hypercube!(j)
            og["prior_range"] != 0 && (x0[:, j] = x0[:, j] .* (ub[j] - lb[j]) .+ lb[j])
        end
        if og["prior_range"] != 0
            huge_ = Float64(_gopt(r, "huge_number", 1e7))
            for j in 1:npar
                lo, hi = max(-huge_, lb[j+ns]), min(huge_, ub[j+ns])
                x[:, j] = x[:, j] .* (hi - lo) .+ lo
            end
            return hcat(x0, x), nothing
        end
        return _prior_inverse(r.est.prior, lb, ub, hcat(x0, x)), nothing
    end
    width = _gf(r, "neighborhood_width")
    mode_file = _gsa_mode_file(r)
    xparam1, hh = width > 0 && isempty(mode_file) ? (_calibrated_values(r.est), nothing) : _gsa_load_mode(r, mode_file)
    if width > 0
        for j in 1:ns
            hypercube!(j)
            hi, lo = min(ub[j], xparam1[j] * (1 + width)), max(lb[j], xparam1[j] * (1 - width))
            x0[:, j] = x0[:, j] .* (hi - lo) .+ lo
        end
        for j in 1:npar
            v = xparam1[j+ns]
            hi, lo = v * (1 + sign(v) * width), v * (1 - sign(v) * width)
            if ub[j+ns] >= v && lb[j+ns] <= v
                hi, lo = min(ub[j+ns], hi), max(lb[j+ns], lo)
            else
                println("\nstab_map_:: the calibrated value of param $(r.est.names[j+ns]) for neighborhood_width sampling is outside prior bounds.\nWe allow violation of bounds for this parameter, but if this was not done on purpose, please change calibration before running neighborhood_width sampling")
            end
            x[:, j] = x[:, j] .* (hi - lo) .+ lo
        end
        return hcat(x0, x), xparam1
    end
    hh === nothing && _gsa_stop("load: the mode file has no variable hh")
    d = try
        octave_exact() ? Matrix{Float64}(ochol(oinv(hh))) : Matrix{Float64}(cholesky(Symmetric(inv(hh))).U)
    catch e
        e isa InterruptException && rethrow()
        _gsa_stop("chol: input matrix must be positive definite")
    end
    k = npar + ns
    z = _gsa_randn(rng, 2N, k)
    lp = (octave_exact() ? omtimes(z, d) : z * d) .+ xparam1'
    keep = [i for i in 1:size(lp, 1) if !any(j -> lp[i, j] <= lb[j] || lp[i, j] >= ub[j], 1:k)]
    lp[keep[1:min(N, length(keep))], :], xparam1
end

# Octave's sort of complex numbers: by modulus, then angle; NaN last
function _gsa_sorteig(e::Vector{ComplexF64})
    # an infinite eigenvalue is alpha/beta with beta = +-0: its sign means nothing. Dynare's (Octave's LAPACK) come as Inf, last in this order
    octave_exact() || (e = ComplexF64[isinf(z) ? complex(Inf) : z for z in e])
    all(z -> imag(z) == 0, e) && return ComplexF64.(sort(real.(e); alg=MergeSort, by=v -> (isnan(v), isnan(v) ? 0.0 : v)))
    sort(e; alg=MergeSort, by=z -> isnan(z) ? (1, 0.0, 0.0) : (0, abs(z), angle(z)))
end

"""
Whether a draw without a stable solution is indeterminate (too few unstable roots) rather than explosive: the root after the `nspred` smallest ones is stable. `e`: the roots in
Octave's order, which for real roots is that of their values, so that Dynare takes negative unstable roots for small ones (`gsa-negative-unstable-roots`); right is the order of the moduli.
"""
function _gsa_indeterminate(e::Vector{ComplexF64}, nspred::Int, qz::Float64, replicate::Bool)
    length(e) > nspred || return false
    theirs = abs(e[nspred+1]) <= qz
    ours = sort!([isnan(z) ? Inf : abs(z) for z in e])[nspred+1] <= qz
    theirs == ours || dynare_bug("gsa-negative-unstable-roots", replicate) ? theirs : ours
end

_gsa_T(r::GsaRun, s::_GsaSolution) = hcat(s.G[r.order_var, r.state_var], s.H[r.order_var, :])

function _gsa_stack(T::Vector{Matrix{Float64}})
    isempty(T) && return zeros(0, 0)
    length(T) == 1 && return T[1]
    out = Array{Float64}(undef, size(T[1])..., length(T))
    for (k, A) in enumerate(T)
        out[:, :, k] = A
    end
    out
end

function _gsa_solve_sample(r::GsaRun, x::Matrix{Float64})
    N = size(x, 1)
    first_ = r.first
    prep = r.og["redform"] != 0 || r.og["identification"] != 0
    infox = zeros(N)
    stable, wrong, indeterm, restriction = falses(N), falses(N), falses(N), falses(N)
    eggs = Vector{Union{Nothing,Vector{ComplexF64}}}(nothing, N)
    solved = 0
    nd = first_ === nothing ? 0 : length(first_.eig)
    nspred = r.counts.npred + r.counts.nboth
    jumpers = r.counts.nboth > 0 || r.counts.nfwrd > 0
    n = r.m.n_endo
    Nsam = _gi(r, "Nsam")
    yys = zeros(n, max(N, Nsam))                    # sized with the option Nsam before the sample's own size is known
    last_ys = first_ === nothing ? zeros(n) : first_.ys
    T = Matrix{Float64}[]
    for j in 1:N
        s = _gsa_solve(r, x[j, :])
        infox[j] = s.info
        s.ys !== nothing && length(s.ys) == n && (last_ys = s.ys)
        yys[:, j] = last_ys
        if s.info == 0
            stable[j] = true
            solved == 0 && (solved = j)
            eggs[j] = _gsa_sorteig(s.eig)
            nd = length(s.eig)
            prep && push!(T, _gsa_T(r, s))
            v = _gsa_restrictions(r, s; restrict=!r.has_moments)
            infox[j] = v[1]
            restriction[j] = v[1] == 0
            continue
        end
        if !(3 <= s.info <= 5) || s.eig === nothing
            wrong[j] = true
            continue
        end
        e = _gsa_sorteig(s.eig)
        eggs[j] = e
        nd = length(e)
        if any(isnan, view(e, 1:min(nspred, length(e))))
            wrong[j] = true
        elseif jumpers && _gsa_indeterminate(e, nspred, Float64(r.qz), r.replicate)
            indeterm[j] = true
        end
    end
    # egg is allocated with the option Nsam, and again (zeros for the draws before it) at the first draw that has a solution
    width = solved > 0 ? N : first_ !== nothing ? max(N, Nsam) : N
    egg = zeros(ComplexF64, nd, width)
    for j in max(solved, 1):N
        e = eggs[j]
        egg[:, j] .= e === nothing ? NaN + 0im : e[1:nd]
    end
    any(z -> imag(z) != 0 && !isnan(z), view(egg, :, max(solved, 1):size(egg, 2))) || (egg = real.(egg))
    (stable=stable, wrong=wrong, indeterm=indeterm, restriction=restriction, infox=infox, egg=egg, yys=yys, T=_gsa_stack(T), prep=prep)
end

"`[x0] = gsa.stability_mapping(...)`: returns a parameter vector that solves the model and satisfies the restrictions, or `nothing`."
function stability_mapping!(r::GsaRun)
    og, est, ws = r.og, r.est, r.ws
    ns = r.nshock
    trunc_ = Float64(_gopt(r, "prior_trunc", 0))
    write_prior_definition!(est)
    if is_bayesian(est.prior)
        if trunc_ == 0
            println("\nstability_mapping: GSA with priors requires bounded support. Setting options_.prior_trunc=1e-10.")
            trunc_ = 1e-10
        end
    elseif og["prior_range"] == 0
        @warn "GSA:: When using ML, sampling from the prior is not possible. Setting prior_range=1"
        og = r.og = merge(og, Dict{String,Any}("prior_range" => 1))
    end
    lb, ub = _gsa_bounds(r, trunc_)
    path = _gsa_sample_file(r)
    xparam1 = nothing
    prep = og["redform"] != 0 || og["identification"] != 0
    if og["load_stab"] == 0
        x, xparam1 = _gsa_sample(r, lb, ub)
        N = size(x, 1)
        s = _gsa_solve_sample(r, x)
        number = collect(1:N)
        istable, irestr = number[s.stable], number[s.restriction]
        iunst, iind, iwrong = number[.!s.restriction], number[s.indeterm], number[s.wrong]
        infox = s.infox
        violated = s.stable .& .!s.restriction
        ixun = number[.!s.restriction .& .!s.indeterm .& .!s.wrong .& .!violated]
        p = est.prior
        d = Pair{String,Any}[]
        og["pprior"] != 0 && push!(d, "bkpprior" => MatStruct("pshape" => _gcol(p.shape), "p1" => _gcol(p.p1), "p2" => _gcol(p.p2),
                                                                 "p3" => _gcol(p.p3), "p4" => _gcol(p.p4)))
        append!(d, Pair{String,Any}["lpmat" => x[:, ns+1:end], "lpmat0" => x[:, 1:ns], "irestriction" => _grow(irestr),
                  "iunstable" => _grow(iunst), "istable" => _grow(istable), "iindeterm" => _grow(iind), "iwrong" => _grow(iwrong),
                  "ixun" => _grow(ixun), "egg" => s.egg, "yys" => s.yys])
        s.prep && push!(d, "T" => s.T)
        c = r.counts
        append!(d, Pair{String,Any}["nspred" => Float64(c.npred + c.nboth), "nboth" => Float64(c.nboth), "nfwrd" => Float64(c.nfwrd),
                  "infox" => _gcol(infox)])
        _gsa_save(r, path, d)
    else
        d = _gsa_load(r, path)
        lpmat, lpmat0 = _gsa_saved_sample(d)
        x = hcat(lpmat0, lpmat)
        get_(k) = haskey(d, k) ? _gidx(d[k]) : Int[]
        istable = _gidx(d["istable"])
        irestr, iunst, iind, iwrong, ixun = get_("irestriction"), get_("iunstable"), get_("iindeterm"), get_("iwrong"), get_("ixun")
        infox = haskey(d, "infox") ? _gsa_vec(d["infox"]) : Float64[]
        N = size(x, 1)
        og["pprior"] == 0 && !isempty(_gsa_mode_file(r)) && (xparam1 = _gsa_load_mode(r, _gsa_mode_file(r); hessian=false)[1])
        prep && !haskey(d, "T") && _gsa_append(r, path, Pair{String,Any}["T" => _gsa_matrices_of(r, x, istable)])
    end

    kind = og["pprior"] != 0 ? "prior" : "mc"
    lead = og["pprior"] != 0 ? "Prior" : "MC (around posterior mode)"
    for s in ("stable", "calib", "indeterm", "unstable", "wrong")
        _gsa_clean(r, r.out, "$(r.name)_$(kind)_$s.*")
    end
    println("\nSensitivity Analysis: Stability mapping:")
    number = collect(1:N)
    x0 = nothing
    midpoint() = vcat(0.5 .* (ub[1:ns] .- lb[1:ns]) .+ lb[1:ns], x[istable[1], ns+1:end])
    if !isempty(iunst) || !isempty(iwrong)
        pct(k) = @sprintf("%4.1f%%", k / N * 100)
        println("$(pct(length(istable))) of the prior support gives unique saddle-path solution.")
        println("$(pct(length(ixun))) of the prior support gives explosive dynamics.")
        isempty(iind) || println("$(pct(length(iind))) of the prior support gives indeterminacy.")
        violated = setdiff(istable, irestr)
        if !isempty(iwrong) || !isempty(violated)
            println()
            any(==(49), infox) && println("$(pct(length(violated))) of the prior support violates prior restrictions.")
            isempty(iwrong) || println("\nFor $(pct(length(iwrong))) of the prior support Dynare could not find a solution.\n")
            for (code, text) in _GSA_INFO_TEXT
                any(==(code), infox) && println("    For $(pct(count(==(code), infox))) $text")
            end
        end
        println()
        if length(iunst) < N || length(istable) > 1
            x0 = _gsa_map_regions(r, x, istable, irestr, iind, iwrong, ixun, violated, xparam1, kind, lead, midpoint)
        else
            println("All parameter values in the specified ranges are not acceptable!")
        end
    else
        println("All parameter values in the specified ranges give unique saddle-path solution,")
        println("and match prior IRF/moment restriction(s) if any!")
        x0 = midpoint()
    end
    println()
    _gsa_save(r, joinpath(r.out, "prior_ok.mat"), Pair{String,Any}["xparam1" => x0 === nothing ? zeros(0, 0) : _gcol(x0)])
    x0
end

function _gsa_map_regions(r::GsaRun, x, istable, irestr, iind, iwrong, ixun, violated, xparam1, kind, lead, midpoint)
    ns = r.nshock
    width = r.og["neighborhood_width"] != 0
    N = size(x, 1)
    number = collect(1:N)
    o = Dict{String,Any}("pvalue_ks" => r.og["pvalue_ks"], "pvalue_corr" => r.og["pvalue_corr"], "alpha2" => r.og["alpha2_stab"],
                         "names" => r.plain[ns+1:end], "tex" => r.tex ? r.tex_names[ns+1:end] : nothing, "folder" => r.out,
                         "xparam1" => width && xparam1 !== nothing ? xparam1[ns+1:end] : nothing, "noprint" => true)
    solved = setdiff(number, iwrong)
    par = x[:, ns+1:end]
    with(; kw...) = merge(o, Dict{String,Any}(String(k) => v for (k, v) in kw))
    _gsa_mcf(r, par, istable, setdiff(number, istable), with(name="$(kind)_stable",
             figtitle="$lead StabMap: Parameter driving non-existence of unique stable solution (Unacceptable)",
             beha="unique Stable Saddle-Path", nobeha="NO unique Stable Saddle-Path", title="unique solution"))
    isempty(iind) || _gsa_mcf(r, par, setdiff(solved, iind), iind, with(name="$(kind)_indeterm", figtitle="$lead StabMap: Indeterminacy",
                              beha="NO indeterminacy", nobeha="indeterminacy", title="indeterminacy"))
    isempty(ixun) || _gsa_mcf(r, par, setdiff(solved, ixun), ixun, with(name="$(kind)_unstable",
                              figtitle="$lead StabMap: explosiveness of solution", beha="NO explosive solution", nobeha="explosive solution",
                              title="instability"))
    wrong = setdiff(iwrong, violated)
    isempty(wrong) || _gsa_mcf(r, par, setdiff(number, wrong), wrong, with(name="$(kind)_wrong",
                               figtitle="$lead StabMap: inability to find solution", beha="NO inability to find a solution",
                               nobeha="inability to find a solution", title="inability to find a solution"))
    if !isempty(irestr)
        _gsa_mcf(r, x, irestr, violated, with(names=r.plain, tex=r.tex ? r.tex_names : nothing, xparam1=width ? xparam1 : nothing,
                 name="$(kind)_calib", figtitle="$lead StabMap: IRF/moment restrictions", beha="prior IRF/moment calibration",
                 nobeha="NO prior IRF/moment calibration", title="prior restrictions"))
        return x[irestr[1], :]
    end
    midpoint()
end

"The reduced-form matrices of the stable draws of a loaded sample."
function _gsa_matrices_of(r::GsaRun, x, istable)
    T = Matrix{Float64}[]
    for j in istable
        s = _gsa_solve(r, x[j, :])
        s.info == 0 || _gsa_stop("invalid use of a N_-D array in indexed assignment")
        push!(T, _gsa_T(r, s))
    end
    _gsa_stack(T)
end

# ---------------------------------------------------------------------------------------------- monte_carlo_filtering_analysis.m
_gsa_cell(v) = Cell(Any[String(s) for s in v])
_gsa_table(r::GsaRun, title, head, labels, values, lw, vw, vp) =
    _df_dyntable(r.ws.options_, title, _gsa_cell(head), _gsa_cell(labels), values, lw, vw, vp)

"Smirnov tests of `x[ibeha, :]` against `x[inobeha, :]`, the correlations within both and their scatter figure."
function _gsa_mcf(r::GsaRun, x, ibeha, inobeha, o)
    names = o["names"]
    tex = r.tex ? o["tex"] : String[_gsa_escape(n) for n in names]
    proba, dproba = _gsa_univariate(x, ibeha, inobeha)
    ind = findall(<(o["pvalue_ks"]), proba)
    ind = ind[sortperm(proba[ind]; alg=MergeSort)]
    if !isempty(ind)
        println()
        head = ["Parameter", "d-stat", "p-value"]
        values = hcat(dproba[ind], proba[ind])
        _gsa_table(r, "Smirnov statistics in driving " * o["title"], head, names[ind], values, 3, 16, 3)
        r.tex && dyn_latex_table(r.m, "Smirnov statistics in driving " * replace(o["title"], "_" => "\\_"), o["name"], head, String.(tex[ind]),
                                 values, 3, 16, 6; caller="monte_carlo_filtering_analysis", header_cols_one=true, dir=joinpath(o["folder"], "latex"))
    end
    if length(ibeha) > 10 && length(inobeha) > 10
        c1 = _gsa_bivariate(r, x[ibeha, :], o, o["beha"], get(o, "beha_tex", o["beha"]))
        c2 = _gsa_bivariate(r, x[inobeha, :], o, o["nobeha"], get(o, "nobeha_tex", o["nobeha"]))
        ind = vcat(ind, setdiff(sort!(union(c1, c2)), ind))
    end
    if !isempty(ind) && _gsa_fig(r)
        println()
        xp = get(o, "xparam1", nothing)
        _gsa_scatter_mcf(r, x[ibeha, ind], x[inobeha, ind], tex[ind], "$(r.name)_$(o["name"])", o["folder"], o["figtitle"],
                         xp === nothing ? nothing : xp[ind])
    end
    ind
end

"`stability_mapping_bivariate.m`: the pairs with a significant correlation (the first of each pair, then the second)."
function _gsa_bivariate(r::GsaRun, x, o, case, case_tex)
    shift = size(x, 2) > r.np ? 0 : r.nshock
    alpha2, crit = Float64(o["alpha2"]), Float64(o["pvalue_corr"])
    c, p = _gsa_correlations(x)
    n = size(x, 2)
    first_, second = Int[], Int[]
    for j in 1:n, i in j+1:n                                   # the lower triangle, column by column
        if abs(c[i, j]) > alpha2 && p[i, j] < crit
            push!(first_, j); push!(second, i)
        end
    end
    if isempty(first_)
        println("\nNo correlation term with pvalue <$(_num2str(crit)) and |corr. coef.| >$(_num2str(alpha2)) found for $case")
        return Int[]
    end
    noprint = get(o, "noprint", false) || _gflag(r, "noprint")
    values = reshape(Float64[c[second[k], first_[k]] for k in eachindex(first_)], :, 1)
    if !noprint
        names = ["[$(r.plain[a+shift]),$(r.plain[b+shift])]" for (a, b) in zip(first_, second)]
        println()
        _gsa_table(r, "Correlation analysis for $case", ["Parameters", "corrcoef"], names, values, 0, 7, 3)
        if r.tex
            names = [replace("[$(r.tex_names[a+shift]),$(r.tex_names[b+shift])]", "\$" => "") for (a, b) in zip(first_, second)]
            dyn_latex_table(r.m, "Correlation analysis for $case_tex", replace("$(case)_corr", " " => "_"), ["Parameters", "corrcoef"], names,
                            values, 0, 7, 3; caller="stability_mapping_bivariate")
        end
    end
    vcat(first_, second)
end

# ---------------------------------------------------------------------------------------------- map_calibration.m
function _gsa_restrictions_cell(rows::Vector{EndoRestriction})
    isempty(rows) && return Matrix{Any}(undef, 0, 0)
    c = Matrix{Any}(undef, length(rows), 4)
    for (i, x) in enumerate(rows)
        c[i, 1], c[i, 2], c[i, 3], c[i, 4] = x.a, x.b, _grow(x.periods), [x.lo x.hi]
    end
    c
end
function _gsa_restrictions_rows(c)
    (c isa AbstractArray && !isempty(c)) || return EndoRestriction[]
    text(v) = v isa AbstractString ? String(v) : String(only(v))
    EndoRestriction[EndoRestriction(text(c[i, 1]), text(c[i, 2]), _gsa_vec(c[i, 3]), _gsa_vec(c[i, 4])[1], _gsa_vec(c[i, 4])[2]) for i in axes(c, 1)]
end

function _gsa_map_calibration(r::GsaRun)
    og, ns = r.og, r.nshock
    println("\nSensitivity analysis for calibration criteria")
    local x::Matrix{Float64}
    if og["ppost"] != 0
        x, kind = _gsa_posterior_draws(r), "post"
    else
        kind = og["pprior"] != 0 ? "prior" : "mc"
        lpmat, lpmat0 = _gsa_saved_sample(_gsa_load(r, _gsa_sample_file(r)))
        x = hcat(lpmat0, lpmat)
    end
    N = size(x, 1)
    er = _endo_restrictions(r.m)
    isempty(er) && _gsa_stop("moment_calibration and irf_calibration given in options_gsa need the blocks of the same name")
    path = joinpath(r.out, "$(r.name)_$(kind)_restrictions")               # the m-file gives no extension
    if og["load_stab"] == 0
        rows = (er.irf, er.moment)
        mats = [[fill(NaN, N, length(q.periods)) for q in rows[k]] for k in 1:2]
        codes = [zeros(N, length(mats[k])) for k in 1:2]
        keep, last_ = falses(N), 0
        for j in 1:N
            s = _gsa_solve(r, x[j, :])
            s.info == 0 || continue
            keep[j] = true
            last_ = j
            _, ii, im_, di, dm = _gsa_restrictions(r, s; data=true, restrict=!r.has_moments)
            for (k, code, data) in ((1, ii, di), (2, im_, dm))
                code === nothing && continue
                codes[k][j, :] = code[:, 1]
                for (i, v) in enumerate(data)
                    mats[k][i][j, :] = v[:, 2]
                end
            end
        end
        irestr = findall(keep)
        xmat = x[keep, :]
        println()
        codes = [size(c, 2) > 0 ? c[1:last_, :] : zeros(0, 0) for c in codes]
        cells = map(mats) do v
            c = Matrix{Any}(undef, length(v), 1)
            c[:, 1] = v
            c
        end
        _gsa_save(r, path, Pair{String,Any}["xmat" => xmat, "mat_irf" => cells[1], "mat_moment" => cells[2], "irestrictions" => _grow(irestr),
                  "indx_irf" => codes[1], "indx_moment" => codes[2],
                  "endo_prior_restrictions" => MatStruct("irf" => _gsa_restrictions_cell(er.irf), "moment" => _gsa_restrictions_cell(er.moment))])
    else
        d = _gsa_load(r, path)
        xmat, irestr = _garr(d["xmat"]), _gidx(d["irestrictions"])
        mats = [Matrix{Float64}[_garr(v) for v in vec(d["mat_$k"])] for k in ("irf", "moment")]
        codes = [_garr(d["indx_$k"]) for k in ("irf", "moment")]
        saved = d["endo_prior_restrictions"]
        rows = (_gsa_restrictions_rows(saved["irf"]), _gsa_restrictions_rows(saved["moment"]))
    end
    if !isempty(codes[1])
        println("\nDeleting old IRF calibration plots ...")
        _gsa_clean_calibration(r, kind, "irf")
        _gsa_map_restrictions(r, "irf", kind, rows[1], [v[irestr, :] for v in mats[1]], codes[1][irestr, :], xmat[:, ns+1:end],
                              r.plain[ns+1:end], r.tex ? r.tex_names[ns+1:end] : nothing)
    end
    if !isempty(codes[2])
        println("\nDeleting old MOMENT calibration plots ...")
        _gsa_clean_calibration(r, kind, "moment")
        rows_m = [EndoRestriction(q.a, q.b, sort(q.periods), q.lo, q.hi) for q in rows[2]]
        _gsa_map_restrictions(r, "moment", kind, rows_m, [v[irestr, :] for v in mats[2]], codes[2][irestr, :], xmat, r.est.names,
                              r.tex ? r.tex_names : nothing)
    end
    nothing
end

function _gsa_clean_calibration(r::GsaRun, kind, what)
    for ext in ("eps", "fig", "pdf", "svg")
        _gsa_clean(r, r.out, "$(r.name)_$(kind)_$(what)_calib*.$ext")
        _gsa_clean(r, r.out, "$(r.name)_$(kind)_$(what)_restrictions.$ext")
    end
    println("done !\n")
end

_gsa_f41(v) = isfinite(v) ? @sprintf("%4.1f", v) : lpad(isnan(v) ? "NaN" : v > 0 ? "Inf" : "-Inf", 4)

"One block of map_calibration.m: a panel per pair of variables, the share of the sample matching each restriction and its filtering."
function _gsa_map_restrictions(r::GsaRun, what, kind, rows, mats, codes, x, names, tex)
    irf = what == "irf"
    N = size(x, 1)
    width = maximum(length(q.a) for q in rows)
    pair = [String(rstrip(rpad(q.a, width) * q.b)) for q in rows]
    couples = sort(unique(pair))
    where_ = [findfirst(==(c), couples) for c in pair]
    n = length(couples)
    mine = [findall(==(k), where_) for k in 1:n]
    times = [reduce(vcat, [rows[i].periods for i in mine[k]]) for k in 1:n]
    single = [size(mats[i], 2) == 1 for i in eachindex(rows)]
    values = [reduce(hcat, [mats[i] for i in mine[k]]) for k in 1:n]
    code = [sum(codes[j, i] for i in mine[k]) for j in 1:size(codes, 1), k in 1:n]
    nrow = ceil(Int, sqrt(n))
    ncol = nrow * (nrow - 1) > n ? nrow - 1 : nrow
    f = _GsaFigure("$kind evaluation of $what restrictions", nrow, ncol)
    o = Dict{String,Any}("names" => names, "tex" => tex, "pvalue_ks" => r.og["pvalue_ks"], "pvalue_corr" => r.og["pvalue_corr"],
                         "alpha2" => r.og["alpha2_stab"], "folder" => r.out, "beha" => irf ? "IRF restriction" : "moment restriction",
                         "nobeha" => irf ? "NO IRF restriction" : "NO moment restriction")
    label = irf ? "IRF" : "MOMENT"
    function analysis(match, a, b, leg, aleg)
        i1, i2 = findall(match), findall(.!match)
        (isempty(i1) || isempty(i2)) && return
        _gsa_mcf(r, x, i1, i2, merge(o, Dict{String,Any}("name" => "$(kind)_$(what)_calib_$(a)_vs_$(b)_$(aleg)",
                 "figtitle" => "$kind $label Calib: Parameter(s) driving $a vs $b($leg)", "title" => "$a vs $b($leg)")))
    end
    for (i, q) in enumerate(rows)
        leg = aleg = _num2str(q.periods[1])
        if !single[i]
            leg, aleg = "$leg:$(_num2str(q.periods[end]))", aleg * (irf ? "-" : "_") * _num2str(q.periods[end])
        end
        if _gsa_fig(r) && length(times[where_[i]]) == 1
            k = where_[i]
            _gsa_shaded_cdf!(_gpanel!(f, k, "$(q.a) vs $(q.b)($leg)"), mats[i][:, end], q.lo, q.hi)
        end
        match = codes[:, i] .== 0
        @printf("%4.1f%% of the %s support matches %s %s vs %s(%s) inside [%s, %s]\n", count(match) / N * 100, kind, label, q.a, q.b, leg,
                _gsa_f41(q.lo), _gsa_f41(q.hi))
        analysis(match, q.a, q.b, leg, aleg)
    end
    for k in 1:n
        length(times[k]) <= 1 && continue
        t = irf ? times[k] : sort(times[k])
        a, b = rows[mine[k][1]].a, rows[mine[k][1]].b
        if _gsa_fig(r)
            band = zeros(length(t), 2)
            for i in mine[k], v in rows[i].periods, s in eachindex(t)
                t[s] == v && (band[s, 1] = rows[i].lo; band[s, 2] = rows[i].hi)
            end
            V = values[k]
            conf = Float64(_gopt(r, "mh_conf_sig", 0.9))
            pm = [posterior_moments(V[:, c], conf) for c in 1:size(V, 2)]
            env = [maximum(view(V, :, c)) for c in 1:size(V, 2)], [minimum(view(V, :, c)) for c in 1:size(V, 2)]
            ax, ay = _gsa_axis_limits(t), _gsa_axis_limits(vcat(env[1], env[2]))
            band = map(v -> v == Inf ? ay[2] : v == -Inf ? ay[1] : v, band)
            c = _gpanel!(f, k, "$a vs $b")
            push!(c, Curve(t, band[:, 1]; kind=:band, y2=band[:, 2], color=_GSA_SHADE))
            push!(c, Curve(t, env[1]; kind=:dashed, color=_GSA_BLACK), Curve(t, env[2]; kind=:dashed, color=_GSA_BLACK))
            push!(c, Curve(t, Float64[q[2] for q in pm]; color=_GSA_BLACK))
            for d in 1:9
                push!(c, Curve(t, Float64[q[5][d] for q in pm]; color=_GSA_BLACK))
            end
            push!(c, Curve([ax[1], ax[2]], [0.0, 0.0]; color=_GSA_RED))
        end
        if any(single[i] for i in mine[k])
            leg = "$(_num2str(t[1]))...$(_num2str(t[end]))"
            match = code[:, k] .== 0
            @printf("%4.1f%% of the %s support matches %s restrictions %s vs %s(%s)\n", count(match) / N * 100, kind, label, a, b, leg)
            analysis(match, a, b, leg, "ALL")
        end
    end
    if _gsa_fig(r)
        stem = _gsa_stem(r, r.out, "$(r.name)_$(kind)_$(what)_restrictions")
        _gsa_saveas(r, stem, f)
        _gsa_tex_loader(r, stem, "map_calibration.m", _gsa_textwidth(r) * min(n / ncol, 1), "$kind evaluation of $what restrictions",
                        "$(what)_restrictions:$kind")
    end
    println()
    nothing
end

# ---------------------------------------------------------------------------------------------- MATLAB lines
"`[H, prob, d] = gsa.smirnov_test(...)` and `gsa.run(M_, oo_, options_, bayestopt_, estim_params_, options_gsa)`."
function _register_gsa_functions!()
    PKG_FUNCS["gsa.smirnov_test"] = function (I, a, nout)
        2 <= length(a) <= 4 || merr("Invalid call to smirnov_test")
        x1, x2 = Float64.(vec(farr(a[1]))), Float64.(vec(farr(a[2])))
        h, p, d = smirnov_test(x1, x2, length(a) > 2 ? Float64(first(farr(a[3]))) : 0.05, length(a) > 3 ? Int(first(farr(a[4]))) : 0)
        Any[h, p, d][1:max(nout, 1)]
    end
    PKG_FUNCS["gsa.run"] = function (I, a, nout)
        (nout <= 0 && length(a) == 6) || merr("Invalid call to run")
        all(k -> a[k] isa MStruct, (1, 2, 3, 6)) || throw(Unsupported("gsa.run(M_, oo_, options_, bayestopt_, estim_params_, options_gsa) needs structs", "function"))
        ws = _pfo_ws(I)
        _apply_matlab_options!(ws)
        _gsa_check_fields(ws, a[6])
        og = Dict{String,Any}(String(k) => _gsa_value(a[6][k]) for k in keys(a[6]))
        saved = clone(ws.options_)
        given = clone(a[3])
        ws.options_._keys, ws.options_._vals = given._keys, given._vals
        try
            _gsa_run(ws, og, nothing)
        finally
            _gsa_restore!(ws.options_, saved)
        end
        Any[]
    end
    nothing
end
_register_gsa_functions!()
