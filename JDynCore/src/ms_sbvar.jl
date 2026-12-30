# Markov-switching structural BVARs: `ms_estimation`, `ms_simulation`, `ms_compute_mdd`, `ms_compute_probabilities`, `ms_irf`,
# `ms_forecast`, `ms_variance_decomposition`, `sbvar`, `svar_global_identification_check`, `load_flat_file` and the statements
# `markov_switching`, `svar`, `svar_identification`. See docs/MS_SBVAR.md.
#
# Ported from pydyn (pydyn/ms_sbvar/commands.py, pydyn/results_ms.py), which follows matlab/ms-sbvar/{initialize_ms_sbvar_options,
# ms_estimation,ms_simulation,ms_compute_mdd,ms_compute_probabilities,ms_irf,ms_forecast,ms_variance_decomposition,set_file_tags,
# set_ms_estimation_file,set_ms_simulation_file,clean_ms_*_files,reshape_ascii_*_data,load_flat_file,sbvar,msstart2,msstart_setup,
# svar_global_identification_check}.m of Dynare 7.2 (Copyright (C) 2011-2026 Dynare Team, GPL-3.0-or-later), and the MATLAB lines of
# MarkovSwitchingStatement, SvarStatement and SvarIdentificationStatement in the preprocessor's ComputingTasks.cc (Copyright (C)
# 2003-2026 Dynare Team, GPL-3.0-or-later); modified in 2026.
#
# The ms_* commands run Dynare's own C programs (ms_sbvar_files.jl). Dynare's faults corrected here are the ids `ms-...` of dynare_bugs.jl.

# `initialize_ms_sbvar_options.m`: the fields every ms_* command starts from (`drop` follows from `mh_replic`)
const _MS_DEFAULTS = Pair{String,Any}[
    "mh_file" => "", "free_param_file" => "", "output_file_tag" => "", "simulation_file_tag" => "", "create_init" => true,
    "coefficients_prior_hyperparameters" => [1.0, 1.0, 0.1, 1.2, 1.0, 1.0], "freq" => 4.0, "initial_subperiod" => 1.0, "final_subperiod" => "",
    "nlags" => 1.0, "cross_restrictions" => 0.0, "contemp_reduced_form" => 0.0, "bayesian_prior" => true, "alpha" => 1.0, "beta" => 1.0,
    "gsig2_lmdm" => 2500.0, "specification" => 2.0, "initial_year" => "", "final_year" => "", "convergence_starting_value" => 1e-3,
    "convergence_ending_value" => 1e-6, "convergence_increment_value" => 0.1, "max_iterations_starting_value" => 50.0,
    "max_iterations_increment_value" => 2.0, "max_block_iterations" => 100.0, "max_repeated_optimization_runs" => 10.0,
    "function_convergence_criterion" => 0.1, "parameter_convergence_criterion" => 0.1, "number_of_large_perturbations" => 5.0,
    "number_of_small_perturbations" => 5.0, "number_of_posterior_draws_after_perturbation" => 1.0, "max_number_of_stages" => 20.0,
    "random_function_convergence_criterion" => 0.1, "random_parameter_convergence_criterion" => 0.1, "mh_replic" => 10000.0,
    "thinning_factor" => 1.0, "drop" => 1000.0, "adaptive_mh_draws" => 30000.0, "save_draws" => false, "proposal_draws" => 100000.0,
    "use_mean_center" => false, "proposal_type" => 3.0, "proposal_lower_bound" => 0.1, "proposal_upper_bound" => 0.9,
    "filtered_probabilities" => false, "real_time_smoothed_probabilities" => false, "horizon" => 12.0, "percentiles" => [0.16, 0.5, 0.84],
    "parameter_uncertainty" => false, "shock_draws" => 10000.0, "shocks_per_parameter" => 10.0, "median" => 0.0, "regime" => 0.0,
    "regimes" => false, "forecast_data_obs" => 0.0, "error_bands" => true]

_ms_rep(ws) = _model_replicate_bugs(ws.model)

# ------------------------------------------------------------------------------------------------- options_.ms
_ms_opt(ws, name) = _getpath(ws.options_, "ms." * name, nothing)
_ms_unset(v) = v === nothing || (v isa Union{AbstractArray,AbstractString} && isempty(v))
function _ms_flag(ws, name)
    v = _ms_opt(ws, name)
    _ms_unset(v) && return false
    v isa AbstractString && return true
    (v isa AbstractArray ? first(v) : v) != 0
end
function _ms_number(ws, name, default=nothing)
    v = _ms_opt(ws, name)
    v === nothing && (v = default)
    (v === nothing || (v isa Union{AbstractArray,AbstractString} && isempty(v))) && return nothing
    (v isa Real || (v isa AbstractArray && length(v) == 1)) || _ms_err("options_.ms.$name must be a number")
    Float64(v isa AbstractArray ? first(v) : v)
end
function _ms_integer(ws, name, default=nothing, least=nothing)
    v = _ms_number(ws, name, default)
    v === nothing && return nothing
    (isinteger(v) && (least === nothing || v >= least)) ||
        _ms_err("options_.ms.$name must be an integer" * (least === nothing ? "" : " of at least $least"))
    Int(v)
end
_ms_put!(ws, name, v) = _setpath!(ws.options_, "ms." * name, v)
_ms_say(ws, x...) = _optb(ws, "noprint", false) || println(x...)

# the fields of options_.ms that default_option_values.m sets before it calls initialize_ms_sbvar_options
const _MS_GLOBALS = Pair{String,Any}["vlistlog" => nothing, "restriction_fname" => 0.0, "cross_restrictions" => 0.0, "contemp_reduced_form" => 0.0,
    "real_pseudo_forecast" => 0.0, "dummy_obs" => 0.0, "ncsk" => 0.0, "indxgforhat" => 1.0, "indxgimfhat" => 1.0, "indxestima" => 1.0,
    "indxgdls" => 1.0, "cms" => 0.0, "ncms" => 0.0, "eq_cms" => 1.0, "banact" => 1.0, "log_var" => nothing, "Qi" => nothing, "Ri" => nothing,
    "lower_cholesky" => 0.0, "upper_cholesky" => 0.0, "constants_exclusion" => 0.0]

"Put Dynare's global defaults (default_option_values.m, with `initialize_ms_sbvar_options`) into options_.ms where nothing has been set."
function _ms_globals!(ws)
    _ms_opt(ws, "file_tag") === nothing && _ms_put!(ws, "file_tag", ws.model.name)
    for (k, v) in _MS_GLOBALS
        _ms_opt(ws, k) === nothing && _ms_put!(ws, k, v === nothing ? zeros(0, 0) : v)
    end
    for (k, v) in _MS_DEFAULTS
        _ms_opt(ws, k) === nothing && _ms_put!(ws, k, v isa Vector{Float64} ? _row(v) : v)
    end
end

"`options_ = initialize_ms_sbvar_options(M_, options_)`."
function _ms_initialize!(ws)
    _ms_put!(ws, "file_tag", ws.model.name)
    for (k, v) in _MS_DEFAULTS
        _ms_put!(ws, k, v isa Vector{Float64} ? _row(v) : v)
    end
end

# ------------------------------------------------------------------------------------------------- tags and files
"Dynare's current folder: that of the .mod file."
_ms_path(ws, name...) = joinpath(ws.model.mod_dir, name...)

function _ms_tag(ws, name)
    t = _ms_opt(ws, name)
    _ms_unset(t) && return nothing
    (t isa AbstractString && occursin(r"^[^\s/\\]+$", t) && !(t in (".", ".."))) ||
        _ms_err("options_.ms.$name: '$t' cannot be a tag: it becomes part of file names that Dynare's C programs open in the current folder " *
                "(no space, no folder)")
    String(t)
end

"`set_file_tags.m`: `(file_tag, output_file_tag)`."
function _ms_tags(ws)
    ft = _ms_tag(ws, "file_tag")
    ft === nothing && _ms_err("options_.ms.file_tag is empty")
    _ms_tag(ws, "output_file_tag") === nothing && _ms_put!(ws, "output_file_tag", ft)
    ft, _ms_tag(ws, "output_file_tag")
end

_ms_delete(ws, names...) = for n in names
    p = _ms_path(ws, n)
    isfile(p) && rm(p)
    isdir(p) && !islink(p) && rm(p; recursive=true)
end
_ms_clean_estimation(ws, tag) = _ms_delete(ws, ("est_$(k)_$tag.out" for k in ("aux", "csminwel", "final", "flat_header", "flat", "free", "intermediate"))...,
                                           "est_final_$tag.out.tmp")
_ms_clean_folder(ws, tag, name) = _ms_delete(ws, joinpath(tag, name), joinpath(tag, "Output", name))

"`load(path, '-ascii')`."
function _ms_numbers(path)
    rows = Vector{Float64}[]
    for line in eachline(path)
        isempty(strip(line)) && continue
        push!(rows, [_ms_parse(w, path) for w in split(replace(line, ',' => ' '))])
    end
    (isempty(rows) || !allequal(length.(rows))) && _ms_err("load: unable to determine file format of '$(basename(path))'")
    Float64[rows[i][j] for i in eachindex(rows), j in eachindex(rows[1])]
end
function _ms_parse(w, path)
    x = tryparse(Float64, w)
    x !== nothing && return x
    l = lowercase(w)
    occursin("nan", l) && return NaN
    occursin("inf", l) && return startswith(l, "-") ? -Inf : Inf
    _ms_err("load: unable to determine file format of '$(basename(path))'")
end

"""
`set_ms_estimation_file.m`: the results of the estimation `tag` into `oo_.ms`. `new`: just estimated, so that the log densities stored there are of an earlier estimation and go, as in
Dynare.
"""
function _ms_estimation_file!(ws, tag; new::Bool=false)
    free, mat = "est_free_$tag.out", "$tag.mat"
    _ms_put!(ws, "free_param_file", free)
    isfile(_ms_path(ws, free)) || _ms_err("ERROR: Could not find free parameter file: $free")
    _ms_put!(ws, "VAR_parameters_file", mat)
    isfile(_ms_path(ws, mat)) || _ms_err("ERROR: Could not find VAR parameters file: $mat")
    d = mat_read(_ms_path(ws, mat))
    ms = get(ws.oo_, "ms", nothing)
    replicate = _ms_rep(ws)
    if !new && ms isa MStruct && (haskey(ms, "mueller_log_mdd") || haskey(ms, "bridged_log_mdd"))       # Dynare would lose a stored log density
        replicate = dynare_bug("ms-oo-replaced", replicate)
    end
    if replicate || new || !(ms isa MStruct)
        ws.oo_.ms = ms = MStruct()
    end
    replicate || (ms["maxparams"] = _col(vec(permutedims(_ms_numbers(_ms_path(ws, free))))[3:end]))
    for k in ("A0", "Aplus", "Zeta", "Q")
        ms[k] = d[k]
    end
    nothing
end

"`set_ms_simulation_file.m`: the tag of the posterior draws."
function _ms_simulation_file!(ws, ft)
    _ms_tag(ws, "simulation_file_tag") === nothing && _ms_put!(ws, "simulation_file_tag", ft)
    st = _ms_tag(ws, "simulation_file_tag")
    _ms_put!(ws, "mh_file", "simulation_$st.out")
    isfile(_ms_path(ws, "simulation_$st.out")) || _ms_err("ERROR: Could not find Metropolis Hastings file: simulation_$st.out")
    st
end

"The files of the tags that a C program may read: name => path; `draws`: tag => the tag whose posterior draws it gets."
function _ms_inputs(ws, tags...; draws=())
    out = Pair{String,String}[]
    for t in tags
        for n in ("init_$t.dat", "matlab_$t.prn", "$(t)_markov_file.dat",
                  ("est_$(k)_$t.out" for k in ("final", "intermediate", "free", "flat", "aux", "csminwel", "flat_header"))...)
            isfile(_ms_path(ws, n)) && push!(out, n => _ms_path(ws, n))
        end
    end
    for (t, source) in draws
        push!(out, "simulation_$t.out" => _ms_path(ws, "simulation_$source.out"))
    end
    out
end

"The seed of the C programs. They take 0, Dynare's default, for \"seed at random\"; 5489 is the default of `std::mt19937`."
function _ms_seed(ws)
    v = _getpath(ws.options_, "DynareRandomStreams.seed", 0)
    v isa AbstractArray && (v = isempty(v) ? 0 : first(v))
    v isa AbstractString && (v = tryparse(Float64, v))
    (v isa Real && isfinite(v)) || _ms_err("options_.DynareRandomStreams.seed must be a number")
    v = trunc(Int, v)
    v == 0 && !dynare_bug("ms-seed-zero", _ms_rep(ws)) ? 5489 : v
end

"""
`ms_sbvar_command_line`: run the program and move what it wrote to its place. `args`: names and values in Dynare's order (a value
`nothing`: a flag); `keep`: files of the scratch folder that must be there afterwards.
"""
function _ms_command_line(ws, kind, ft, fto, args, sources; folder=nothing, keep=String[])
    words = String["-$kind", "-seed", _ms_str(_ms_seed(ws))]
    folder === nothing || append!(words, ("-do", folder))
    append!(words, ("-ft", ft, "-fto", fto))
    for (name, v) in args
        push!(words, "-$name")
        v === nothing || append!(words, v isa AbstractVector ? _ms_str.(v) : [v isa AbstractString ? String(v) : _ms_str(v)])
    end
    _ms_scratch(sources) do d
        folder === nothing || mkpath(joinpath(d, folder))
        for (n, _) in sources                       # an old time on the copies, so that a file the program rewrites shows
            _ms_backdate(joinpath(d, n))
        end
        before = Dict(n => mtime(joinpath(d, n)) for (n, _) in sources)
        last_ = _ms_run(_MS_COMMAND, words, d, !_optb(ws, "noprint", false))
        for n in keep
            (isfile(joinpath(d, n)) && filesize(joinpath(d, n)) > 0) ||
                _ms_err("ms_sbvar_command_line -$kind wrote no $(basename(n))" * (isempty(last_) ? "" : ": " * join(last_, " | ")))
        end
        for (root, _, files) in walkdir(d), f in files
            p = joinpath(root, f)
            n = replace(relpath(p, d), '\\' => '/')
            (haskey(before, n) && mtime(p) == before[n]) && continue
            to = _ms_path(ws, n)
            mkpath(dirname(to))
            mv(p, to; force=true)
        end
    end
    nothing
end

_ms_str(x) = _num2str(Float64(x))

"Give a file the time of 2001 (portable: `utime` through libuv)."
function _ms_backdate(path)
    f = Base.Filesystem.open(path, Base.Filesystem.JL_O_WRONLY)
    try
        Base.Filesystem.futime(f, 1.0e9, 1.0e9)
    finally
        close(f)
    end
end

# ------------------------------------------------------------------------------------------------- the model
"The observed variables, in the order of the data."
_ms_names(ws) = isempty(ws.model.varobs) ? _ms_err("MS-SBVAR: the observed variables are missing (varobs)") : String.(ws.model.varobs)

"The names on the figures for the variables 1, 2, ...: those of the data; Dynare's are in the order of the var statement."
function _ms_labels(ws)
    names, obs = String.(ws.model.endo_names), _ms_names(ws)
    length(names) == length(obs) && names != obs && dynare_bug("ms-labels-variable-order", _ms_rep(ws)) ? names : obs
end

"The elements of a struct array."
_ms_elements(v) = v isa MStruct ? [v] : v isa SArray ? v.items : MStruct[]

"`options_.ms.ms_chain`, with the transitions each chain allows."
function _ms_chains(ws)
    out, limits, free = MsChain[], Vector{Vector{Float64}}[], Bool[]
    for (i, c) in enumerate(_ms_elements(_ms_opt(ws, "ms_chain")))
        regimes = _ms_elements(get(c, "regime", nothing))
        isempty(regimes) && _ms_err("Chain $i does not feature any regime states. Did you forget to specify them?")
        durations = map(regimes) do r
            d = get(r, "duration", nothing)
            (d isa Real || (d isa AbstractArray && !isempty(d))) || _ms_err("Chain $i: a regime has no duration")
            Float64(d isa AbstractArray ? first(d) : d)
        end
        which(f) = begin
            v = get(c, f, nothing)
            eq = v isa MStruct ? get(v, "equations", nothing) : nothing
            eq isa AbstractString ? (eq == "ALL" ? :all : Int[]) : eq === nothing ? Int[] : eq isa Real ? [Int(eq)] : Int.(vec(eq))
        end
        r = get(c, "restrictions", nothing)
        rows = r === nothing ? [] : r isa Cell ? vec(r.items) : [r]
        push!(limits, [Float64.(vec(x)) for x in rows if x isa AbstractArray && length(x) == 3])
        push!(free, r isa Cell && isempty(r.items))
        push!(out, MsChain(durations, which("svar_coefficients"), which("svar_variances"), nothing))
    end
    isempty(out) && _ms_err("options_.ms.ms_chain is missing: declare a Markov chain with markov_switching")
    _ms_transitions!(ws, out, limits, free)
    out
end

"""
The transitions each chain allows. Without restrictions: Dynare's matrix (only to a neighbouring regime, up and down equally likely; Sims, Waggoner and
Zha, 2006, equation 2), in both modes. `limits`: the rows of `markov_switching(restrictions=)` of each chain; `free`: the chains whose restrictions are an
empty cell.
"""
function _ms_transitions!(ws, chains::Vector{MsChain}, limits, free)
    if any(!isempty, limits) || any(free)
        corrected = [MsChain(c.durations, c.coefficients, c.variances, nothing) for c in chains]
        refused = nothing
        try
            for (c, rows, open) in zip(corrected, limits, free)
                (!isempty(rows) || open) && _ms_restrict!(c, rows)
            end
        catch e                                                          # what the C programs cannot do
            e isa ModelError || rethrow()
            refused = e
        end
        if (refused !== nothing || _ms_markov_file(corrected, 1, 1) != _ms_markov_file(chains, 1, 1)) && !dynare_bug("ms-transition-restrictions", _ms_rep(ws))
            refused === nothing || throw(refused)
            for (c, new) in zip(chains, corrected)
                c.targets = new.targets
            end
        end
    end
    any(length(c.durations) > 2 && isempty(rows) && !open for (c, rows, open) in zip(chains, limits, free)) &&
        warn_once(ws.model, "markov_switching without restrictions, three regimes or more: a regime can only be followed by itself or a neighbouring " *
                            "regime (1 by 2, not by 3), up and down with equal probabilities. This is deliberate (Sims, Waggoner and Zha, FRB Atlanta " *
                            "WP 2006-22, equation 2), though Dynare's manual does not say it. For a free transition matrix put the line  " *
                            "options_.ms.ms_chain(1).restrictions = {};  after markov_switching (ignored with replicate_dynare_bugs)")
    nothing
end

"The number of combinations of the regimes of all chains."
_ms_regimes(ws) = prod(length(c.durations) for c in _ms_chains(ws))

function _ms_cells(ws, name)
    v = _ms_opt(ws, name)
    (v isa Cell && !isempty(v.items)) || return nothing
    Matrix{Float64}[isempty(x) ? zeros(0, 0) : x isa Real ? fill(Float64(x), 1, 1) : Matrix{Float64}(x isa AbstractVector ? reshape(x, 1, :) : x)
                    for x in vec(v.items)]
end

"`Qi` and `Ri` with their columns in the order of the data (Dynare leaves them in the order of the var statement)."
function _ms_ordered(ws, Q, R, nvar)
    var, obs = String.(ws.model.endo_names), _ms_names(ws)
    var == obs && return Q, R
    if sort(var) != sort(obs)
        warn_once(ws.model, "svar_identification: the restrictions number the variables in the order of the var statement ($(join(var, ' '))) and the data " *
                            "are those of varobs ($(join(obs, ' '))), another set: they are not matched")
        return Q, R
    end
    at = Int[findfirst(==(v), var) for v in obs]
    padded(M) = isempty(M) ? M : hcat(M, zeros(size(M, 1), mod(-size(M, 2), nvar)))
    columns(M) = isempty(M) ? M : padded(M)[:, [b * nvar + j for b in 0:cld(size(M, 2), nvar)-1 for j in at]]
    Q2, R2 = columns.(Q), columns.(R)
    changed = padded.(Q) != Q2 || padded.(R) != R2
    changed && dynare_bug("ms-restrictions-variable-order", _ms_rep(ws)) ? (Q, R) : (Q2, R2)
end

"`feval(options_.ms.restriction_fname, ...)` as a function giving `(U, V)`."
function _ms_restrictions(ws, nvar, nlags)
    constants = _ms_flag(ws, "constants_exclusion")
    Q, R = _ms_cells(ws, "Qi"), _ms_cells(ws, "Ri")
    upper, lower = _ms_flag(ws, "upper_cholesky"), _ms_flag(ws, "lower_cholesky")
    upper && lower && _ms_err("Upper Cholesky and lower Cholesky decomposition can't be requested at the same time!")
    name = upper ? "upper_cholesky" : lower ? "lower_cholesky" : Q !== nothing && R !== nothing ? "exclusions" : _ms_opt(ws, "restriction_fname")
    name in ("upper_cholesky", "lower_cholesky") && return () -> _ms_cholesky_restrictions(nvar, nlags, constants, name == "upper_cholesky")
    if name == "exclusions" && Q !== nothing && R !== nothing
        return () -> _ms_exclusions(nvar, nlags, _ms_ordered(ws, Q, R, nvar)..., constants)[1:2]
    end
    () -> name isa AbstractString && !isempty(name) ?
        _ms_err("restriction_fname = $name: a restriction function of your own is not supported (JDyn has upper_cholesky, lower_cholesky and " *
                "exclusions)") :
        _ms_err("feval: FUNC must be a string or a function handle (no identifying restrictions: use the svar_identification block)")
end

"`(data, freq, first (year, subperiod), last (year, subperiod))`."
function _ms_data(ws)
    name = _getpath(ws.options_, "datafile", "")
    (name isa AbstractString && !isempty(name)) || _ms_err("MS-SBVAR: the datafile option is missing")
    data = _bv_data(ws)                                               # read_variables (src/bvar.jl)
    freq, year, sub = _ms_integer(ws, "freq", 4), _ms_integer(ws, "initial_year"), _ms_integer(ws, "initial_subperiod", 1)
    last_ = _ms_sample_dates(size(data, 1), freq, year, sub, _ms_integer(ws, "final_year"), _ms_integer(ws, "final_subperiod"))
    data, freq, (year, sub), last_
end

function _ms_hyperparameters(ws)
    mu = _ms_opt(ws, "coefficients_prior_hyperparameters")
    (mu isa AbstractArray && length(mu) == 6) ||
        _ms_err("When specifying the coefficients_prior_hyperparameters, you must pass a vector of 6 numbers")
    Float64.(vec(mu))
end

_ms_refuse_cross(ws) = _ms_flag(ws, "cross_restrictions") && !_ms_flag(ws, "contemp_reduced_form") &&
    _ms_err("cross_restrictions: Dynare 7.2 stops with an error for every model (no identification file gives the cross restrictions, and " *
            "ms_sbvar_setup.m uses the undefined Fhat); there is nothing to reproduce")

"The constant-parameter estimate that both `ms_estimation` and `sbvar` start from."
function _ms_constant_estimate(ws, z, freq, rng)
    nlags = _ms_integer(ws, "nlags", 1, 1)
    _ms_estimate(z, nlags, freq, _ms_hyperparameters(ws), _ms_restrictions(ws, size(z, 2), nlags), _ms_flag(ws, "bayesian_prior"),
                 _ms_flag(ws, "contemp_reduced_form"), rng, !_optb(ws, "noprint", false))
end

# ------------------------------------------------------------------------------------------------- ms_estimation.m
const _MS_OPTIMIZER_OPTIONS = (
    ("cb", "convergence_starting_value"), ("ce", "convergence_ending_value"), ("ci", "convergence_increment_value"),
    ("ib", "max_iterations_starting_value"), ("ii", "max_iterations_increment_value"), ("mb", "max_block_iterations"),
    ("repeat_max", "max_repeated_optimization_runs"), ("repeat_tol_obj", "function_convergence_criterion"),
    ("repeat_tol_parms", "parameter_convergence_criterion"), ("random", "number_of_large_perturbations"),
    ("random_small", "number_of_small_perturbations"), ("random_small_ndraws", "number_of_posterior_draws_after_perturbation"),
    ("random_max", "max_number_of_stages"), ("random_tol_obj", "random_function_convergence_criterion"),
    ("random_tol_parms", "random_parameter_convergence_criterion"))

function _ms_estimation!(ws, rng)
    _ms_say(ws, "MS-SBVAR Estimation")
    ft, fto = _ms_tags(ws)
    _ms_program(_MS_COMMAND); _ms_program(_MS_INIT)                   # before any file is deleted
    if _ms_flag(ws, "create_init")
        made = _ms_create_init(ws, ft, fto, rng)
        _ms_delete(ws, "init_$ft.dat", "matlab_$ft.prn", "$(ft)_markov_file.dat")
        for (name, text) in made
            write(_ms_path(ws, name), text)
        end
        _ms_clean_estimation(ws, ft)
        _ms_clean_estimation(ws, fto)
    else
        all(n -> isfile(_ms_path(ws, n)), ("init_$ft.dat", "matlab_$ft.prn", "$(ft)_markov_file.dat")) ||
            _ms_err("You must run ms_estimation without no_create_init as you are missing an initialization file it needs.")
        ft != fto && _ms_clean_estimation(ws, fto)
    end
    o = Any[(c, _ms_number(ws, n)) for (c, n) in _MS_OPTIMIZER_OPTIONS]
    _ms_command_line(ws, "estimate", ft, fto, o, _ms_inputs(ws, ft); keep=["est_final_$fto.out", "est_free_$fto.out", "$fto.mat"])
    _ms_estimation_file!(ws, fto; new=true)
end

"`ms_sbvar_setup.m`: the three initialisation files, name => text."
function _ms_create_init(ws, ft, fto, rng)
    _ms_refuse_cross(ws)
    data, freq, first_, last_ = _ms_data(ws)
    freq in (4, 12) || _ms_err("data must be monthly or quarterly! (freq = 4 or 12)")
    z = _ms_sample(data, freq, first_..., last_...)
    _ms_flag(ws, "bayesian_prior") ||
        _ms_err("'H0multi' undefined (ms_estimation(no_bayesian_prior): Dynare 7.2 stops there, its C programs need the prior)")
    chains = _ms_chains(ws)
    est = _ms_constant_estimate(ws, z, freq, rng)
    nlags = _ms_integer(ws, "nlags")
    text = _ms_matlab_file(est, nlags, _ms_number(ws, "alpha"), _ms_number(ws, "beta"), _ms_number(ws, "gsig2_lmdm"),
                           _ms_integer(ws, "specification"))
    markov = _ms_markov_file(chains, size(z, 2), nlags)
    init = _ms_scratch(Pair{String,String}[]) do d
        write(joinpath(d, "matlab.prn"), text)
        write(joinpath(d, "markov.dat"), markov)
        out = _ms_run(_MS_INIT, ["matlab.prn", "markov.dat", ft], d, !_optb(ws, "noprint", false))
        f = joinpath(d, "init_$ft.dat")
        isfile(f) || _ms_err("ms_sbvar_create_init_file wrote no initialization file" * (isempty(out) ? "" : ": " * join(out, " | ")))
        read(f, String)
    end
    # ms_sbvar_setup.m names its two files after the output tag, which is what a later no_create_init run looks for when both agree
    ["matlab_$fto.prn" => text, "$(fto)_markov_file.dat" => markov, "init_$ft.dat" => init]
end

# ------------------------------------------------------------------------------------------------- ms_simulation.m
function _ms_simulation!(ws)
    _ms_say(ws, "MS-SBVAR Simulation")
    ft, fto = _ms_tags(ws)
    _ms_program(_MS_COMMAND)
    _ms_delete(ws, ("$(k)_$fto.out" for k in ("simulation", "simulation_info", "draws_test", "draws_header"))...)
    _ms_estimation_file!(ws, ft)
    o = Any[("ndraws", _ms_number(ws, "mh_replic")), ("burnin", _ms_number(ws, "drop")), ("thin", _ms_number(ws, "thinning_factor")),
            ("mh", _ms_number(ws, "adaptive_mh_draws"))]
    _ms_flag(ws, "save_draws") && push!(o, ("flat", nothing))
    _ms_command_line(ws, "simulate", ft, fto, o, _ms_inputs(ws, ft); keep=["simulation_$fto.out"])
end

# ------------------------------------------------------------------------------------------------- ms_compute_mdd.m
"""
The Muller and Bridge log marginal data densities in `mdd_t<k>_<tag>.out` (-1 where none is found). `positive_only`: read with the regular expression of
`ms_compute_mdd.m`, which knows neither a minus sign nor a negative exponent.
"""
function _ms_log_densities(text, positive_only::Bool=false)
    number = positive_only ? "(\\d+.\\d+e\\+\\d+)" : "([-+]?(?:\\d+\\.\\d+(?:e[-+]?\\d+)?|inf|nan))"
    map(("Muller", "Bridge")) do who
        found = collect(eachmatch(Regex(who * " \\w+\\(\\w+\\) = " * number), text))
        isempty(found) ? -1.0 : something(tryparse(Float64, found[end].captures[1]), NaN)
    end
end

function _ms_compute_mdd!(ws)
    _ms_say(ws, "MS-SBVAR Marginal Data Density")
    ft, fto = _ms_tags(ws)
    _ms_program(_MS_COMMAND)
    kind = _ms_integer(ws, "proposal_type")
    1 <= kind <= 6 || _ms_err("ms_compute_mdd: unknown proposal_type $kind (1 to 5)")
    mdd = "mdd_t$(kind)_$fto.out"
    _ms_delete(ws, mdd, "proposal_t$(kind)_$fto.out")
    _ms_estimation_file!(ws, ft)
    st = _ms_simulation_file!(ws, ft)
    o = Any[("pf", "simulation_$st.out"), ("d", _ms_number(ws, "proposal_draws")), ("pt", kind), ("l", _ms_number(ws, "proposal_lower_bound")),
            ("h", _ms_number(ws, "proposal_upper_bound"))]
    if _ms_flag(ws, "use_mean_center")
        push!(o, ("use_mean", nothing))                                     # the program knows -mean: Dynare's flag does nothing
        dynare_bug("ms-mean-center-ignored", _ms_rep(ws)) || push!(o, ("mean", nothing))
    end
    written = st                                                            # the program writes under the simulation tag, unless it is told another
    if fto != st && !dynare_bug("ms-mdd-output-tag", _ms_rep(ws))
        push!(o, ("outtag", fto))
        written = fto
    end
    written != fto && _ms_delete(ws, "mdd_t$(kind)_$written.out", "proposal_t$(kind)_$written.out")
    _ms_command_line(ws, "mdd", st, fto, o, _ms_inputs(ws, st; draws=(st => st,)); keep=["mdd_t$(kind)_$written.out"])
    if isfile(_ms_path(ws, mdd))
        text = read(_ms_path(ws, mdd), String)
        muller, bridge = _ms_log_densities(text)
        theirs = _ms_log_densities(text, true)
        !isequal((muller, bridge), theirs) && dynare_bug("ms-mdd-negative", _ms_rep(ws)) && ((muller, bridge) = theirs)
        _setpath!(ws.oo_, "ms.mueller_log_mdd", muller)
        _setpath!(ws.oo_, "ms.bridged_log_mdd", bridge)
    end
    nothing
end

# ------------------------------------------------------------------------------------------------- ms_compute_probabilities.m
function _ms_compute_probabilities!(ws)
    _ms_say(ws, "MS-SBVAR Compute Regime Probabilities")
    ft, fto = _ms_tags(ws)
    _ms_program(_MS_COMMAND)
    chains = _ms_chains(ws)
    _ms_delete(ws, ("$(k)_$fto.out" for k in ("smoothed", "filtered", "real_time_smoothed"))..., joinpath(fto, "Output", "Probabilities"))
    _ms_estimation_file!(ws, ft)
    kind = _ms_flag(ws, "filtered_probabilities") ? "filtered" :
           _ms_flag(ws, "real_time_smoothed_probabilities") ? "real_time_smoothed" : "smoothed"
    name = "$(kind)_$fto.out"
    _ms_command_line(ws, "probabilities", ft, fto, Any[(kind, nothing)], _ms_inputs(ws, ft); keep=[name])
    kind == "real_time_smoothed" || _ms_probability_figures(ws, _ms_numbers(_ms_path(ws, name)), [length(c.durations) for c in chains], fto)
    nothing
end

# ------------------------------------------------------------------------------------------------- ms_irf.m, ms_forecast.m, ms_variance_decomposition.m
"The common part of the three commands: options, run, and the files of the regimes asked for: `(tag, folder, percentiles, [file => regime])`."
function _ms_after(ws, title, folder, kind, extra, percentiles::Bool)
    _ms_say(ws, title)
    ft, fto = _ms_tags(ws)
    _ms_program(_MS_COMMAND)
    n = length(_ms_names(ws))
    n != length(ws.model.endo_names) &&
        _ms_err("the model has $(length(ws.model.endo_names)) endogenous and $n observed variables: ms_irf, ms_forecast and " *
                "ms_variance_decomposition need all of them observed")
    _ms_integer(ws, "horizon", 12, 1)
    _ms_estimation_file!(ws, ft)
    _ms_clean_folder(ws, fto, folder)
    where_ = "$fto/$folder"
    o = Any[("horizon", _ms_number(ws, "horizon")), ("thin", _ms_number(ws, "thinning_factor")), extra...]
    regime = _ms_integer(ws, "regime", 0, 0)
    filtered = kind != "forecast" && _ms_flag(ws, "filtered_probabilities")
    if _ms_flag(ws, "regimes")
        push!(o, ("regimes", nothing))
        runs = ["regime_$i" for i in 0:_ms_regimes(ws)-1]
    elseif regime != 0
        regime > _ms_regimes(ws) && _ms_err("regime = $regime: there are $(_ms_regimes(ws)) regimes")
        push!(o, ("regime", regime - 1))
        runs = ["regime_$(regime - 1)"]
    else
        filtered && push!(o, ("filtered", nothing))
        runs = [filtered ? "filtered" : "ergodic"]
    end
    draws = ()
    if _ms_flag(ws, "parameter_uncertainty")
        st = _ms_simulation_file!(ws, ft)
        # the program reads the draws of file_tag: it gets those of simulation_file_tag under that name
        source = st != ft && dynare_bug("ms-simulation-tag-ignored", _ms_rep(ws)) ? ft : st
        isfile(_ms_path(ws, "simulation_$source.out")) ||
            _ms_err("Unable to open posterior draws file: simulation_$source.out (Dynare 7.2 checks that the file of simulation_file_tag is " *
                    "there and then reads the one of file_tag)")
        draws = (ft => source,)
        push!(o, ("parameter_uncertainty", nothing), ("shocks_per_parameter", _ms_number(ws, "shocks_per_parameter")))
    else
        push!(o, ("shocks_per_parameter", _ms_number(ws, "shock_draws")))
    end
    sz = 1
    if percentiles
        v = _ms_opt(ws, "percentiles")
        p = _ms_flag(ws, "median") && kind != "variance_decomposition" ? [0.5] : v isa Real ? [Float64(v)] :
            v isa AbstractArray ? Float64.(vec(v)) : Float64[]
        (!isempty(p) && all(x -> 0 < x < 1, p)) || _ms_err("options_.ms.percentiles must lie between 0 and 1")
        sz = length(p)
        push!(o, ("percentiles", Float64[sz; p]))
    end
    stem = kind == "ir" ? "ir_percentiles_" : kind == "forecast" ? "forecasts_percentiles_" :
           percentiles ? "var_decomp_percentiles_" : "var_decomp_mean_"
    files = [stem * (kind == "forecast" && r == "ergodic" ? "" : r * "_") * fto * ".out" for r in runs]
    _ms_command_line(ws, kind, ft, fto, o, _ms_inputs(ws, ft; draws=draws); folder=where_, keep=["$where_/$f" for f in files])
    fto, where_, sz, [_ms_path(ws, where_, f) => r for (f, r) in zip(files, runs)]
end

"`reshape_ascii_*_data.m`: horizon by columns for one percentile, else percentiles by horizon by columns."
function _ms_table(ws, file, sz, columns, rows=nothing)
    h = _ms_integer(ws, "horizon")
    a = _ms_numbers(file)
    rows === nothing && (rows = h)
    (size(a, 2) < columns || size(a, 1) < rows * sz) &&
        _ms_err("$(basename(file)) holds a $(size(a, 1))x$(size(a, 2)) table where $(rows * sz)x$columns is needed")
    sz <= 1 && return a
    out = zeros(sz, rows, columns)
    for j in 1:sz
        out[j, :, :] = a[rows*(j-1)+1:rows*j, 1:columns]
    end
    out
end

_ms_save(ws, where_, name, variable, value) = mat_write(_ms_path(ws, where_, name), Dict{String,Any}(variable => value))
_ms_regime_of(r) = startswith(r, "regime_") ? r[8:end] : nothing

function _ms_irf!(ws, varlist=String[])
    bad = [v for v in varlist if !(v in ws.model.endo_names)]
    isempty(bad) || _ms_err("$(bad[1]) isn't and endogenous variable")
    fto, where_, sz, runs = _ms_after(ws, "MS-SBVAR Impulse Response Function", "IRF", "ir", (), true)
    n = length(_ms_names(ws))
    for (file, r) in runs
        data = _ms_table(ws, file, sz, n * n)
        i = _ms_regime_of(r)
        _ms_save(ws, where_, i === nothing ? "irf.mat" : "irf_regime_$i.mat", "irf_data", data)
        title = i === nothing ? "Impulse Response $(uppercasefirst(r))" :
                "Impulse Response$(_ms_flag(ws, "regimes") ? "s" : ""), Regime $(parse(Int, i) + 1)"
        !isempty(varlist) && dynare_bug("ms-irf-variable-list", _ms_rep(ws)) && _ms_err("'var_list' undefined (plot_ms_irf.m: Dynare 7.2 stops when ms_irf has a list of variables; the results " *
                                    "are in $where_)")
        _ms_panel_figures(ws, data, title, fto, "IRF", "shock from", varlist)
    end
end

function _ms_forecast!(ws)
    d = _ms_integer(ws, "forecast_data_obs", 0, 0)
    fto, where_, sz, runs = _ms_after(ws, "MS-SBVAR Forecasts", "Forecast", "forecast", (("nodate", nothing), ("data", d)), true)
    n = length(_ms_names(ws))
    for (file, r) in runs
        # the program writes the data rows as well; Dynare cuts the percentiles without them
        data = _ms_table(ws, file, sz, n, d > 0 && sz > 1 && dynare_bug("ms-forecast-data-rows", _ms_rep(ws)) ? nothing : _ms_integer(ws, "horizon") + d)
        i = _ms_regime_of(r)
        _ms_save(ws, where_, i === nothing ? "forecast.mat" : "forecast_regime_$i.mat", "forecast_data", data)
        title = i === nothing ? "Forecast" : "Forecast, Regime$(_ms_flag(ws, "regimes") ? "s" : "") $(parse(Int, i) + 1)"
        _ms_forecast_figures(ws, data, title, fto, i)
    end
end

function _ms_variance_decomposition!(ws)
    bands = _ms_flag(ws, "error_bands")
    fto, where_, sz, runs = _ms_after(ws, "MS-SBVAR Variance Decomposition", "Variance_Decomposition", "variance_decomposition", (), bands)
    n = length(_ms_names(ws))
    for (file, r) in runs
        data = _ms_table(ws, file, sz, n * n)
        i = _ms_regime_of(r)
        _ms_save(ws, where_, i === nothing ? "variance_decomposition.mat" : "variance_decomposition_regime_$i.mat", "vd_data", data)
        title = i === nothing ? "Variance Decomposition $(uppercasefirst(r))" : "Variance Decomposition, Regime $(parse(Int, i) + 1)"
        ndims(data) == 3 ? _ms_panel_figures(ws, data, title, fto, "Variance_Decomposition", "contribution to") :
                           _ms_area_figures(ws, data, title, fto, i)
    end
end

# ------------------------------------------------------------------------------------------------- svar_global_identification_check.m
function _ms_global_identification!(ws, rng)
    name = _ms_opt(ws, "restriction_fname")
    if (_ms_flag(ws, "upper_cholesky") || _ms_flag(ws, "lower_cholesky")) && !(name in ("upper_cholesky", "lower_cholesky")) &&
       !dynare_bug("ms-check-with-cholesky", _ms_rep(ws))
        name = "upper_cholesky"
    end
    if name isa AbstractString && name in ("upper_cholesky", "lower_cholesky")
        _ms_say(ws, "\nSBVAR: Cholesky identification is always identified\n")
        return true
    end
    Q, R, n = _ms_cells(ws, "Qi"), _ms_cells(ws, "Ri"), length(_ms_names(ws))
    (Q === nothing || R === nothing) &&
        _ms_err("matrix cannot be indexed with { (svar_global_identification_check reads the exclusions of the svar_identification block; " *
                "Dynare 7.2 does not look for upper_cholesky or lower_cholesky there)")
    Q, R = _ms_ordered(ws, Q, R, n)
    ok = _ms_globally_identified(n, _ms_integer(ws, "nlags", 1, 0), Q, R, rng)
    _ms_say(ws, ok ? "\nThe sufficient condition for SBVAR identification is met\n" :
                     "\nWARNGING: The sufficient condition for SBVAR identification is not met\n")
    ok
end

# ------------------------------------------------------------------------------------------------- sbvar.m, ms_mardd.m, msstart2.m
const _MS_NEVER = (("cms", "conditions on future shocks"), ("ncsk", "conditions on shocks"), ("dummy_obs", "dummy observations in the sample"),
                   ("real_pseudo_forecast", "pseudo real time forecasts"))

"""
`sbvar`: returns what `msstart2.m` and `ms_mardd.m` compute (Dynare keeps it in the workspace of the function), also left in
`ws.state[:sbvar]`.
"""
function _ms_sbvar!(ws, rng)
    _ms_delete(ws, "outm.mat", "outactqmygdata.prn", "outdata_a0dp_const.mat", "outyrqm.prn")
    for (k, what) in _MS_NEVER
        _ms_flag(ws, k) && _ms_err("sbvar($k): $what: Dynare 7.2 stops with an error in msstart2.m; there is nothing to reproduce")
    end
    _ms_flag(ws, "indxestima") || _ms_err("You must set IxEstima=1 in msstart to run this program")
    data, freq, first_, last_ = _ms_data(ws)
    years = Int(trunc(_optf(ws, "forecast", 0)))
    years == 0 && (years = 4)
    freq in (1, 4, 12) || _ms_err("Error: this code is only good for monthly/quarterly/yearly data!!!")
    _ms_refuse_cross(ws)
    z = _ms_sample(data, freq, first_..., last_...)
    names, n = _ms_names(ws), size(z, 2)
    logs = _ms_logs(ws, names)
    table = hcat(_ms_calendar(freq, first_, last_), z)
    start = first_[2] == 1 ? first_ : (first_[1] + 1, 1)
    annual, by_period = _ms_growth_tables(table, freq, logs, start, last_)
    write(_ms_path(ws, "outactqmygdata.prn"), join(join((_ms_fmt(" %.8e", v) for v in view(by_period, i, :))) * "\n" for i in axes(by_period, 1)))
    rows = join(_ms_fmt("%4.0f %2.0f", annual[i, 1], annual[i, 2]) * join(_ms_fmt(" %8.3f", v) for v in annual[i, 3:end]) * "\n"
                for i in axes(annual, 1))
    write(_ms_path(ws, "outyrqm.prn"), rows)
    _ms_say(ws, rows)
    _ms_sbvar_data_figures(ws, by_period, names, freq)
    nlags = _ms_integer(ws, "nlags", 1, 1)
    est = _ms_constant_estimate(ws, z, freq, rng)
    A0inv = est.A0inv === nothing ? oinv(est.A0) : est.A0inv
    B = est.mode === nothing ? est.post.P[1] : omrdivide(est.Aplus, est.A0)
    _ms_show(ws, "A0hat", est.A0)
    out = MStruct(Pair{String,Any}["A0hat" => est.A0, "Fhat" => est.Aplus])
    if est.mode !== nothing
        m = est.mode
        _ms_say(ws, "fhat = ", _ms_fmt("%.5g", m.f), "   itct = ", m.itct, "   fcount = ", m.fcount, "   retcodehat = ", m.retcode)
        mat_write(_ms_path(ws, "outm.mat"), Dict{String,Any}("xhat" => _col(m.x), "A0hat" => est.A0, "A0hatinv" => A0inv, "grad" => _col(m.g),
                  "fhat" => m.f, "itct" => Float64(m.itct), "fcount" => Float64(m.fcount), "retcodehat" => Float64(m.retcode)))
    end
    _ms_show(ws, "Fhat", est.Aplus)
    out["imfhat"] = _ms_impulse(B, A0inv, nlags, 4 * freq)
    _ms_flag(ws, "indxgimfhat") && _ms_sbvar_irf_figure(ws, out["imfhat"], names)
    d = est.data
    last_x = vcat(d.y[end, :], d.phi[end, 1:n*(nlags-1)], 1.0)
    next = last_[2] == freq ? (last_[1] + 1, 1) : (last_[1], last_[2] + 1)
    steps = _ms_calendar(freq, next, (last_[1] + years, last_[2]))
    ahead = hcat(steps, _ms_forecast_path(B, last_x, n, size(steps, 1)))
    past = _ms_between(table, (last_[1] - 4, 1), last_)
    out["yforehate"] = ahead
    out["yafyrghate"] = _ms_growth_tables(vcat(past, ahead), freq, logs)[1]
    actual = _ms_growth_tables(past, freq, logs)[1]
    _ms_show(ws, "yafyrghate", out["yafyrghate"])
    want = _ms_flag(ws, "indxgforhat")                                  # the name the m-files read; the statement's option is stored as indxgforehat
    if _ms_opt(ws, "indxgforehat") !== nothing && _ms_flag(ws, "indxgforehat") != want &&
       !(_figs_on(ws) && dynare_bug("ms-forecast-figure-switch", _ms_rep(ws)))
        want = !want
    end
    want &&
        _ms_sbvar_forecast_figure(ws, out["yafyrghate"], actual, names, freq, "$(last_[1]):$(last_[2]) Forecast")
    roots = _ms_inverse_roots(B, n, nlags)
    out["rootsinv"] = reshape(all(x -> imag(x) == 0, roots) ? real.(roots) : roots, :, 1)
    _ms_say(ws, "Moduli of the roots: ", join((_ms_fmt("%.5g", abs(v)) for v in roots), " "))
    a = vec(est.A0)
    bhat = est.mode === nothing ? a[a .!= 0] : _ms_a2b(est.A0, est.U)
    n0 = reshape(Float64[size(u, 2) for u in est.U], :, 1)
    mat_write(_ms_path(ws, "outdata_a0dp_const.mat"), Dict{String,Any}("A0hat" => est.A0, "bhat" => _col(bhat), "Aphat" => est.Aplus, "n0const" => n0))
    dens = _ms_log_mdd(est, rng, s -> _ms_say(ws, s))
    for k in fieldnames(MsDensity)
        out[String(k)] = k === :vlog_a0_Yao ? _col(dens.vlog_a0_Yao) : getfield(dens, k)
    end
    _ms_say(ws, "Prior pdf -- log(p(a0hat, a+hat)): ", _ms_fmt("%.5g", dens.vlog_a0p))
    _ms_say(ws, "LH pdf -- log(p(Y|a0hat, a+hat)): ", _ms_fmt("%.5g", dens.vlog_Y_a))
    _ms_say(ws, "Posterior Kernal -- logp(ahat) + logp(Y|ahat): ", _ms_fmt("%.5g", dens.vlog_Y_a + dens.vlog_a0p))
    _ms_say(ws, "Posterior pdf -- log(p(a0_i_hat|a0_other_hat, Y)): ", join((_ms_fmt("%.5g", v) for v in dens.vlog_a0_Yao), " "))
    _ms_say(ws, "Posterior pdf -- log(p(aphat|a0hat, Y)): ", _ms_fmt("%.5g", dens.vlog_ap_Ya0))
    _ms_say(ws, "\n************ Marginal Likelihood of Y or Marginal Data Density: ************\nvlogY = ", _ms_fmt("%.5g", dens.vlogY))
    ws.state[:sbvar] = out
    out
end

"`options_.ms.vlistlog`: the positions of the variables in logs."
function _ms_logs(ws, names)
    v = _ms_opt(ws, "vlistlog")
    v = v isa AbstractString ? (isempty(v) ? String[] : [v]) : v isa Cell ? String.(vec(v.items)) : String[]
    bad = [x for x in v if !(x in names)]
    isempty(bad) || _ms_err("The following symbols are not endogenous variables: " * join(bad, " "))
    sort!(Int[findfirst(==(x), names) for x in v])
end

_ms_show(ws, name, M) = _ms_say(ws, "$name =\n\n" * join((join(_ms_fmt("%13.5g", v) for v in view(M, i, :)) for i in axes(M, 1)), "\n") * "\n")

# ------------------------------------------------------------------------------------------------- load_flat_file
"""
    load_flat_file(tag, folder=".") -> (Q, A0, Aplus, Zeta)

`[Q, A0, Aplus, Zeta] = load_flat_file(tag)`: the parameters of the estimation `tag` from `est_flat_<tag>.out` (one page per regime).
Dynare's function rounds every number to about five digits on the way (`eval` of `num2str`); this one does not.
"""
function load_flat_file(tag::AbstractString, folder::AbstractString=".")
    head = joinpath(folder, "est_flat_header_$tag.out")
    isfile(head) || _ms_err("Can't find est_flat_header_$tag.out")
    names = split(read(head, String))
    values_ = split(read(joinpath(folder, "est_flat_$tag.out"), String))
    cells = Dict{String,Dict{NTuple{3,Int},Float64}}()
    for (name, v) in zip(names, values_)
        m = match(r"^(\w+?)(?:\[(\d+)\])?\((\d+),(\d+)\)$", name)
        m === nothing && _ms_err("est_flat_header_$tag.out: '$name' is not the name of a parameter")
        c = get!(() -> Dict{NTuple{3,Int},Float64}(), cells, String(m[1]))
        c[(parse(Int, m[3]), parse(Int, m[4]), m[2] === nothing ? 1 : parse(Int, m[2]))] = _ms_parse(v, head)
    end
    map(("Q", "A0", "Aplus", "Zeta")) do name
        c = get(cells, name, nothing)
        c === nothing && return zeros(0, 0)
        a = zeros(ntuple(i -> maximum(k[i] for k in keys(c)), 3))
        for (k, v) in c
            a[k...] = v
        end
        size(a, 3) == 1 ? a[:, :, 1] : a
    end
end
