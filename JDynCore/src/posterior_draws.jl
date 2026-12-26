# <fname>/metropolis/<fname>_posterior_draws<k>.mat as Dynare's posterior_analysis.m `select_posterior_draws` writes them (pdraws: one row per
# draw, the parameters and, when the decision rules of all the draws fit in options_.MaximumNumberOfMegaBytes, the decision rules of each
# draw; estim_params_), the pieces of estim_params_ that Dynare's own code reads (set_parameters_locally and the files' own loops), and
# `set_parameters_locally`. Port of pydyn's mh_files.write_posterior_draws / results_post._posterior_draw_rules.
#
# Dynare 7.2's `pdraws(i,1) = {parameter_draws(i,:)}` writes the draw's number in the whole sample where its number in the file (`linee`) is
# meant: with more than one file the first column of the second file lands beyond the end of its cell array (Octave grows it) and the
# first rows stay empty. Registered as `mh-posterior-draws-index` (pydyn's id); corrected by default, reproduced with replicate_dynare_bugs.

"""
`estim_params_` of the estimation `est` as `dynare_estimation_init` / `set_prior` / `get_matrix_entries_for_psd_check` leave it, as an
ordered list of `(field, value)` (the entries of `est.groups` have the `estimated_params_init` / `_bounds` blocks and the calibrated initial
values of `use_calibration` applied).
"""
function _estim_params_pairs(est::Estimation)
    m = est.model
    g = est.groups
    isempty(g.i) || throw(Unsupported("estim_params_ with estimated initial states (estim_params_.endo_init_vals)", "results"))
    ordered = vcat(g.vx, g.vn, g.cx, g.cn, g.sx, g.p)
    n = length(ordered)
    T = Matrix{Float64}(undef, n, 9)          # init, lb, ub, shape, mean, std, p3, p4, jscale
    for (i, o) in enumerate(ordered)
        e = o[1]
        T[i, :] = Float64[_num(est, e["init_val"]), _num(est, e["lower_bound"]), _num(est, e["upper_bound"]), Float64(Int(e["prior_distribution"])),
                          _num(est, e["mean"]), _num(est, e["std"]), _num(est, e["p3"]), _num(est, e["p4"]), _num(est, e["jscale"])]
    end
    ie(v) = Float64(m.ie[v])
    nvx, nvn, ncx, ncn, nsx, np = length(g.vx), length(g.vn), length(g.cx), length(g.cn), length(g.sx), length(g.p)
    off = Dict(:vx => 0, :vn => nvx, :cx => nvx + nvn, :cn => nvx + nvn + ncx, :sx => nvx + nvn + ncx + ncn, :p => nvx + nvn + ncx + ncn + nsx)
    rows1(sym, grp, idx) = Matrix{Float64}(isempty(grp) ? zeros(0, 10) : vcat((hcat(idx(o), T[off[sym]+i:off[sym]+i, :]) for (i, o) in enumerate(grp))...))
    rows2(sym, grp, idx) = Matrix{Float64}(isempty(grp) ? zeros(0, 11) : vcat((hcat(idx(o)..., T[off[sym]+i:off[sym]+i, :]) for (i, o) in enumerate(grp))...))
    var_exo = rows1(:vx, g.vx, o -> Float64(o[2]))
    var_endo = rows1(:vn, g.vn, o -> ie(est.varobs[o[2]]))
    corrx = rows2(:cx, g.cx, o -> (Float64(o[2][1]), Float64(o[2][2])))
    corrn = rows2(:cn, g.cn, o -> (ie(est.varobs[o[2][1]]), ie(est.varobs[o[2][2]])))
    param_vals = rows1(:p, g.p, o -> Float64(o[2]))
    skew_exo = rows1(:sx, g.sx, o -> Float64(o[2]))
    full = np == 0 || !any(isnan, m.params[[o[2] for o in g.p]])
    # get_matrix_entries_for_psd_check: the columns of Sigma_e and H that are not all zero, united with the estimated ones (a column); M_.H is
    # the scalar 0 of a model without measurement errors
    Sg = est.Sigma_e0
    Hh = (nvn == 0 && !any(!=(0), est.H0) && isempty(m.measurement_errors)) ? zeros(1, 1) : est.H0
    nz(A) = (idx = Float64.(findall(c -> any(!=(0), view(A, :, c)), 1:size(A, 2))); length(A) > 1 ? reshape(idx, 1, :) : (isempty(idx) ? zeros(0, 0) : reshape(idx, 1, :)))
    union_(row, col) = (v = sort!(unique(vcat(vec(row), vec(col)))); isempty(v) ? zeros(0, 0) : reshape(v, :, 1))
    h_rows, s_rows = nz(Hh), nz(Sg)
    h_entries = nvn > 0 ? union_(h_rows, Float64[o[2] for o in g.vn]) : h_rows
    s_entries = nvx > 0 ? union_(s_rows, var_exo[:, 1]) : s_rows
    Pair{String,Any}["var_exo" => var_exo, "var_endo" => var_endo, "corrx" => corrx, "corrn" => corrn, "param_vals" => param_vals,
                     "skew_exo" => skew_exo, "nendoinit" => 0.0, "endo_init_vals" => zeros(0, 10),
                     "nvx" => Float64(nvx), "nvn" => Float64(nvn), "ncx" => Float64(ncx), "ncn" => Float64(ncn), "nsx" => Float64(nsx), "np" => Float64(np),
                     "full_calibration_detected" => full ? 1.0 : 0.0,
                     "H_entries_to_check_for_positive_definiteness" => h_entries,
                     "Sigma_e_entries_to_check_for_positive_definiteness" => s_entries]
end

const _ESTIM_PARAMS_TABLES = ("var_exo", "var_endo", "corrx", "corrn", "param_vals", "skew_exo")
"The table of `estim_params_` an entry belongs to."
function _estim_params_table(m::Model, e)
    k = _entry_key(e)
    k[1] == "param" ? "param_vals" : k[1] == "skew" ? "skew_exo" : k[1] == "var" ? (haskey(m.ix, k[2]) ? "var_exo" : "var_endo") : haskey(m.ix, e["var1"]) ? "corrx" : "corrn"
end
"`estim_params_.<field>` (a matrix, one row per entry) after the blocks and MATLAB lines run so far."
function _estim_params_matrix(m::Model, field)
    num(x) = x isa Real ? Float64(x) : Float64(_value(m, x))
    idx(v) = Float64(haskey(m.ix, v) ? m.ix[v] : m.ie[v])
    rows = Vector{Float64}[]
    for e in _estimated_entries(m)[1]
        _estim_params_table(m, e) == field || continue
        first = haskey(e, "param") ? [Float64(m.ip[e["param"]])] : haskey(e, "var1") ? [idx(e["var1"]), idx(e["var2"])] : [idx(e["var"])]
        push!(rows, vcat(first, num(e["init_val"]), num(e["lower_bound"]), num(e["upper_bound"]), Float64(Int(e["prior_distribution"])),
                         num(e["mean"]), num(e["std"]), num(e["p3"]), num(e["p4"]), num(e["jscale"])))
    end
    isempty(rows) ? zeros(0, field in ("corrx", "corrn") ? 11 : 10) : permutedims(reduce(hcat, rows))
end
"The entries (as in the preprocessor's JSON) of a table of `estim_params_` written by a MATLAB line."
function _estim_params_entries(m::Model, field, A::AbstractMatrix)
    w = field in ("corrx", "corrn") ? 2 : 1
    size(A, 2) == w + 9 || merr("estim_params_.$field must have $(w + 9) columns")
    names = field == "param_vals" ? m.param_names : field in ("var_exo", "corrx", "skew_exo") ? m.exo_names : m.endo_names
    map(axes(A, 1)) do i
        n(j) = names[Int(A[i, j])]
        e = Dict{String,Any}(zip(("init_val", "lower_bound", "upper_bound", "prior_distribution", "mean", "std", "p3", "p4", "jscale"), A[i, w+1:end]))
        w == 2 ? merge!(e, Dict("var1" => n(1), "var2" => n(2))) : (e[field == "param_vals" ? "param" : "var"] = n(1))
        field == "skew_exo" && (e["type"] = "skewness")
        e
    end
end
"`estim_params_.<table> = A` in a MATLAB line: a statement of the run, read by `_estimated_entries` where it stands."
function _write_estim_params!(ws, field, A)
    field in _ESTIM_PARAMS_TABLES || throw(Unsupported("assignment to estim_params_.$field", "results"))
    m = ws.model
    push!(executed(m), Dict{String,Any}("statementName" => "estim_params_ edit", "field" => field, "params" => _estim_params_entries(m, field, Matrix{Float64}(farr(A)))))
    nothing
end

"The lazily computed fields of the opaque `estim_params_` global (src/estimation_internals.jl)."
function _estim_params_fields(ws)
    f = Dict{String,Function}()
    from_blocks() = !haskey(ws.state, :est_last) && !haskey(ws.state, :est_init) || any(st -> get(st, "statementName", "") == "estim_params_ edit", executed(ws.model))
    for k in ("var_exo", "var_endo", "corrx", "corrn", "param_vals", "skew_exo", "nendoinit", "endo_init_vals", "nvx", "nvn", "ncx", "ncn", "nsx", "np",
              "full_calibration_detected", "H_entries_to_check_for_positive_definiteness", "Sigma_e_entries_to_check_for_positive_definiteness")
        f[k] = () -> k in _ESTIM_PARAMS_TABLES && from_blocks() ? ret(_estim_params_matrix(ws.model, k)) : (pr = Dict(_estim_params_pairs(_pp_est(ws))); v = pr[k]; v isa Real ? ret(v) : ret(Matrix{Float64}(v)))
    end
    f
end

"""
`M_ = set_parameters_locally(M_, xparam1)` (matlab/set_parameters_locally.m): the standard deviations, correlations of the shocks and the structural
parameters of the vector, in the order of `estim_params_` (measurement errors are skipped: M_.H is not touched). `M` is a copy of M_.
"""
function _set_parameters_locally!(M::MStruct, est::Estimation, x::AbstractVector{<:Real})
    g = est.groups
    isempty(g.i) || throw(Unsupported("set_parameters_locally with estimated initial states", "results"))
    nvx, nvn, ncx, ncn = length(g.vx), length(g.vn), length(g.cx), length(g.cn)
    length(x) == est.n || merr("set_parameters_locally: xparam1 has $(length(x)) elements, the estimated parameters are $(est.n)")
    if !isempty(g.cx)
        # Dynare restores the calibrated covariances by position (estim_params_.calibrated_covariances): not modelled
        S0 = est.Sigma_e0
        est_pairs = Set(Set(k) for (_, k, _) in g.cx)
        for i in axes(S0, 1), j in 1:i-1
            S0[i, j] != 0 && !(Set((i, j)) in est_pairs) &&
                throw(Unsupported("set_parameters_locally with estimated correlations and calibrated shock covariances (estim_params_.calibrated_covariances)", "results"))
        end
    end
    S = Matrix{Float64}(farr(M["Sigma_e"]))
    C = haskey(M, "Correlation_matrix") ? Matrix{Float64}(farr(M["Correlation_matrix"])) : Matrix{Float64}(declared_correlation_matrix(est.model))
    p = Float64.(vec(farr(M["params"])))
    for (i, (_, k, _)) in enumerate(g.vx)
        S[k, k] = x[i]^2
    end
    off = nvx + nvn
    for (i, (_, (k1, k2), _)) in enumerate(g.cx)
        C[k1, k2] = x[off+i]
        C[k2, k1] = C[k1, k2]
    end
    off += ncx + ncn
    if !isempty(g.sx)
        M["Skew_e"] = skewness_table(est, Float64.(vec(x)), _skew_matrix(get(M, "Skew_e", zeros(0, 4))))
        off += length(g.sx)
    end
    for (i, (_, k, _)) in enumerate(g.p)
        p[k] = x[off+i]
    end
    sd = sqrt.(diag(S))
    M["Sigma_e"] = Matrix{Float64}(Diagonal(sd) * C * Diagonal(sd))
    M["Correlation_matrix"] = C
    M["params"] = _col(p)
    _with_csn!(M)
end

# ------------------------------------------------------------------------------------------------------------ the files
_dr_numel(v) = v isa AbstractString ? length(v) : v isa Real ? 1 : v isa AbstractArray ? length(v) : v isa Cell ? prod(v.shape) : 1
"`size_of_the_reduced_form_model.m`: the megabytes of the fields of oo_.dr."
_dr_megabytes(dr::MStruct) = 8.0 * sum(_dr_numel(dr[k]) for k in keys(dr); init=0) / 1048576.0

"A value of oo_ / M_ for the MAT-file writer."
_ms_to_mat(v::MStruct) = MatStruct(String[String(k) for k in keys(v)], Any[_ms_to_mat(v[k]) for k in keys(v)])
_ms_to_mat(v::Cell) = (c = Matrix{Any}(undef, v.shape...); for i in eachindex(c); c[i] = _ms_to_mat(v.items[i]); end; c)
_ms_to_mat(v::Tuple) = collect(v)
_ms_to_mat(v) = v

"""
The decision rules at every draw (column 2 of `pdraws`): oo_.dr as `compute_decision_rules` leaves it at the parameters of the draw (the
fields it computes replace those of the dr it is given, the others of the estimation's dr stay); `dr0` is the workspace's oo_.dr.
"""
function _posterior_draw_rules(ws, est::Estimation, P::AbstractMatrix{<:Real}, dr0)
    m = est.model
    out = MStruct[]
    sols = FirstOrderSolution[]
    for k in axes(P, 1)
        theta = Vector{Float64}(P[k, :])
        sol = first_order(m; params=model_params(est, theta), qz_criterium=est.options["qz_criterium"], loglinear=est.options["loglinear"])
        tmp = MStruct()
        _store_dr!(tmp, as_dr(sol), m.n_endo; sol=sol)
        D = tmp.dr
        isempty(sol.eigenvalues) || (D.eigval = _eigcol(sol.eigenvalues))
        est.options["loglinear"] === true && (D.ys = exp.(D.ys))          # oo_.dr.ys is in levels here, as compute_decision_rules leaves it
        # dynare_estimation_init's set_state_space creates inv_order_var, order_var, restrict_var_list and restrict_columns (kept as they are);
        # compute_decision_rules then fills ys, ghx, ghu, state_var, eigval, sdim, edim, gx and Gy in this order
        ordered = MStruct()
        if dr0 isa MStruct
            for h in ("inv_order_var", "order_var", "restrict_var_list", "restrict_columns")
                haskey(dr0, h) && (ordered[h] = dr0[h])
            end
        end
        for key in ("ys", "ghx", "ghu", "state_var", "eigval", "sdim", "edim", "gx", "Gy")
            haskey(D, key) && (ordered[key] = D[key])
        end
        for key in keys(D); haskey(ordered, key) || (ordered[key] = D[key]); end
        if dr0 isa MStruct
            for key in keys(dr0); haskey(ordered, key) || (ordered[key] = dr0[key]); end
        end
        push!(out, ordered)
        push!(sols, sol)
    end
    # the moments read these rules instead of solving again (dsge_simulated_theoretical_covariance.m: `dr = temp.pdraws{linee,2}`)
    # where a solution depends on the previous ones (discretionary_policy_1.m's persistent starting point)
    ws.state[:draw_rules] = is_discretionary(m) ? sols : nothing
    ws.state[:draw_rules_params] = Matrix{Float64}(P)
    out
end

const POSTERIOR_DRAWS_FILE_MB = Ref(100.0)           # select_posterior_draws.m: MAX_mega_bytes = 100 (a Ref for the tests)

"""
    write_posterior_draws!(ws, est, P) -> Vector{String}

`select_posterior_draws`: writes `<fname>/metropolis/<fname>_posterior_draws<k>.mat` for the `size(P, 1)` draws (rows of `P`); the old files are
deleted first. Returns the files written.
"""
function write_posterior_draws!(ws, est::Estimation, P::AbstractMatrix{<:Real}; bugs::Bool=_optb(ws, "replicate_dynare_bugs", false), store_rules::Bool=true, dir::AbstractString=mh_directory(est.model))
    m = est.model
    P = Matrix{Float64}(P)
    ns = size(P, 1)
    maxmb = Float64(_optf(ws, "MaximumNumberOfMegaBytes", 111.0))
    dr0 = get(ws.oo_, "dr", nothing)
    drsize = dr0 isa MStruct ? _dr_megabytes(dr0) : 0.0
    (drsize * ns > maxmb || !store_rules) && (drsize = 0.0)       # store_rules = false: the order-2 rules are recomputed from the draws
    info = drsize > 0 ? 2 : 1
    ep = _estim_params_pairs(est)
    npar = sum(Int(Dict(ep)[k]) for k in ("nvx", "nvn", "ncx", "ncn", "np"))
    drawsize = drsize + npar * 8 / 1048576
    nfiles = Int(ceil(ns * drawsize / POSTERIOR_DRAWS_FILE_MB[]))
    per_file = floor(Int, POSTERIOR_DRAWS_FILE_MB[] / drawsize)
    isdir(dir) && for f in readdir(dir)
        occursin(Regex("^" * replace(m.name, r"[^A-Za-z0-9_]" => s -> "\\" * s) * "_posterior_draws.*\\.mat\$"), f) && rm(joinpath(dir, f))
    end
    rules = info == 2 ? _posterior_draw_rules(ws, est, P, dr0) : nothing
    blank(n) = (c = Matrix{Any}(undef, n, info); fill!(c, zeros(0, 0)); c)
    last_ = ns - (nfiles - 1) * per_file
    fnum, linee = 1, 0
    cell = blank(fnum < nfiles ? per_file : last_)
    files = String[]
    ep_ms = MatStruct(ep...)
    for i in 1:ns
        linee += 1
        row = (i != linee && dynare_bug("mh-posterior-draws-index", bugs)) ? i : linee
        if row > size(cell, 1)                       # Octave grows a cell array that is assigned beyond its size
            cell = vcat(cell, blank(row - size(cell, 1)))
        end
        cell[row, 1] = reshape(P[i, :], 1, :)
        if info == 2 && row != linee
            # set_parameters_locally(M_, pdraws{linee,1}) reads the cell that pdraws(i,1) did not fill: Dynare stops here
            throw(EstimationError("select_posterior_draws: xparam1(1): out of bound 0 (dimensions are 0x0) (Dynare's pdraws(i,1) index bug with more than one posterior_draws file)"))
        end
        if info == 2
            linee > size(cell, 1) && (cell = vcat(cell, blank(linee - size(cell, 1))))
            cell[linee, 2] = _ms_to_mat(rules[i])
        end
        if (fnum < nfiles && linee == per_file) || (fnum <= nfiles && i == ns)
            linee = 0
            f = joinpath(dir, "$(m.name)_posterior_draws$(fnum).mat")
            # mh_drop is JDyn's own addition: the burn-in the sub-sample was drawn with (`_reloaded_posterior_draws`)
            mat5_write(f, "pdraws" => cell, "estim_params_" => ep_ms, "mh_drop" => Float64(get(est.options, "mh_drop", 0.5)))
            push!(files, f)
            fnum += 1
            cell = blank(fnum < nfiles ? per_file : last_)
        end
    end
    files
end

"""
The sub-sample the posterior moments of a reloaded chain (load_mh_file, mh_replic=0) use, or `nothing` when a new one is to be drawn.
check_posterior_analysis_data.m: the draws of `<fname>_posterior_draws<k>.mat` as long as these files are not older than the chains. Dynare never
looks at the burn-in (or the number of sub-draws) they were drawn with (`reloaded-moments-old-drop`): JDyn draws anew when one of them has changed.
"""
function _reloaded_posterior_draws(ws, est::Estimation, mc::MCMCResult)
    m = est.model
    dir = mh_directory(m)
    path(k) = joinpath(dir, "$(m.name)_posterior_draws$k.mat")
    isfile(path(1)) || return nothing
    last_file = 1
    while isfile(path(last_file + 1)); last_file += 1; end
    chains = [joinpath(dir, f) for f in readdir(dir) if startswith(f, m.name * "_mh") && occursin(r"_mh\d+_blck\d+\.mat$", f)]
    isempty(chains) || mtime(path(last_file)) >= maximum(mtime, chains) || return nothing
    rows = Vector{Float64}[]
    drop = nothing
    for k in 1:last_file
        D = mat_read(path(k))
        haskey(D, "mh_drop") && (drop = Float64(D["mh_drop"]))
        for x in D["pdraws"][:, 1]
            isempty(x) || push!(rows, x isa Real ? [Float64(x)] : Float64.(vec(x)))
        end
    end
    n = length(rows)
    n > 0 && all(r -> length(r) == est.n, rows) || return nothing
    size_ = number_of_subdraws(mc, est; drop=mc.drop)
    T = size(mc.draws, 2)
    # the first draw kept then (files written by Dynare do not say: the burn-in that the history file recorded before this run) and now
    now_ = floor(Int, mc.drop * T) + 1
    then_ = drop !== nothing ? floor(Int, drop * T) + 1 : something(get(ws.state, :mh_first_kept, nothing), now_)
    rep = _optb(ws, "replicate_dynare_bugs", false)
    (then_ != now_ || size_ != n) && !dynare_bug("reloaded-moments-old-drop", rep) && return nothing
    # dsge_simulated_theoretical_covariance.m, ... write the moments to their file each time `sub_draws` draws are done: with more draws stored
    # than sub_draws the last incomplete group is lost, with fewer nothing is written and the correlations stop (posterior_analysis.m, line 92)
    size_ > n && throw(EstimationError("'vartan' undefined (posterior_analysis: $n posterior draws are stored, sub_draws is $size_)"))
    P = permutedims(reduce(hcat, rows))
    used = n ÷ size_ * size_
    rules = get(ws.state, :draw_rules, nothing)
    rules === nothing || (ws.state[:draw_rules] = isequal(get(ws.state, :draw_rules_params, nothing), P) ? rules[1:used] : nothing)
    P[1:used, :]
end
