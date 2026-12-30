# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# Heterogeneous agents: matlab/+heterogeneity/{simulate,simulate_irfs,simulate_stochastic_shocks,simulate_news_shocks,plot_irfs,
# plot_simulation}.m of Dynare 7.2 (Copyright (C) 2025-2026 Dynare Team, author Normann Rion, GPL-3.0-or-later), ported from
# pydyn/heterogeneity/simulate.py, modified in 2026. Impulse responses, random paths and responses to news from oo_.heterogeneity.dr.G.

"error('heterogeneity:<id>', ...)"
_het_err(id, msg) = throw(MatlabError(msg, "heterogeneity:" * id, false))

_het_d(v) = isinteger(v) ? string(Int(v)) : _hsp("%g", v)
_het_empty(v) = v === nothing || (v isa AbstractArray && isempty(v)) || (v isa Cell && isempty(v.items)) || (v isa AbstractString && isempty(v))

function _het_G(ws)
    h = get(ws.oo_, "heterogeneity", nothing)
    dr = h isa MStruct ? get(h, "dr", nothing) : nothing
    dr isa MStruct ? get(dr, "G", nothing) : nothing
end

_het_news(ws) = !isempty(ws.model.det_shocks)

"`G.(v).(s)`, or nothing."
function _het_response(G::MStruct, v::String, s::String)::Union{Nothing,Matrix{Float64}}
    g = get(G, v, nothing)
    g isa MStruct || return nothing
    u = get(g, s, nothing)
    u === nothing || u isa Matrix{Float64} ? u : Matrix{Float64}(u isa Real ? fill(Float64(u), 1, 1) : u)      # it is only read
end

_het_matrix(S) = S isa Real ? fill(Float64(S), 1, 1) : Matrix{Float64}(S)

_het_horizon(ws) = Int(_optf(ws, "heterogeneity.solve.truncation_horizon", 300))

"`[oo_, options_] = heterogeneity.simulate(M_, options_, oo_, var_list)`"
function _het_simulate!(ws, var_list::Vector{String})
    m = ws.model
    exo = m.exo_names
    vars = isempty(var_list) ? copy(m.endo_names) : var_list
    _het_G(ws) === nothing && merr("No solution found. Run heterogeneity_solve first.")
    g = get(ws.options_, "irf_shocks", nothing)
    given = _het_empty(g) ? String[] : String[strip(s) for s in _het_names(g)]
    for s in given
        s in exo || _het_err("simulate:UnknownShock", "Shock \"$s\" not found in M_.exo_names")
    end
    shocks = isempty(given) ? exo : given
    isempty(get(m.options, "shock_paths", Any[])) || merr("heterogeneity_simulate does not read the shock_paths block (in Dynare 7.2 neither)")
    periods = Float64(_optf(ws, "periods", 0))
    if _het_news(ws)
        bad = String[]
        irf = Float64(_optf(ws, "irf", 40))
        irf != 40 && push!(bad, "irf=$(_het_d(irf)) (default: 40)")
        periods != 0 && push!(bad, "periods=$(_het_d(periods)) (default: 0)")
        isempty(given) || push!(bad, "irf_shocks")
        _optb(ws, "relative_irf", false) && push!(bad, "relative_irf=true (default: false)")
        level = Float64(_optf(ws, "impulse_responses.plot_threshold", 1e-10))
        level != 1e-10 && push!(bad, "irf_plot_threshold=$(_hsp("%g", level)) (default: 1e-10)")
        isempty(bad) || _het_err("simulate:IncompatibleOptions", "News shock simulation (shocks block with periods/values) is incompatible with stochastic IRF options.\n" *
            "The following non-default options were detected:\n  - $(join(bad, "\n  - "))\nRemove these options or use a shocks block " *
            "without periods/values for stochastic simulation.")
        _het_news_shocks!(ws, vars, shocks)
        return nothing
    end
    periods < 0 && _het_err("simulate:NegativePeriods", "Option periods cannot be negative.")
    ws.oo_["irfs"] = _het_irfs(ws, vars, shocks)
    if periods > 0
        # irf_shocks chooses the responses; Dynare leaves the other shocks out of the random path too
        S = _het_matrix(get(ws.M_, "Sigma_e", m.Sigma_e))
        left_out = any(k <= size(S, 1) && S[k, k] != 0 && !(e in shocks) for (k, e) in enumerate(exo))
        _het_stochastic!(ws, vars, left_out && !dynare_bug("het-irf-shocks-in-simulation", _model_replicate_bugs(m)) ? exo : shocks)
    end
    nothing
end

"`oo_irfs = heterogeneity.simulate_irfs(M_, options_, oo_, var_list, shock_list)`"
function _het_irfs(ws, var_list::Vector{String}, shocks::Vector{String})
    m, G = ws.model, _het_G(ws)
    exo, endo = m.exo_names, m.endo_names
    irf, T = Int(_optf(ws, "irf", 40)), _het_horizon(ws)
    irf > T && _het_err("simulate_irfs:HorizonTooLong", "Requested irf=$irf exceeds Jacobian truncation horizon $T. Increase truncation_horizon in heterogeneity_solve or " *
                    "reduce irf.")
    S = _het_matrix(get(ws.M_, "Sigma_e", m.Sigma_e))
    cs = isempty(S) ? S : get_lower_cholesky_covariance(S; add_tiny=Float64(_optf(ws, "add_tiny_number_to_cholesky", 1e-14)))
    relative, alone = _optb(ws, "relative_irf", false), _optb(ws, "irf_shock_alone", false)
    out = MStruct()
    for s in shocks
        k = findfirst(==(s), exo)
        std_ = k <= size(cs, 1) ? cs[k, k] : 0.0
        size_ = relative ? 100.0 : std_
        others = Pair{String,Float64}[]
        if alone                                            # JDyn's own setting: this shock only, at its full standard deviation
            !relative && std_ > 0 && (size_ = sqrt(S[k, k]))
        elseif std_ > 0                                     # as stoch_simul: the shocks correlated with this one move too, the column of the Cholesky factor
            others = [e => cs[i, k] * (relative ? 100.0 / std_ : 1.0) for (i, e) in enumerate(exo) if e != s && i <= size(cs, 1) && cs[i, k] != 0]
            isempty(others) || !dynare_bug("het-irf-correlated-shocks", _model_replicate_bugs(m)) || empty!(others)
        end
        for v in var_list
            if !(v in endo)
                @warn "Variable \"$v\" not found, skipping"
                continue
            end
            g = _het_response(G, v, s)
            if g === nothing
                @warn "No Jacobian found for variable \"$v\" and shock \"$s\", skipping"
                continue
            end
            irf > size(g, 1) && merr("index ($irf,_): out of bound $(size(g, 1))")
            path = Float64[g[t, 1] * size_ + 0.0 for t in 1:max(irf, 0)]
            for (e, x) in others
                h = _het_response(G, v, e)
                h === nothing || (path .+= view(h, 1:length(path), 1) .* x)
            end
            out["$(v)_$s"] = _het_col(path)
        end
    end
    _optb(ws, "nograph", false) || _het_plot_irfs(ws, out, shocks, var_list)
    out
end

"path(t) + the sum over s of u(s) * e(t + T - s), term by term as Dynare's loops add them."
function _het_convolve!(path::Vector{Float64}, u::Vector{Float64}, e::Matrix{Float64}, row::Int)
    T = length(u)
    @inbounds for s in 1:T
        us, at = u[s], T - s
        for t in eachindex(path)
            path[t] += us * e[row, t+at]
        end
    end
    path
end

"`oo_ = heterogeneity.simulate_stochastic_shocks(M_, options_, oo_, var_list, shock_list)`"
function _het_stochastic!(ws, var_list::Vector{String}, shocks::Vector{String})
    m, G = ws.model, _het_G(ws)
    exo, endo = m.exo_names, m.endo_names
    S = _het_matrix(get(ws.M_, "Sigma_e", m.Sigma_e))
    isempty(S) && _het_err("simulate_stochastic_shocks:NoShockVariance", "M_.Sigma_e is empty. Declare shock variances in shocks block.")
    periods, T = Int(_optf(ws, "periods", 0)), _het_horizon(ws)
    on = Int[i for i in axes(S, 1) if S[i, i] != 0]
    n = periods + T - 1
    set_dynare_seed!(ws, "default")                          # set_dynare_seed_local_options([], false, 'default')
    e = zeros(length(exo), n)
    if !isempty(on)
        C = _het_chol_upper(S[on, on])
        z = randn(dynare_rng(ws), length(on), n)
        e[on, :] = permutedims(octave_exact() ? omtimes(z, C; ta=true) : transpose(z) * C)
    end
    y0 = _het_vector(ws.oo_["heterogeneity"]["mat"]["y"])
    Y = zeros(length(endo), periods)
    path = zeros(periods)
    for (i, v) in enumerate(endo)
        fill!(path, 0.0)
        for s in shocks
            g = _het_response(G, v, s)
            g === nothing && _het_err("simulate_stochastic_shocks:NoJacobian", "No Jacobian found for variable \"$v\" and shock \"$s\". Run heterogeneity_solve first.")
            size(g, 1) < T && merr("index ($T,_): out of bound $(size(g, 1))")
            _het_convolve!(path, g[1:T, 1], e, findfirst(==(s), exo))
        end
        Y[i, :] = y0[i] .+ path
    end
    ws.oo_["endo_simul"] = ret(Y)
    _optb(ws, "nograph", false) ||
        _het_plot_simulation(ws, Y, var_list, "Heterogeneity: Stochastic Simulation", "_simulation", "Stochastic simulation.", "simulation")
    nothing
end

function _het_chol_upper(S::Matrix{Float64})
    if octave_exact()
        U, info = _rpotrf(S, 'U')
        info == 0 || merr("chol: input matrix must be positive definite")
        return Matrix(UpperTriangular(U))
    end
    C = cholesky(Symmetric(S); check=false)
    issuccess(C) || merr("chol: input matrix must be positive definite")
    Matrix(C.U)
end

"make_ex_ for a model without initial or terminal conditions: `(oo_.exo_simul, lags, leads)` (lags + periods + leads rows)."
function _het_exo_path(ws)
    m = ws.model
    for st in m.statements
        st isa AbstractDict && get(st, "statementName", "") in ("shocks", "mshocks") || continue
        any(d -> any(v -> v["period1"] isa AbstractString && startswith(v["period1"], "dates("), get(d, "values", Any[])),
            get_or(st, "deterministic_shocks", [])) &&
            merr("heterogeneity_simulate: shocks set at dates are not supported; use period numbers")
    end
    lli = m.lead_lag_incidence
    lag = size(lli, 1) == 3 && any(!=(0), view(lli, 1, :)) ? 1 : 0
    lead = size(lli, 1) >= 2 && any(!=(0), view(lli, size(lli, 1), :)) ? 1 : 0
    M = ws.M_
    lag = Int(_het_scalar(get(M, "maximum_lag", lag)))
    lead = Int(_het_scalar(get(M, "maximum_lead", lead)))
    x = get(ws.oo_, "exo_steady_state", nothing)
    x0 = _het_empty(x) ? zeros(length(m.exo_names)) : _het_vector(x)
    X = repeat(permutedims(x0), lag + lead, 1)
    multiply = get(m.cache, :het_multiply, Set{Int}())
    for (at, (i, q1, q2, val)) in enumerate(m.det_shocks)
        k = collect(q1:q2) .+ lag
        any(==(0), k) && merr("make_ex_: The model does not have lags, so you cannot set values for period 0")
        any(<(1), k) && merr("index ($(minimum(k)),_): out of bound; value $(minimum(k)) out of bound $(size(X, 1))")
        v = at in multiply ? x0[i] * val : val
        top = isempty(k) ? 0 : maximum(k)
        top > size(X, 1) && (X = vcat(X, zeros(top - size(X, 1), size(X, 2))))
        X[k, i] .= v
    end
    X, lag, lead
end

"`oo_ = heterogeneity.simulate_news_shocks(M_, options_, oo_, var_list, shock_list)`"
function _het_news_shocks!(ws, var_list::Vector{String}, shocks::Vector{String})
    m, G = ws.model, _het_G(ws)
    X, lag, lead = _het_exo_path(ws)
    has(name) = any(st -> st isa AbstractDict && get(st, "statementName", "") == name, m.statements)
    has("histval") && _het_err("simulate_news_shocks:HistvalNotSupported", "histval not supported for news shock simulation. Simulation starts from steady state.")
    has("endval") && _het_err("simulate_news_shocks:EndvalNotSupported", "endval not supported for news shock simulation. Simulation starts from steady state.")
    has("initval_file") &&
        _het_err("simulate_news_shocks:InitvalSeriesNotSupported", "initval_series not supported for news shock simulation. Simulation starts from steady state.")
    # Dynare has no rows for the leads after the last shock, and so loses the shock's period
    need = lag + maximum(d[3] for d in m.det_shocks; init=0) + lead
    size(X, 1) < need && !dynare_bug("het-news-last-shock-lost", _model_replicate_bugs(m)) && (X = vcat(X, zeros(need - size(X, 1), size(X, 2))))
    ws.oo_["exo_simul"] = ret(X)
    periods, T = size(X, 1) - lag - lead, _het_horizon(ws)
    periods <= 0 && _het_err("simulate_news_shocks:InvalidPeriods", "Invalid simulation horizon: periods must be positive.")
    periods > T && _het_err("simulate_news_shocks:SequenceTooLong", "Simulation horizon periods=$periods exceeds Jacobian truncation horizon $T. Reduce periods or increase " *
                        "truncation_horizon in heterogeneity_solve.")
    exo, endo = m.exo_names, m.endo_names
    e = X[lag+1:lag+periods, :]
    y0 = _het_vector(ws.oo_["heterogeneity"]["mat"]["y"])
    Y = zeros(length(endo), periods)
    for (i, v) in enumerate(endo)
        dev = zeros(periods)
        for s in shocks
            g = _het_response(G, v, s)
            g === nothing && _het_err("simulate_news_shocks:NoJacobian", "No Jacobian found for variable \"$v\" and shock \"$s\". Run heterogeneity_solve first.")
            size(g, 1) >= periods && size(g, 2) >= periods || merr("index out of bound: the Jacobian is $(size(g, 1))x$(size(g, 2))")
            x = e[:, findfirst(==(s), exo)]
            gp = g[1:periods, 1:periods]
            dev .+= octave_exact() ? vec(omtimes(gp, reshape(x, :, 1))) : gp * x
        end
        Y[i, :] = y0[i] .+ dev
    end
    ws.oo_["endo_simul"] = ret(Y)
    _optb(ws, "nograph", false) || _het_plot_simulation(ws, Y, var_list, "Heterogeneity: Deterministic Shock Sequence", "_det_simulation",
                                                        "Deterministic shock sequence.", "det_simulation")
    nothing
end

# ---------------------------------------------------------------------------------------------- figures
function _het_tex_names(ws, v)
    m = ws.model
    k = findfirst(==(v), m.endo_names)
    k === nothing && return v
    names = _het_names(get(ws.M_, "endo_names_tex", nothing))
    k <= length(names) ? String(strip(names[k])) : v
end

"The TeX loader file of the figures, or nothing."
function _het_loader(ws, suffix, routine)
    _optb(ws, "TeX", false) && _plots_on(ws) || return nothing
    f = _graph_format_option(ws)
    occursin("eps", string(f)) || return nothing
    m = ws.model
    io = open(joinpath(graphs_dir(m), m.name * suffix * ".tex"), "w")
    print(io, "% TeX eps-loader file generated by heterogeneity.", routine, " (Dynare).\n% ", _tex_datestr(), "\n \n")
    io
end

function _het_figure_tex(ws, io, stem, k, nc, caption, label; newline=true)
    io === nothing && return
    width = Float64(_optf(ws, "figures.textwidth", 0.8)) * min(k / nc, 1)
    print(io, "\\begin{figure}[H]\n\\centering \n\\includegraphics[width=", _hsp("%2.2f", width), "\\textwidth]{", stem, "}\n\\caption{",
          caption, "}", newline ? "\n" : "", "\\label{Fig:", label, "}\n\\end{figure}\n \n")
end

_het_close(io) = io === nothing || (print(io, " \n% End Of TeX file. \n"); close(io))

"plot_irfs.m: per shock the responses that reach the threshold, nine to a figure (the figures of stoch_simul)."
function _het_plot_irfs(ws, out::MStruct, shocks, var_list)
    isempty(keys(out)) && return
    m = ws.model
    tex = _optb(ws, "TeX", false)
    io = _het_loader(ws, "_IRF", "plot_irfs")
    level = Float64(_optf(ws, "impulse_responses.plot_threshold", 1e-10))
    relative = _optb(ws, "relative_irf", false) ? "Relative impulse" : "Impulse"
    texnames = _het_names(get(ws.M_, "exo_names_tex", nothing))
    figs = Figure[]
    for s in shocks
        panels = Panel[]
        for v in var_list
            haskey(out, "$(v)_$s") || continue
            y = _het_vector(out["$(v)_$s"])
            top = _het_maxabs(y)
            if top >= level
                push!(panels, Panel(tex ? "\$$(_het_tex_names(ws, v))\$" : v, [Curve(1:length(y), y)]; zeroline=true))
            elseif _optb(ws, "debug", false)
                println("heterogeneity.plot_irfs: The IRF of $v to $s is smaller than the irf_plot_threshold of $(_hsp("%4.3f", level)) and " *
                        "will not be displayed.")
            end
        end
        isempty(panels) && continue
        n = length(panels)
        append!(figs, arrange_figures("$(m.name)_IRF_$s", "Orthogonalized shock to $s", panels))
        nbplt, _, nc, _, lc, nstar = pltorg(n)
        k_ = findfirst(==(s), m.exo_names)
        cap = "$relative response functions (orthogonalized shock to \$$(k_ <= length(texnames) ? strip(texnames[k_]) : s)\$)."
        stem = "$(m.name)/graphs/$(m.name)_IRF_$s"
        if nbplt == 1
            _het_figure_tex(ws, io, stem, n, nc, cap, "IRF:$s")
            continue
        end
        for k in 1:nbplt
            last = k == nbplt
            _het_figure_tex(ws, io, "$stem$k", last ? n - (nbplt - 1) * nstar : nstar, last ? lc : nc, cap, "IRF:$s:$k"; newline=false)
        end
    end
    _het_close(io)
    _emit_figures!(ws, figs)
    nothing
end

"plot_simulation.m"
function _het_plot_simulation(ws, Y::Matrix{Float64}, var_list, title, suffix, caption, label)
    m = ws.model
    at = map(var_list) do v
        k = findfirst(==(v), m.endo_names)
        k === nothing && _het_err("plot_time_series:UnknownVariable", "Variable \"$v\" not found in M_.endo_names.")
        k
    end
    io = _het_loader(ws, suffix, "plot_time_series")
    n, T = length(var_list), size(Y, 2)
    nbplt, nr, nc, lr, lc, nstar = pltorg(n)
    if nbplt == 0
        _het_close(io)
        return
    end
    tex = _optb(ws, "TeX", false)
    panels = Panel[Panel(tex ? "\$$(_het_tex_names(ws, v))\$" : v, [Curve(1:T, Y[k, :]; color="#000000")]) for (v, k) in zip(var_list, at)]
    figs = arrange_figures(m.name * suffix, title, panels)
    for k in 1:nbplt
        last = k == nbplt
        c = last && nbplt > 1 ? lc : nc
        number = nbplt == 1 ? "" : string(k)
        rows = min(k * nstar, n) - (k - 1) * nstar
        _het_figure_tex(ws, io, "$(m.name)/graphs/$(m.name)$suffix$number", rows, c, caption, label * (isempty(number) ? "" : ":$k"))
    end
    _het_close(io)
    _emit_figures!(ws, figs)
    nothing
end
