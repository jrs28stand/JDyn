# plot_shock_decomposition.m as dynare() runs it: which stored decomposition is drawn (`realtime`, `vintage`), `init2shocks`, the shock groups,
# `diff`, `type` (qoq, yoy, aoa), the annual squeeze of a quarterly decomposition (`options_.plot_shock_decomp.q2a`), `flip`, the plot dates, the
# detailed figures and the spreadsheets. Ported from Dynare 7.2 (Copyright (C) Dynare Team, GPL-3.0-or-later): matlab/shock_decomposition/
# {plot_shock_decomposition, annualized_shock_decomposition, quarterly2annual, graph_decomp_detail, WriteShockDecomp2Excel, epilogue_shock_decomposition}.m,
# with pydyn's q2a.py as the guide. The annualised decompositions are local to the figure, as in Dynare: nothing here changes oo_.
#
# Dynare 7.2 stops on some of these settings (q2a without `name`, q2a.aux without `realtime`, a plot date outside the sample); JDyn runs, and stops with
# replicate_dynare_bugs. With `flip`, q2a and a realtime decomposition the sign is changed twice, as in Dynare (no ruling yet).

_psd_stop(msg) = throw(ModelError("plot_shock_decomposition: $msg", :dynare))

# ------------------------------------------------------------------------------------------------ defaults
const _PLOT_SD_DEFAULTS = ("use_shock_groups" => "", "colormap" => "", "graph_format" => "eps", "detail_plot" => false, "init2shocks" => zeros(0, 0), "interactive" => false,
    "screen_shocks" => false, "steadystate" => false, "type" => "", "fig_name" => "", "write_xls" => false, "realtime" => 0.0, "vintage" => 0.0,
    "plot_init_date" => zeros(0, 0), "plot_end_date" => zeros(0, 0), "diff" => false, "flip" => false, "max_nrows" => 6.0, "forecast_length" => zeros(0, 0))
const _ICD_DEFAULTS = ("colormap" => "", "graph_format" => "eps", "fig_name" => "", "detail_plot" => false, "init2shocks" => zeros(0, 0), "steadystate" => false, "write_xls" => false,
    "type" => "", "plot_init_date" => zeros(0, 0), "plot_end_date" => zeros(0, 0), "diff" => false, "flip" => false, "max_nrows" => 6.0)
"""
set_default_plot_shock_decomposition_options.m and set_default_initial_condition_decomposition_options.m, which the driver calls before each statement: what an
earlier statement or a MATLAB line has set is gone, but for `q2a`.
"""
function _reset_decomposition_options!(ws, kind)
    O, m = ws.options_, ws.model
    top = kind == "plot_shock_decomposition" ? "plot_shock_decomp" : "initial_condition_decomp"
    for (k, _) in (top == "plot_shock_decomp" ? _PLOT_SD_DEFAULTS : _ICD_DEFAULTS)
        _field_at(m.matlab_options, [top, k]) === missing ||
            warn_once(m, "options_.$top.$k, set by a MATLAB line, has no effect on $kind: Dynare resets it at the start of the statement (use the statement's option)")
    end
    if kind == "plot_shock_decomposition"
        for (k, v) in _PLOT_SD_DEFAULTS; _setpath!(O, "plot_shock_decomp.$k", v isa Array ? copy(v) : v); end
        _setpath!(O, "shock_decomp.forecast_type", zeros(0, 0))
    else
        for (k, v) in _ICD_DEFAULTS; _setpath!(O, "initial_condition_decomp.$k", v isa Array ? copy(v) : v); end
        _setpath!(O, "initial_condition_decomp.with_epilogue", _getpath(O, "shock_decomp.with_epilogue", false))
    end
    nothing
end

# ------------------------------------------------------------------------------------------------ dates of quarterly, monthly, ... samples
_q_year(t, f) = Int(fld(Int(t) - 1, f))
_q_sub(t, f) = Int(t) - _q_year(t, f) * f
"`double(dates)`: the year plus the elapsed fraction."
_q_double(t, f) = f == 1 ? Float64(t) : _q_year(t, f) + (_q_sub(t, f) - 1) / f

"A date option as (frequency, time), or `nothing` when it is empty."
function _psd_date(v, what)
    (v === nothing || _empty_field(v)) && return nothing
    v isa MDates && return isempty(v.time) ? nothing : length(v.time) == 1 ? (Int(v.freq), Int(v.time[1])) : _psd_stop("options_.$what must be one date")
    d = _date_of(v)
    d === nothing && v isa AbstractString && isstringdate(v) && (d = string2date(v))
    d === nothing && _psd_stop("options_.$what must be a date")
    (Int(d[1]), Int(d[2]))
end

# ------------------------------------------------------------------------------------------------ quarterly2annual.m
_qexp(x) = octave_exact() ? _mexp(x) : exp(x)
_qlog(x) = octave_exact() ? _mlog(x) : log(x)
_q_lag(y, k) = vcat(fill(NaN, min(k, length(y))), y[1:max(length(y) - k, 0)])
"""
    quarterly2annual(y, yss, G=0.0; type=1, islog=0, aux=nothing, replicate=false) -> (ya, yass, gya, gyass)

Annual level (deviation from the annual steady state) and growth rate of a quarterly series `y` (deviation from its steady state `yss`, which grows at the rate
`G`). `type`: 1 sum, 2 average, 3 last quarter, 4 geometric average, 5 to 8 with a second series `aux = (y, yss, type, islog, GYTREND0)`.
`replicate`: as `replicate_dynare_bugs` (type 4 of a series that changes sign: complex numbers).
"""
function quarterly2annual(y::AbstractVector, yss::Real, G::Real=0.0; type::Int=1, islog::Int=0, aux=nothing, replicate::Bool=false)
    y, yss, G = Float64.(y), Float64(yss), Float64(G)
    local yaux, yauxss, Ga, ta
    if aux !== nothing
        yaux, yauxss, Ga, ta = Float64.(aux.y), Float64(aux.yss), Float64(aux.GYTREND0), aux.type
        if aux.islog != 0
            yaux = _qexp.(yaux .+ yauxss)
            yauxss = _qexp(yauxss)
            yaux = yaux .- yauxss
        end
    elseif type > 4
        _psd_stop("TYPE>4 requires auxiliary variable!")
    end
    if islog == 2
        y = accumulate(+, y); yss = 0.0; islog = 1               # one after the other, as Octave (cumsum adds in pairs)
    end
    if islog == 1
        y = _qexp.(y .+ yss)
        yss = _qexp(yss)
        y = y .- yss
    end
    e1, e2, e3 = _qexp(-G), _qexp(-G * 2), _qexp(-G * 3)
    if type == 1 || type == 2
        yass = yss * (e3 + e2 + e1 + 1)
        tmp = _q_lag(y, 3) .* e3 .+ _q_lag(y, 2) .* e2 .+ _q_lag(y, 1) .* e1 .+ y
        if type == 2
            yass /= 4; tmp = tmp ./ 4
        end
        ya = tmp[4:4:end]
    elseif type == 3
        yass = yss
        ya = y[4:4:end]
    elseif type == 4
        yass = yss * _qexp(-G * 3 / 2)
        s = y .+ yss
        tmp = _q_lag(s, 3) .* e3 .* _q_lag(s, 2) .* e2 .* _q_lag(s, 1) .* e1 .* s
        if any(<(0), tmp)
            dynare_bug("q2a-type-4-complex", replicate) ||
                _psd_stop("q2a type 4 (the geometric average over a year) needs a series that keeps its sign: with its steady state added, this one changes sign within a year, " *
                          "and the fourth root is not a real number (Dynare 7.2 goes on with complex numbers)")
            tmp = complex.(tmp)
        end
        ya = ((octave_exact() && eltype(tmp) == Float64 ? _gpow.(tmp, 0.25) : tmp .^ (1 / 4)) .- yass)[4:4:end]
    elseif type in (5, 6, 7)
        t = ta[1]
        yn = (y .+ yss) .* (yaux .+ yauxss) .- yss * yauxss
        yna, ynass = quarterly2annual(yn, yss * yauxss, G + Ga; type=t, replicate=replicate)
        if type == 7
            ya, yass = yna, ynass
            G += Ga
        else
            yra, yrass = quarterly2annual(yaux, yauxss, Ga; type=type == 5 ? t : 2, replicate=replicate)
            yass = ynass / yrass
            ya = (yna .+ ynass) ./ (yra .+ yrass) .- yass
        end
    elseif type == 8
        length(ta) >= 2 || _psd_stop("q2a type 8 (ratio) needs two types in aux.type (numerator and denominator)")
        yna, ynass = quarterly2annual(y, yss, G; type=ta[1], replicate=replicate)
        yda, ydass = quarterly2annual(yaux, yauxss, Ga; type=ta[2], replicate=replicate)
        yass = ynass / ydass
        ya = (yna .+ ynass) ./ (yda .+ ydass) .- yass
        G -= Ga
    else
        _psd_stop("Wrong type input")
    end
    gyass = _qexp(4 * G) - 1
    gya = (ya .+ yass) ./ (_q_lag(ya, 1) .+ yass) .* _qexp(4 * G) .- 1 .- gyass
    if islog != 0
        ya = _qlog.(ya .+ yass)
        yass = _qlog(yass)
        ya = ya .- yass
    end
    ya, yass, gya, gyass
end

"The difference between the annual total (the last row) and the sum of the annual contributions, shared among the contributions (`cumfix`: equally, else by size)."
function _q2a_spread!(x::Matrix{<:Number}, cumfix)
    n = size(x, 1) - 1
    for t in axes(x, 2)
        total, sz = zero(eltype(x)), 0.0
        for i in 1:n; total += x[i, t]; sz += abs(x[i, t]); end
        res = x[end, t] - total
        for i in 1:n
            x[i, t] += cumfix == 0 ? res * (abs(x[i, t]) / sz) : res / n
        end
    end
    x
end
"`annualiz` of annualized_shock_decomposition.m for one variable: `z` (components, quarters). Returns the matrices q2a.plot asks for (growth rate 1, level 2, else both) and their steady states."
function _q2a_annualize(z::Matrix{Float64}, t0::Int, q, aux, ss, replicate::Bool)
    from = mod(t0 - 4, 4) + 1                                    # min((t0-3):-4:1)
    za, gza = Vector{<:Number}[], Vector{<:Number}[]
    yass = gyass = NaN
    for k in axes(z, 1)
        a = aux === nothing ? nothing : merge(aux, (y=aux.y[k, from:end],))
        ya, yass, gya, gyass = quarterly2annual(z[k, from:end], ss, q.GYTREND0; type=q.type, islog=q.islog, aux=a, replicate=replicate)
        push!(za, ya); push!(gza, gya)
    end
    # type 4 of a series that changes sign, as Dynare: complex numbers, of which a figure shows the real parts
    stack_(v) = (T = any(x -> eltype(x) <: Complex, v) ? ComplexF64 : Float64; permutedims(reduce(hcat, Vector{T}[Vector{T}(x) for x in v])))
    A, B = real.(_q2a_spread!(stack_(za), q.cumfix)), real.(_q2a_spread!(stack_(gza), q.cumfix))
    yass, gyass = real(yass), real(gyass)
    q.plot == 1 ? ([B], [gyass]) : q.plot == 2 ? ([A], [yass]) : ([A, B], [yass, gyass])
end

"The entries of `options_.plot_shock_decomp.q2a`, or `nothing` when it is not a structure."
function _q2a_entries(O)
    q = _getpath(O, "plot_shock_decomp.q2a", nothing)
    q isa MStruct && return isempty(keys(q)) ? nothing : MStruct[q]
    q isa SArray && !isempty(q.names) && return q.items
    nothing
end
"The entry of one variable, with plot_shock_decomposition.m's defaults."
function _q2a_entry(entries, name)
    hit = [e for e in entries if string(get(e, "qname", "")) == name]
    isempty(hit) && _psd_stop("q2a has no entry with qname='$name': Dynare stops when a plotted variable is missing from options_.plot_shock_decomp.q2a (list only variables that have one)")
    length(hit) > 1 && _psd_stop("q2a has several entries with qname='$name'")
    e = hit[1]
    num(k, d) = (v = get(e, k, nothing); v === nothing || _empty_field(v) ? Float64(d) : Float64(first(farr(v))))
    aux = nothing
    a = get(e, "aux", nothing)
    if a isa MStruct
        y = get(a, "y", nothing)
        y isa AbstractString || _psd_stop("q2a.aux.y must be the name of a variable")
        for k in ("type", "islog", "GYTREND0")
            haskey(a, k) || _psd_stop("q2a.aux has no field $k")
        end
        aux = (name=String(y), type=Int.(vec(farr(a["type"]))), islog=Int(first(farr(a["islog"]))), GYTREND0=Float64(first(farr(a["GYTREND0"]))))
    end
    (type=Int(num("type", 1)), islog=Int(num("islog", 0)), GYTREND0=num("GYTREND0", 0), cumfix=num("cumfix", 1), plot=Int(num("plot", 1)), aux=aux, entry=e)
end
"The labels of the annual level and growth rate (annualized_shock_decomposition.m, which stops where it has defined none: bug `q2a-without-name-stops`)."
function _q2a_names(q, name, replicate::Bool)
    e, mytype = q.entry, q.type
    level = growth = nothing
    if haskey(e, "name")
        level = string(e["name"])
        mytype == 2 ? (growth = "PHI" * level) : mytype != 0 && (growth = "G" * level)
        haskey(e, "gname") && (growth = string(e["gname"]))
        tex = mytype != 0 || haskey(e, "tex_gname")
        growth === nothing || tex || (growth = nothing)
        mytype = 0
    end
    mytype == 0 || (level = name * "_A")
    if level === nothing || growth === nothing
        dynare_bug("q2a-without-name-stops", replicate) &&
            _psd_stop("'$(level === nothing ? "mytxt" : "gtxt")' undefined: Dynare 7.2 needs options_.plot_shock_decomp.q2a.name (with type 0 also gname and tex_gname) and stops without it")
        level === nothing && (level = name * "_A")
        growth = haskey(e, "gname") ? string(e["gname"]) : (q.type == 2 ? "PHI" : "G") * level
    end
    q.plot == 1 ? [growth] : q.plot == 2 ? [level] : [level, growth]
end

# ------------------------------------------------------------------------------------------------ the stored decompositions
"What one `plot_shock_decomposition` reads: the workspace, the rows of the stored decompositions with their steady states, and the options that do not change on the way."
struct _PsdSource
    ws::Any
    rows::Vector{String}
    ss::Vector{Float64}
    icd::Bool
    ftype::String
    groups::String
    columns::Vector{String}                       # shocks (or variables, for initial conditions)
end
function _psd_stored(s::_PsdSource, realtime::Int, vintage::Int)
    oo = s.ws.oo_
    z = if realtime == 0
        if !isempty(s.ftype)
            f = get(oo, "forecast_shock_decomposition", nothing)
            f isa MStruct && haskey(f, s.ftype) || _psd_stop("oo_.forecast_shock_decomposition.$(s.ftype) is missing")
            f[s.ftype]
        else
            k = s.icd ? "initval_decomposition" : "shock_decomposition"
            haskey(oo, k) || _psd_stop("oo_.$k is missing")
            oo[k]
        end
    else
        realtime in (1, 2, 3) || _psd_stop("realtime=$realtime is not 0, 1, 2 or 3")
        field = realtime == 1 ? "realtime_shock_decomposition" : realtime == 3 ? "realtime_forecast_shock_decomposition" :
                vintage != 0 ? "realtime_conditional_shock_decomposition" : "conditional_shock_decomposition"
        if realtime == 2 && vintage == 0
            info = get(oo, "shock_decomposition_info", nothing)
            info isa MStruct && haskey(info, "realtime_conditional_shock_decomposition") ||
                _psd_stop("realtime=2 needs shock_decomp.forecast: oo_.shock_decomposition_info has no realtime_conditional_shock_decomposition (Dynare stops)")
        end
        key = vintage != 0 ? "time_$vintage" : "pool"
        f = get(oo, field, nothing)
        f isa MStruct && haskey(f, key) ||
            _psd_stop("oo_.$field.$key does not exist (realtime_shock_decomposition has not stored it: see forecast and save_realtime)")
        f[key]
    end
    ndims(z) == 2 ? reshape(Matrix{Float64}(z), size(z, 1), size(z, 2), 1) : Array{Float64,3}(z)
end
"make_the_groups: the decomposition by the groups of the shock_groups block, with the labels of its components."
function _psd_grouped(s::_PsdSource, z)
    isempty(s.groups) && return z, vcat(s.columns, [s.icd ? "All shocks" : "Initial values"])
    d = group_shocks(ShockDecomposition(z=z, endo_names=s.rows, columns=vcat(s.columns, ["initial_conditions", "smoothed"])); model=s.ws.model, name=s.groups)
    d.z, d.columns[1:end-1]
end
function _psd_diff(z)
    y = copy(z)
    y[:, :, 2:end] = z[:, :, 2:end] .- z[:, :, 1:end-1]
    y[:, :, 1] .= NaN
    y
end
"`plot_shock_decomposition(..., get_decomp_only)` with type qoq: the rows `names` and their steady states."
function _psd_quarterly(s::_PsdSource, realtime, vintage, names, diff, flip)
    iv = [findfirst(==(v), s.rows) for v in names]
    any(isnothing, iv) && _psd_stop("variable $(names[findfirst(isnothing, iv)]) is not in the decomposition")
    z, sv = _psd_grouped(s, _psd_stored(s, realtime, vintage))[1][iv, :, :], s.ss[iv]
    diff && ((z, sv) = (_psd_diff(z), sv .* 0))
    flip && ((z, sv) = (-z, -sv))
    z, sv
end

"`pool(:,:,k) = value`, the gap filled with zeros."
function _psd_put(pool, k, value)
    pool === nothing && (pool = zeros(size(value, 1), size(value, 2), 0))
    size(pool, 3) < k && (pool = cat(pool, zeros(size(value, 1), size(value, 2), k - size(pool, 3)); dims=3))
    pool[:, :, k] = value
    pool
end
"""
The realtime part of annualized_shock_decomposition.m for one variable: the annual decompositions of every year-end vintage, then the one that `realtime` and
`vintage` select. Returns `(z (rows, components, years), annual steady states)`.
"""
function _psd_realtime_annual(s::_PsdSource, q, name, realtime, vintage, t0, nobs, forecast, diff, flip)
    forecast % 4 == 0 || _psd_stop("q2a with a realtime decomposition needs shock_decomp.forecast to be a multiple of 4")
    nf = forecast ÷ 4
    asked = vintage
    if vintage != 0 && !(vintage in t0:4:nobs)
        later = filter(>(vintage), t0:4:nobs)
        isempty(later) && _psd_stop("vintage $vintage lies after the last year-end vintage")
        vintage = first(later)
    end
    ssq = s.ss[findfirst(==(name), s.rows)]
    asslast = Float64[]
    function decompose(v, width=0)
        z = _psd_quarterly(s, 1, v, [name], diff, flip)[1]
        a = nothing
        if q.aux !== nothing
            y, yss = _psd_quarterly(s, 1, v, [q.aux.name], diff, flip)
            a = merge(q.aux, (y=y[1, :, :], yss=yss[1]))
        end
        if width > size(z, 3)
            pad = fill(NaN, 1, size(z, 2), width - size(z, 3))
            z = cat(z, pad; dims=3)
            a === nothing || (a = merge(a, (y=hcat(a.y, pad[1, :, :]),)))
        end
        out, asslast = _q2a_annualize(z[1, :, :], t0, q, a, ssq, _model_replicate_bugs(s.ws.model))
        permutedims(cat(out...; dims=3), (3, 1, 2)), size(z, 3)
    end
    shock, fcast, cond = Dict{Int,Array{Float64,3}}(), Dict{Int,Array{Float64,3}}(), Dict{Int,Array{Float64,3}}()
    ps = pf = pc = nothing
    init = 1
    for i in t0:4:nobs
        yr = i ÷ 4
        z, width = decompose(i)
        ps = init == 1 ? copy(z) : _psd_put(ps, yr, z[:, :, end-nf])
        shock[yr] = z
        if forecast != 0
            if i - 4 < asked < i
                z, _ = decompose(asked, width)
                shock[yr] = z
            end
            fcast[yr] = z[:, :, end-nf:end]
            pf = _psd_put(pf, yr + 1, z[:, :, end-nf+1])
            if init > nf
                function conditional(back, ahead)
                    y = yr - back
                    haskey(fcast, y) || _psd_stop("there is no annual forecast decomposition of year $y")
                    f = fcast[y][:, :, 1:ahead]
                    x = ps[:, :, y:yr]
                    size(x) == size(f) || _psd_stop("the annual realtime and forecast decompositions have different lengths")
                    local w = x .- f                              # its own name: a closure shares the variables of the function around it
                    w[:, end-1, :] .+= f[:, end, :]
                    w[:, end, :] = x[:, end, :]
                    cond[y] = w
                end
                c = conditional(nf, nf + 1)
                if i == nobs
                    for back in nf-1:-1:1
                        pc = _psd_put(pc, yr - back + 1, conditional(back, back + 1)[:, :, 2])
                    end
                end
                pc = _psd_put(pc, yr - nf + 1, c[:, :, 2])
            end
        end
        init += 1
    end
    store, pool = realtime == 1 ? (shock, ps) : realtime == 2 ? (cond, pc) : (fcast, pf)
    if vintage != 0
        haskey(store, vintage ÷ 4) || _psd_stop("there is no annual decomposition of year $(vintage ÷ 4)")
        return store[vintage÷4], asslast
    end
    pool === nothing && _psd_stop("there is no annual rolling decomposition: too few year-end vintages")
    pool, asslast
end

# ------------------------------------------------------------------------------------------------ what is drawn
"""
`(date, known)`: the date of the first period of the decompositions, and whether it is one of the calendar. It is `own` (`shock_decomposition`'s own figure: the date of its data);
options_.initial_date; else the date of the data (bug `plot-decomposition-forgets-dates`: Dynare forgets it and counts from 1Y, or 1Q1 with a `type`, as JDyn does for data without
dates, for weekly and daily data, for a `type` with data that are not quarterly, and where plot_init_date and plot_end_date are written in these numbers).
"""
function _psd_first_period(ws, type::String, periods::Int, p::String, own=nothing)
    number = isempty(type) ? (1, 1) : (4, 5)                                                # '1Y' or '1Q1'
    fits(d) = d[1] in (isempty(type) ? (1, 2, 4, 12) : (4,))
    own !== nothing && fits(own) && return own, own != number
    user = own === nothing ? _psd_date(get(ws.options_, "initial_date", nothing), "initial_date") : nothing
    user !== nothing && return user, true
    sample = own === nothing ? get(ws.state, :sd_sample_date, nothing) : nothing
    (sample === nothing || !fits(sample) || sample == number) && return number, false
    function holds(first_, d)
        d[1] == 1 && first_[1] != 1 && return _q_year(first_[2], first_[1]) <= d[2] <= _q_year(first_[2] + periods - 1, first_[1])       # the years of type=aoa
        d[1] == first_[1] && 0 <= d[2] - first_[2] < periods
    end
    plot = [d for d in (_psd_date(_getpath(ws.options_, p * k, nothing), p * k) for k in ("plot_init_date", "plot_end_date")) if d !== nothing]
    !isempty(plot) && all(d -> holds(number, d), plot) && !all(d -> holds(sample, d), plot) && return number, false
    dynare_bug("plot-decomposition-forgets-dates", _model_replicate_bugs(ws.model)) && return number, false
    sample, true
end

"""
What plot_shock_decomposition.m hands to graph_decomp.m: a named tuple with `z` (variables, components + 1, periods), `ss`, `names`, `labels`, the first date
`(freq, time)`, `title` (the text it adds to the figure's name) and `parameter_set`; `nothing` when the plot dates leave nothing. `crop=false`: before the plot dates (`get_decomp_only`).
`initial`: the date of the first period where the statement knows it. `added`: the last periods are a forecast; `sample_end` is then the last date before them (with `type=aoa`
the last year whose fourth quarter is in the sample).
"""
function shock_decomposition_plot_data(ws, vars::Vector{String}; icd::Bool=false, crop::Bool=true, initial=nothing, added::Int=0)
    O, oo, m = ws.options_, ws.oo_, ws.model
    replicate = _model_replicate_bugs(m)
    pre = "plot_shock_decomp."
    p = icd ? "initial_condition_decomp." : pre
    text(k) = (v = _getpath(O, p * k, ""); v isa AbstractString ? String(v) : "")
    int(k) = (v = _getpath(O, pre * k, 0.0); v isa Real ? Int(v) : 0)
    flag(k) = _truthy_opt(_getpath(O, p * k, false))
    type = text("type")
    type in ("", "qoq", "yoy", "aoa") || _psd_stop("Wrong type")
    realtime, vintage = icd ? (0, 0) : (int("realtime"), int("vintage"))
    diff, flip = flag("diff"), flag("flip")
    ftype = (v = _getpath(O, "shock_decomp.forecast_type", ""); v isa AbstractString && !icd ? String(v) : "")
    groups = icd ? "" : text("use_shock_groups")
    i2s = realtime == 0 ? text("init2shocks") : ""
    # the rows of the stored decompositions: the variables, after squeeze_shock_decomposition those it kept, with the epilogue's where they were computed
    info = get(oo, "shock_decomposition_info", MStruct())
    rows = copy(m.endo_names)
    dr = get(oo, "dr", nothing)
    ssv = dr isa MStruct && haskey(dr, "ys") ? dr.ys : oo.steady_state
    ss = Float64.(vec(farr(ssv)))
    kept = haskey(info, "i_var") ? Int.(vec(farr(info.i_var))) : nothing
    epi = haskey(info, "epilogue_steady_state") ? epilogue_names(epilogue(m)) : String[]
    if (kept !== nothing && maximum(kept) > orig_endo_nbr(m)) || any(in(epi), vars)
        append!(rows, epi)
        ss = Float64.(vec(farr(info.epilogue_steady_state)))
    end
    if kept !== nothing
        rows = rows[kept]
        length(ss) == length(rows) || (ss = ss[kept])
    end
    src = _PsdSource(ws, rows, ss, icd, ftype, groups, icd ? copy(m.endo_names) : copy(m.exo_names))
    names = isempty(vars) ? [v for v in orig_endo_names(m) if v in rows] : unique(vars)
    iv = [findfirst(==(v), rows) for v in names]
    any(isnothing, iv) && _psd_stop("variable $(names[findfirst(isnothing, iv)]) is not in the decomposition")
    iv, asked = Int.(iv), names

    title = ""
    z = _psd_stored(src, realtime, vintage)
    first_date, known = _psd_first_period(ws, type, size(z, 3), p, initial)
    start = first_date
    sample_end = added > 0 ? (start[1], start[2] + size(z, 3) - added - 1) : nothing
    added > 0 && type == "aoa" && start[1] == 4 && (sample_end = (1, _q_year(sample_end[2], 4) - (_q_sub(sample_end[2], 4) != 4)))
    forecast = (v = _getpath(O, "shock_decomp.forecast", 0.0); v isa Real ? Int(v) : 0)
    nobs = 0
    if realtime != 0
        nv = get(O, "nobs", NaN)
        nv isa Real && isfinite(nv) || _psd_stop("options_.nobs is not set")
        nobs = Int(nv)
        ahead = vintage != 0 ? min(forecast, nobs - vintage) : forecast
        if realtime == 1
            title = vintage != 0 ? " realtime (vintage $(date2string(start[2] + vintage - 1, start[1])))" : " realtime (rolling)"
        else
            kind = realtime == 2 ? "conditional forecast" : "forecast"
            if vintage != 0
                start = (start[1], start[2] + vintage - 1)
                title = " $ahead-step ahead $kind (given $(date2string(start[2], start[1])))"
            else
                title = " 1-step ahead $kind (rolling)"
            end
        end
    elseif !isempty(ftype)
        title = " $ftype forecast"
    end
    if !isempty(i2s)
        if icd                                      # initial_condition_decomposition.m: those initial conditions join the shocks
            for (a, _) in init2shocks(m, i2s)
                j = findfirst(==(a), m.endo_names)
                z[:, end-1, :] .+= z[:, j, :]
                z[:, j, :] .= 0.0
            end
        else
            haskey(oo, "initval_decomposition") || _psd_initval!(ws)
            zi = Array{Float64,3}(oo["initval_decomposition"])
            for (a, b) in init2shocks(m, i2s)
                j = findfirst(==(a), m.endo_names)
                if b !== nothing
                    jj = findfirst(==(b), m.exo_names)
                    src.columns[jj] *= " + " * a
                    z[:, jj, :] .+= zi[:, j, axes(z, 3)]
                else
                    z[:, end, :] .-= zi[:, j, axes(z, 3)]
                end
                z[:, end-1, :] .-= zi[:, j, axes(z, 3)]
            end
        end
    end
    isempty(i2s) || isempty(groups) || (src = _PsdSource(ws, rows, ss, icd, ftype, groups, copy(m.exo_names)))
    z, labels = _psd_grouped(src, z)
    icd && !isempty(i2s) && (labels[end] = _all_shocks_label(init2shocks(m, i2s)))
    universe = isempty(groups) ? (icd ? copy(m.endo_names) : copy(m.exo_names)) : labels[1:end-1]
    z, s = z[iv, :, :], ss[iv]

    entries = type == "aoa" ? _q2a_entries(O) : nothing
    annual = nothing
    if entries !== nothing && realtime != 0
        known || _psd_stop("q2a with a realtime decomposition needs options_.initial_date (Dynare stops with 'Invalid input' when it is empty)")
        sv = _getpath(O, "shock_decomp.save_realtime", nothing)
        save = sv === nothing || _empty_field(sv) ? Int[] : Int.(vec(farr(sv)))
        q4 = [t for t in save if _q_sub(first_date[2] + t - 1, first_date[1]) == 4]
        isempty(q4) && _psd_stop("the realtime decompositions are not stored in Q4! Please check your dates and settings.")
        out, lab, sss = Array{Float64,3}[], String[], Float64[]
        for v in names
            q = _q2a_entry(entries, v)
            x, xs = _psd_realtime_annual(src, q, v, realtime, vintage, minimum(q4), nobs, forecast, diff, flip)
            push!(out, x); append!(lab, _q2a_names(q, v, replicate)); append!(sss, xs)
        end
        annual = (cat(out...; dims=1), lab, sss)
    end
    if diff
        z = _psd_diff(z); s = s .* 0
    end
    d0, d1 = _psd_date(_getpath(O, p * "plot_init_date", nothing), p * "plot_init_date"), _psd_date(_getpath(O, p * "plot_end_date", nothing), p * "plot_end_date")
    if type == "yoy"
        size(z, 3) >= 4 || _psd_stop("type=yoy needs at least four periods")
        z = z[:, :, 1:end-3] .+ z[:, :, 2:end-2] .+ z[:, :, 3:end-1] .+ z[:, :, 4:end]
        start = (start[1], start[2] + 3)
        s = 4 .* s
    elseif type == "aoa"
        unasked = false
        start[1] == 4 || _psd_stop("type=aoa needs quarterly dates")
        sub, year = _q_sub(start[2], 4), _q_year(start[2], 4)
        t0 = sub == 1 ? 1 : 4 - sub + 2
        full = sub == 1 ? year : year + 1
        if realtime == 0
            t0 += 3
            unasked = d0 === nothing
            unasked && (d0 = (4, start[2] + t0))                 # Dynare: the first quarter of the second full year
        end
        if entries !== nothing
            if realtime == 0
                out, lab, sss = Array{Float64,3}[], String[], Float64[]
                for (k, v) in enumerate(names)
                    q = _q2a_entry(entries, v)
                    y = nothing
                    if q.aux !== nothing
                        dynare_bug("q2a-aux-without-realtime-stops", replicate) &&
                            _psd_stop("Dynare 7.2 cannot use q2a.aux without realtime: it reads the auxiliary variable's decomposition wrongly and stops (plot_shock_decomposition.m)")
                        # its quarterly decomposition, as the realtime branch takes it (the sign of flip comes at the end)
                        ya, yss = _psd_quarterly(src, 0, 0, [q.aux.name], diff, false)
                        y = merge(q.aux, (y=ya[1, :, :], yss=yss[1]))
                    end
                    a, b = _q2a_annualize(z[k, :, :], t0, q, y, s[k], replicate)
                    push!(out, permutedims(cat(a...; dims=3), (3, 1, 2))); append!(lab, _q2a_names(q, v, replicate)); append!(sss, b)
                end
                annual = (cat(out...; dims=1), lab, sss)
            end
            z, names, s = annual
            diff && realtime != 0 && (s = s .* 0)
            start = (1, realtime < 2 || vintage == 0 ? full : year)
        else
            z = z[:, :, 5-sub:4:end]
            start = (1, year)
        end
        yr(d) = d === nothing ? nothing : (1, d[1] == 1 ? d[2] : _q_year(d[2], d[1]))
        d0, d1 = yr(d0), yr(d1)
        # levels have a value in the first full year too; growth rates need the year before
        levels = entries === nothing || all(v -> _q2a_entry(entries, v).plot == 2, asked)
        k = full - start[2] + 1
        unasked && levels && 1 <= k <= size(z, 3) && all(isfinite, view(z, :, :, k)) && !dynare_bug("aoa-decomposition-first-year-dropped", replicate) && (d0 = (1, full))
    end
    flip && ((z, s) = (-z, -s))
    isempty(groups) || (title *= " group $groups")
    flip && (title *= " flip")
    diff && (title *= " diff")
    isempty(i2s) || icd || (title *= " init2shocks")
    pset = _psd_parameter_set(info, icd, realtime, vintage, ftype)
    if crop
        a, b = 1, size(z, 3)
        for d in (d0, d1)
            d === nothing || d[1] == start[1] || _psd_stop("plot_init_date / plot_end_date do not have the frequency of the decomposition's dates")
        end
        first_ = start[2]
        shown(t, f) = date2string(t, f)
        # a plot date outside the sample: Dynare stops inside the warning meant to report it
        function outside(key, d, note, stop)
            dynare_bug("plot-dates-outside-sample-stop", replicate) && _psd_stop(stop)
            @warn "plot_shock_decomposition: $key $(shown(d[2], d[1])) is outside the plotted sample ($(shown(first_, start[1])) to $(shown(first_ + size(z, 3) - 1, start[1]))): $note"
        end
        its_own = "(Dynare 7.2 stops in its own warning: sprintf of a dates object)"
        nothing_left = false
        if d0 !== nothing
            hit = d0[2] - first_ + 1
            if 1 <= hit <= b
                a = hit
            else
                nothing_left = hit > b
                outside("plot_init_date", d0, nothing_left ? "there is nothing to plot" : "the figures start at the first period", "plot_init_date $(shown(d0[2], d0[1])) is not in the sample $its_own")
            end
        end
        if d1 !== nothing && !nothing_left
            hit = d1[2] - first_ + 1
            if hit > b
                outside("plot_end_date", d1, "the figures end at the last period", "plot_end_date $(shown(d1[2], d1[1])) is after the last observation $its_own")
            elseif hit < a
                nothing_left = true
                outside("plot_end_date", d1, "there is nothing to plot", "plot_end_date lies before the first plotted period")
            else
                b = hit
            end
        end
        nothing_left && return nothing
        z = z[:, :, a:b]
        start = (start[1], first_ + a - 1)
    end
    (z=z, ss=s, names=collect(String, names), labels=labels, start=start, title=title, parameter_set=pset, type=type, icd=icd, grouped=!isempty(groups), realtime=realtime, vintage=vintage, sample_end=sample_end,
     universe=universe, entities=Dict{String,String}(l => first(split(l, " + ")) for l in labels if !(l in universe)))
end
_truthy_opt(v) = v === true || (v isa Real && v != 0) || (v isa AbstractString && !(v in ("", "0", "false")))
function _psd_parameter_set(info, icd, realtime, vintage, ftype)
    at = icd ? "initval_decomposition." : realtime == 1 ? "realtime_shock_decomposition." : realtime == 2 ? "realtime_conditional_shock_decomposition." :
         realtime == 3 ? "realtime_forecast_shock_decomposition." : !isempty(ftype) ? "forecast.$ftype." : ""
    v = _getpath(info, at * "parameter_set", nothing)
    v isa AbstractString ? String(v) : "calibration"
end
"oo_.initval_decomposition for `init2shocks` when no initial_condition_decomposition has run (plot_shock_decomposition.m computes it)."
_psd_initval!(ws) = _icd_statement!(ws, Dict{String,Any}())

# ------------------------------------------------------------------------------------------------ figures and spreadsheets
"The 16 largest components, the sum of the others and the initial values (graph_decomp.m, `screen_shocks`)."
function _psd_screen(z1, labels)
    size_ = [sum(abs, z1[i, :]) / size(z1, 2) for i in 1:size(z1, 1)-2]
    order = sortperm([isnan(x) ? -Inf : -x for x in size_]; alg=MergeSort)
    vcat(z1[order[1:16], :], sum(z1[order[17:end], :]; dims=1), z1[end-1:end, :]), vcat(labels[order[1:16]], ["Others", labels[end]])
end
"graph_decomp_detail.m: one panel per component, the component and the rest as stacked bars around the smoothed series, three columns and at most `max_nrows` rows. Without a chosen colour the two greys of Dynare's figure."
function _detail_figures(d::DecompositionPlotData, m; fig_name="", max_nrows::Int=6, scheme::Palettes.Scheme=palette_scheme(m), dynare::Bool=false)
    base = decomposition_figures(d, m; fig_name=fig_name, scheme=scheme, dynare=dynare)
    own = Palettes.changed(scheme)                             # each component in its own colour
    out = Figure[]
    for (p, f) in zip(d.panels, base)
        n = length(p.labels)
        rows = min(cld(n, 3), max_nrows)
        nf = cld(cld(n, 3), rows)
        look = own ? decomposition_looks(d, p.labels, scheme; dynare=dynare) : fill(("#262626", ""), n)
        for jf in 1:nf
            panels = Panel[]
            for i in 1+3rows*(jf-1):min(3rows * jf, n)
                x = Float64.(p.periods)
                push!(panels, Panel(p.labels[i], [Curve(x, p.contributions[i, :]; kind=:bar, color=look[i][1], hatch=look[i][2], label="Individual contrib."),
                                                  Curve(x, p.total .- p.contributions[i, :]; kind=:bar, color="#d9d9d9", label="Residual contrib."),
                                                  Curve(x, p.total; kind=:line, color="#000000", label="smoothed")]; zeroline=true))
                _forecast_line!(panels[end].curves, d.forecast_start, x)
            end
            push!(out, Figure(f.name * "_detail" * (nf > 1 ? "_$jf" : ""), replace(f.title, r"\.$" => " (detail)."), rows, 3, panels;
                              legend=own ? [("Residual contrib.", "#d9d9d9")] : [("Individual contrib.", "#262626"), ("Residual contrib.", "#d9d9d9")]))
        end
    end
    out
end

"""
WriteShockDecomp2Excel.m: a sheet per variable with the date, the contributions, the smoothed series and (first row) the steady state. With periods added by forecast_periods a last column
`Forecast` holds 1 in their rows (`start`: where they start on the axis).
"""
function _write_decomposition_xlsx(ws, D, fig_name, steadystate::Bool, screen::Bool; start=nothing)
    m = ws.model
    n = size(D.z, 2) - 1
    screen = screen && !D.grouped && n > 18
    stem = replace(fig_name * D.title * (screen ? "_screen" : ""), " " => "_", "." => "")
    f, t = D.start
    sheets = Pair{String,Matrix{Any}}[]
    members = D.grouped ? shock_groups(m, _getpath(ws.options_, "plot_shock_decomp.use_shock_groups", "")) : nothing
    for (k, v) in enumerate(D.names)
        z1, lab = D.z[k, :, :], D.labels
        screen && ((z1, lab) = _psd_screen(z1, lab))
        T = size(z1, 2)
        cells = Matrix{Any}(missing, members === nothing ? T + 1 : T + 3 + length(lab), size(z1, 1) + 2 + (start !== nothing))
        cells[1, 1:size(z1, 1)+2] = vcat("Decomposition", lab, "Smoot Var", "Steady State")
        start === nothing || (cells[1, end] = "Forecast")
        for i in 1:T
            cells[i+1, 1] = _q_double(t, f) + (i - 1) / f
            for j in axes(z1, 1)
                cells[i+1, j+1] = isfinite(z1[j, i]) ? z1[j, i] : missing
            end
            start === nothing || (cells[i+1, end] = cells[i+1, 1] > start ? 1.0 : 0.0)
        end
        cells[2, size(z1, 1)+2] = steadystate ? D.ss[k] : 0.0
        if members !== nothing                          # the legend: what each group holds; the last column has the shocks of no group
            groups = [String(first(g)) => String.(collect(last(g))) for g in collect(members)]
            grouped = reduce(vcat, last.(groups); init=String[])
            rest = [x for x in m.exo_names if !(x in grouped)]
            isempty(rest) || push!(groups, String(lab[end]) => rest)
            shown = Dict{String,String}(x => x for x in m.exo_names)          # with init2shocks a shock carries its variable's initial condition
            i2s = _getpath(ws.options_, "plot_shock_decomp.init2shocks", "")
            if D.realtime == 0 && i2s isa AbstractString && !isempty(i2s)
                for (a, b) in init2shocks(m, String(i2s))
                    b === nothing || (shown[b] *= " + " * a)
                end
            end
            cells[T+3, 1] = "Legend."; cells[T+3, 2] = "Shocks include:"
            for (i, l) in enumerate(lab)
                cells[T+3+i, 1] = l
                g = findfirst(q -> first(q) == l, groups)
                g === nothing && continue
                for (j, x) in enumerate(last(groups[g]))
                    j + 1 <= size(cells, 2) || (cells = hcat(cells, Matrix{Any}(missing, size(cells, 1), 1)))
                    cells[T+3+i, j+1] = get(shown, x, x)
                end
            end
        end
        push!(sheets, v => cells)
    end
    dir = joinpath(m.mod_dir, dname(m), "Output")
    mkpath(dir)
    # WriteShockDecomp2Excel.m gives the file of an initial-condition decomposition the name of the shock decomposition's
    kind = D.icd && !dynare_bug("initval-decomposition-file-names", _model_replicate_bugs(m)) ? "_initval_decomposition" : "_shock_decomposition"
    # Dynare's figures have the type in their names, its spreadsheets do not: those of qoq, yoy and aoa overwrite the first one
    mode = isempty(D.type) || dynare_bug("decomposition-spreadsheet-names", _model_replicate_bugs(m)) ? "" : "_" * D.type
    path = joinpath(dir, "$(m.name)$kind$mode$stem.xlsx")
    write_xlsx(path, sheets)
    push!(get!(ws.state, :spreadsheets, String[]), path)
    path
end

"""
The figures and spreadsheets of a decomposition statement, once its results are in `oo_`. As in Dynare `shock_decomposition` draws too, unless it says `nograph`. Returns the figures.
"""
function _decomposition_output!(ws, kind, st)
    O = ws.options_
    icd = kind == "initial_condition_decomposition"
    p = icd ? "initial_condition_decomp." : "plot_shock_decomp."
    flag(k) = _truthy_opt(_getpath(O, p * k, false))
    xls = flag("write_xls")
    draw = _figs_on(ws) && !_optb(ws, "nograph", false) && !any(((k, v),) -> endswith(String(k), "nograph") || startswith(String(k), "no_graph.") ? _truthy_opt(v) : false, collect(get_or(st, "options", Dict{String,Any}())))
    # the annual squeeze is computed even when nothing is drawn: Dynare stops on a bad q2a under nograph too
    squeeze = !icd && _getpath(O, p * "type", "") == "aoa" && _q2a_entries(O) !== nothing
    (xls || draw || squeeze) || return nothing
    flag("interactive") && warn_once(ws.model, "plot_shock_decomposition(interactive): the menus of Dynare's figure windows (MATLAB only) have no counterpart in JDyn's figures")
    vars = String.(get_or(st, "symbol_list", String[]))
    rep = _model_replicate_bugs(ws.model)
    ftype = icd ? "" : (v = _getpath(O, "shock_decomp.forecast_type", ""); v isa AbstractString ? String(v) : "")
    len = isempty(ftype) ? 0 : get(ws.state, :sd_forecast_length, 0)                                # a conditional forecast holds its initial period too
    added = !isempty(ftype) ? len - (ftype == "conditional") : !icd && Int(_getpath(O, p * "realtime", 0.0)) != 0 ? 0 : _sd_added(ws, icd ? "initval_decomposition" : "shock_decomposition")
    own = kind == "shock_decomposition" ? get(ws.state, :decomp_initial_date, nothing) : nothing
    own !== nothing && !(own[1] in (1, 2, 4, 12)) && dynare_bug("plot-decomposition-forgets-dates", rep) &&
        _psd_stop("the date axis of a weekly or daily sample is not supported (Dynare stops)")
    D = shock_decomposition_plot_data(ws, vars; icd=icd, initial=own, added=added)
    D === nothing && return nothing                               # the plot dates leave nothing
    icd && dynare_bug("initval-decomposition-label", _model_replicate_bugs(ws.model)) && (D.labels[end] = "Initial values")          # Dynare's name for what all shocks contribute
    fname = _getpath(O, p * "fig_name", "")
    fig_name = fname isa AbstractString && !isempty(fname) ? " " * fname : ""
    steadystate, screen = flag("steadystate"), icd || flag("screen_shocks")
    f, t = D.start
    x = [_q_double(t, f) + (i - 1) / f for i in axes(D.z, 3)]
    # where the forecast starts: between two bars; from the first bar on when no period of the sample is shown
    start = D.sample_end === nothing ? nothing : x[1] + (D.sample_end[2] - t + 0.5) / f
    line = start === nothing || !(x[1] < start < x[end]) ? nothing : start
    start === nothing || line !== nothing || (start = start > x[end] ? nothing : x[1] - 0.5 / f)
    xls && _write_decomposition_xlsx(ws, D, fig_name, steadystate, screen; start=isempty(ftype) ? start : nothing)
    draw || return nothing
    if !isempty(ftype)
        # graph_decomp.m counts in periods from the first (options_.plot_shock_decomp.forecast_length), whatever the axis shows
        theirs = size(D.z, 3) - len + 1.5
        seen = [v !== nothing && x[1] - 1 / f < v < x[end] + 1 / f for v in (theirs, line)]
        any(seen) && (!all(seen) || abs(theirs - line) > 1e-9) && dynare_bug("forecast-decomposition-line", rep) && (line = theirs)
    end
    n = size(D.z, 2) - 1
    cut = screen && !D.grouped && n > 18
    panels = Any[]
    for (k, v) in enumerate(D.names)
        z1, lab = D.z[k, :, :], D.labels
        cut && ((z1, lab) = _psd_screen(z1, lab))
        c = z1[1:end-1, :]
        up, down = maximum(sum(max.(nan_to_zero.(c), 0.0); dims=1)) * 1.1, minimum(sum(min.(nan_to_zero.(c), 0.0); dims=1)) * 1.1
        up - down < 1e-6 && continue
        push!(panels, (name=v, labels=lab, contributions=c, total=z1[end, :], periods=x, steady_state=D.ss[k]))
    end
    head = icd ? "Initial condition decomposition" : D.vintage != 0 && D.realtime > 1 ? "Shock decomposition" : "Historical shock decomposition"
    d = DecompositionPlotData(var_list=D.names, z=D.z, labels=D.labels, periods=collect(axes(D.z, 3)), steady_state=D.ss, panels=panels, kind=icd ? "initial_conditions" : "shocks",
                              type=D.type, steadystate=steadystate, title=head * D.title * (cut ? " SCREEN" : ""), parameter_set=D.parameter_set, universe=D.universe, entities=D.entities, forecast_start=line)
    scheme = palette_scheme(ws; colormap=_getpath(O, p * "colormap", nothing))
    nm = strip(fig_name)
    fl = D.realtime in (1, 3) && D.vintage != 0 ? Int(_getpath(O, "shock_decomp.forecast", 0.0)) : 0
    figs = flag("detail_plot") ? _detail_figures(d, ws.model; fig_name=nm, max_nrows=Int(_getpath(O, p * "max_nrows", 6.0)), scheme=scheme, dynare=true) :
           decomposition_figures(d, ws.model; fig_name=nm, forecast_length=fl > 0 && isempty(D.type) ? fl : nothing, scheme=scheme, dynare=true)
    _emit_figures!(ws, figs; nograph=false, nodisplay=flag("nodisplay") || _optb(ws, "nodisplay", false))
    figs
end

# ------------------------------------------------------------------------------------------------ with_epilogue
"""
epilogue_shock_decomposition.m: `(augment, zss)`. `augment(z)` appends the rows of the epilogue variables to a decomposition (variables, components + 1, periods): each
component, in levels, goes through the epilogue's dynamic equations; the difference between the epilogue of the smoothed series and the sum of the components is
shared out in proportion to their absolute values. `zss`: the steady states of the variables and the epilogue variables.
"""
function _epilogue_augment(ws, ss, params)
    m = ws.model
    e = epilogue(m)
    names = epilogue_names(e)
    used = Set(u[1] for d in e.defs for u in d.uses)
    iv = [i for (i, v) in enumerate(m.endo_names) if v in used]
    bugs = _optb(ws, "replicate_dynare_bugs", false)
    S = epilogue_static(e, Dict{String,Any}(m.endo_names[i] => [ss[i]] for i in iv); params=params)
    yss = Float64[S[n][1] for n in names]
    function augment(z)
        nc, T = size(z, 2), size(z, 3)
        y = fill(NaN, length(names), nc, T)
        for k in 1:nc
            out = epilogue_dynamic(e, Dict{String,Any}(m.endo_names[i] => z[i, k, :] .+ ss[i] for i in iv); params=params, replicate_dynare_bugs=bugs)
            for (j, n) in enumerate(names)
                y[j, k, :] = out[n] .- yss[j]
            end
        end
        for j in eachindex(names), t in 1:T
            total, sz = 0.0, 0.0
            for k in 1:nc-1; total += y[j, k, t]; sz += abs(y[j, k, t]); end
            res = y[j, nc, t] - total
            for k in 1:nc-1
                y[j, k, t] += res * (abs(y[j, k, t]) / sz)
            end
        end
        cat(z, y; dims=1)
    end
    augment, vcat(ss, yss), names
end
