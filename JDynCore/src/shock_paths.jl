# The `shock_paths` block of perfect foresight (Dynare 7.2): `shock_paths [(learnt_in = ...)]; var x; periods ...; values ...; end;` and
# `exogenize` / `endogenize` paths inside the block.
#
# The JSON of the preprocessor does not hold the expressions of the block faithfully (the text is not valid JSON and the lead and lag
# offsets of expressions such as `learnt_in(2019Y).x(+1)` are lost). What Dynare runs is the function `<fname>.shock_paths_<n>` that the
# preprocessor writes for every block, with the `M_.shock_paths` entry of driver.m (learnt_in, evaluation_function, contains_date,
# contains_endval): a second run of the preprocessor (MATLAB language, in a scratch folder) gives both, and JDyn's MATLAB interpreter runs
# the functions in the loops of perfect_foresight_with_expectation_errors_setup.m (information sets) and make_ex_.m. The exogenize /
# endogenize part of the block is the controlled-paths machinery (M_.perfect_foresight_controlled_paths with the block's learnt_in).
# Follows pydyn/results_sp.py and pydyn/submodels.py (GPL-3.0-or-later).

"One `M_.shock_paths` entry of the preprocessor's driver: the block's learnt_in (an Int, or a `(frequency, time)` date), the function and its text."
struct SPEntry
    learnt_in::Any
    name::String
    contains_date::Bool
    contains_endval::Bool
    text::String
    database::Vector{String}          # M_.database of the driver (the names of the databases the expressions refer to)
end

"The `M_.shock_paths` entries of the driver the preprocessor writes for the .mod file (a scratch run), in the order of the statements."
function _sp_entries(m::Model)
    get!(m.cache, :shock_paths_entries) do
        exe = find_preprocessor()
        modfile = joinpath(m.mod_dir, m.name * ".mod")
        isfile(modfile) || throw(ModelError("shock_paths: the .mod file $modfile is needed (the JSON of the preprocessor does not hold the expressions of the block)"))
        text = macro_expanded_text(modfile)
        text = replace(text, r"\bmodel\s*\(([^()]*)\)" => s -> begin
            inner = join(filter(o -> strip(o) != "use_dll", split(match(r"\(([^()]*)\)", s).captures[1], ",")), ",")
            isempty(strip(inner)) ? "model" : "model($inner)"
        end)
        tmp = mktempdir()
        try
            write(joinpath(tmp, m.name * ".mod"), text)
            out = IOBuffer(); err = IOBuffer()
            proc = run(pipeline(ignorestatus(Cmd(`$exe $(m.name).mod nolog -I$(m.mod_dir)`; dir=tmp)); stdout=out, stderr=err))
            drv = joinpath(tmp, "+" * m.name, "driver.m")
            (proc.exitcode == 0 && isfile(drv)) ||
                throw(ModelError("shock_paths: the preprocessor failed on a second run (MATLAB output):\n$(String(take!(out)))\n$(String(take!(err)))"))
            dtxt = read(drv, String)
            db = String[]
            md = match(r"^M_\.database = \{([^}]*)\};"m, dtxt)
            md === nothing || (db = String[strip(s, ['\'', ' ']) for s in split(md.captures[1], ",") if !isempty(strip(s))])
            ents = SPEntry[]
            for mt in eachmatch(r"^M_\.shock_paths = \[M_\.shock_paths; struct\('learnt_in', (.+?), 'evaluation_function', '[^']*\.(\w+)', 'contains_date', (true|false), 'contains_endval', (true|false)\)\];"m, dtxt)
                f = joinpath(tmp, "+" * m.name, mt.captures[2] * ".m")
                isfile(f) || throw(ModelError("shock_paths: the preprocessor wrote no function for the block ($(mt.captures[2]).m)"))
                li = strip(mt.captures[1])
                lit = _pf_date_literal(li)
                learnt = lit !== nothing ? lit : (v = tryparse(Int, li); v === nothing ? throw(ModelError("shock_paths: unexpected learnt_in $li in the driver")) : v)
                push!(ents, SPEntry(learnt, String(mt.captures[2]), mt.captures[3] == "true", mt.captures[4] == "true", read(f, String), db))
            end
            ents
        finally
            rm(tmp; recursive=true, force=true)
        end
    end
end

"The interpreter unit of an entry: a wrapper that builds `first_simulation_period` (a dates object or empty) and calls the generated function."
function _sp_unit(m::Model, e::SPEntry, first_literal)
    key = (e.name, first_literal)
    cache = get!(m.cache, :shock_paths_units, Dict{Any,Any}())
    haskey(cache, key) && return cache[key]
    wrapper = "function out = sp_wrap__(exo_paths, p, periods, M_, oo_)\n" *
              "first_simulation_period = $(first_literal === nothing ? "[]" : first_literal);\n" *
              "out = $(e.name)(exo_paths, p, periods, first_simulation_period, M_, oo_);\nend\n"
    body, funcs = try
        mparse(wrapper * e.text)
    catch ex
        ex isa ParseError || rethrow()
        throw(ModelError("shock_paths: cannot parse the generated $(e.name).m: $(ex.msg)"))
    end
    I = Interp(m.mod_dir, nothing)
    u = Unit(e.name * ".m", body, funcs)
    cache[key] = (I, u)
end

"`feval(M_.shock_paths(i).evaluation_function, exo_paths, p, periods, first_simulation_period, M_, oo_)` of Dynare's loops."
function _sp_feval(m::Model, e::SPEntry, paths::Array{Float64,3}, p::Int, periods::Int, first_literal, xss::Vector{Float64})
    I, u = _sp_unit(m, e, first_literal)
    if !isempty(e.database) && occursin("extract_from_database", e.text)
        throw(ModelError("shock_paths: databases (dseries or tables of the MATLAB workspace) in the expressions of the block are not supported by JDyn"))
    end
    M_ = MStruct(); M_.exo_nbr = Float64(m.n_exo); M_.database = Cell(Any[String(s) for s in e.database], (1, length(e.database)))
    oo_ = MStruct(); oo_.exo_steady_state = reshape(copy(xss), :, 1)
    I.steps = 0
    out = try
        call_user(I, u.main, u.funcs, Any[paths, Float64(p), Float64(periods), M_, oo_], 1)
    catch ex
        ex isa MatlabError && throw(ModelError("perfect_foresight_with_expectation_errors_setup: shock_paths: $(ex.msg)"))
        ex isa Unsupported && throw(ModelError("perfect_foresight_with_expectation_errors_setup: shock_paths: $(ex.msg)"))
        rethrow()
    end
    r = out[1]
    r isa AbstractArray || throw(ModelError("shock_paths: the function $(e.name) did not return an array"))
    size(r, 1) == size(paths, 1) && size(r, 2) == size(paths, 2) || throw(ModelError("shock_paths: the function $(e.name) returned an array of the wrong size"))
    ndims(r) == 3 ? Array{Float64,3}(r) : reshape(Array{Float64}(r), size(paths))
end

"""
make_ex_.m with `shock_paths` blocks: `x` (n_exo x (lag + periods + lead), the exogenous path of the setup) gets the blocks' paths; a block with a
permanent shock (`contains_endval`) also sets the terminal exogenous steady state (`ws.xss`) and the leads.
"""
function _pf_sp_make_ex(m::Model, ws, x::Matrix{Float64}, periods::Int)
    lag, lead = m.info["maximum_lag"], m.info["maximum_lead"]
    ctx = _pf_date_context(m)
    first = ctx.first
    if first === nothing && any(e -> e.contains_date, ws.sblocks)
        throw(PerfectForesightError("perfect_foresight_setup: the shock_paths block contains dates but neither first_simulation_period nor last_simulation_period option was passed"))
    end
    lit = first === nothing ? nothing : "dates('" * date2string(first[2], first[1]) * "')"
    endval = any(e -> e.contains_endval, ws.sblocks)
    ne = endval ? 1 : 0
    paths = Array{Float64}(undef, m.n_exo, periods + ne, 1)
    for t in 1:periods + ne
        paths[:, t, 1] = lag + t <= size(x, 2) ? x[:, lag+t] : ws.xss
    end
    for e in ws.sblocks
        (e.learnt_in isa Integer && e.learnt_in == 1) || throw(PerfectForesightError("shock_paths(learnt_in=...) is only available with perfect_foresight_with_expectation_errors_setup"))
        for p in 1:(periods + (e.contains_endval ? 1 : 0))
            paths = _sp_feval(m, e, paths, p, periods, lit, ws.xss)
        end
    end
    x = copy(x)
    x[:, lag+1:lag+periods] = paths[:, 1:periods, 1]
    if endval
        ws.xss = Vector{Float64}(paths[:, periods+1, 1])
        lead > 0 && (x[:, lag+periods+1:end] .= ws.xss)
    end
    x
end

"""
The information sets from the `shock_paths` blocks (the `else` branch of perfect_foresight_with_expectation_errors_setup.m):
`(shocks_info[exo, real time, information time], terminal_info[exo, information time])`. `first` is the `(frequency, time)` of
first_simulation_period (or nothing), `first_literal` its `dates('...')` text.
"""
function _pf_pfwee_sp_information(m::Model, ws, periods::Int, first, first_literal)
    nx = m.n_exo
    blocks = ws.sblocks
    if first === nothing && any(e -> e.contains_date || e.learnt_in isa Tuple, blocks)
        throw(PerfectForesightError("perfect_foresight_with_expectations_error_setup: at least one periods statement, or learnt_in option, or learnt_in() namespace in shock_paths block is specified using a date but neither first_simulation_period nor last_simulation_period option was passed"))
    end
    sp = fill(NaN, nx, periods + 1, periods)
    for ip in 1:periods
        sp[:, :, ip] = ip == 1 ? repeat(ws.xss, 1, periods + 1) : sp[:, :, ip-1]
        idx = [i for (i, e) in enumerate(blocks) if e.learnt_in isa Integer && e.learnt_in == ip]
        if first !== nothing
            append!(idx, [i for (i, e) in enumerate(blocks) if e.learnt_in isa Tuple && e.learnt_in[1] == first[1] && e.learnt_in[2] == first[2] + ip - 1])
        end
        for i in idx
            e = blocks[i]
            for p in ip:(periods + (e.contains_endval ? 1 : 0))
                sp = _sp_feval(m, e, sp, p, periods, first_literal, ws.xss)
            end
        end
    end
    sp[:, 1:periods, :], reshape(sp[:, periods+1, :], nx, periods)
end
