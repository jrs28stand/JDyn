# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# Heterogeneous agents: the statements and the functions heterogeneity.* of a .mod file and its MATLAB lines, what Dynare's preprocessor
# writes for them (matlab/+heterogeneity and the driver of Dynare 7.2), ported from pydyn/heterogeneity/host.py.

const HET_M_FILE = "jdyn_heterogeneity_m.json"

_het_is_model(m::Model) = !isempty(get_or(m.raw, "heterogeneity_dimension", []))

# ------------------------------------------------------------------------------------------------ the preprocessor step
"The lines of the driver that declare M_.heterogeneity, M_.heterogeneity_aggregates and the tags, as whole statements."
function _het_driver_lines(text::String)
    out = String[]
    pending = ""
    depth = 0
    for line in eachline(IOBuffer(text))
        if isempty(pending)
            startswith(line, r"\s*M_\.(heterogeneity|heterogeneity_aggregates|equations_tags)\b") || continue
            occursin(".Sigma_e(", line) && continue
        end
        pending = isempty(pending) ? line : pending * "\n" * line
        depth += count(c -> c in "{[(", line) - count(c -> c in "}])", line)
        if depth <= 0 && !endswith(rstrip(line), "...")
            push!(out, replace(pending, "int32(" => "(", r"exist\([^()]*\)\s*==\s*\d+" => "false"))
            pending, depth = "", 0
        end
    end
    join(out, "\n")
end

"""
Dynare 7.2's preprocessor writes the equations of the agents only as MATLAB files (with language=julia it stops after the JSON output).
For a file with heterogeneity_dimension it is run a second time for MATLAB, on the macro-expanded file, in a temporary folder; the
functions and the declarations of the driver go to `$HET_M_FILE` next to modfile.json.
"""
function _heterogeneity_sidecar(exe, modfile, extra_args, jd)
    path = joinpath(jd, HET_M_FILE)
    rm(path; force=true)
    text = read(modfile, String)
    occursin("heterogeneity_dimension", text) || occursin("@#include", text) || return nothing
    name = splitext(basename(modfile))[1]
    mktempdir() do tmp
        expanded = joinpath(tmp, name * ".mod")
        proc = run(pipeline(ignorestatus(Cmd(`$exe $(basename(modfile)) savemacro=$expanded onlymacro $extra_args`; dir=dirname(modfile)));
                            stdout=devnull, stderr=devnull))
        proc.exitcode == 0 && isfile(expanded) && occursin("heterogeneity_dimension", read(expanded, String)) || return
        run(pipeline(ignorestatus(Cmd(`$exe $(name).mod nolog $(_args_after_macros(extra_args, modfile, tmp))`; dir=tmp));
                     stdout=devnull, stderr=devnull))
        pkg = joinpath(tmp, "+" * name)
        driver = joinpath(pkg, "driver.m")
        isfile(driver) || return
        files = Dict{String,String}(splitext(f)[1] => read(joinpath(pkg, f), String) for f in readdir(pkg) if endswith(f, ".m") && f != "driver.m")
        files["driver"] = _het_driver_lines(read(driver, String))
        open(io -> JSON.print(io, files), path, "w")
    end
    nothing
end

"`M_.heterogeneity`, `M_.heterogeneity_aggregates` and the tags of the equations as Dynare's driver writes them, into `M`."
function _het_into_M!(M::MStruct, m::Model)
    t = get!(m.cache, :het_declared) do
        f = _het_files(m)
        sc = Scope()
        sc.vars["M_"] = MStruct()
        exec_block(Interp(), mparse(f["driver"])[1], sc)
        D = sc.vars["M_"]::MStruct
        H = _het_elements(D["heterogeneity"])[1]
        H["set_auxiliary_variables"] = haskey(f, "dynamic_het1_set_auxiliary_variables")
        n = Int(_het_scalar(H["exo_nbr"]))
        m.cache[:het_Sigma_e] = zeros(n, n)
        (D, haskey(f, "set_auxiliary_variables"))
    end
    D, aux = t
    for k in keys(D)
        M[k] = deepcopy(D[k])
    end
    H = _het_elements(M["heterogeneity"])[1]
    H["Sigma_e"] = ret(copy(m.cache[:het_Sigma_e]))
    M.set_auxiliary_variables = aux
    for k in ("dynamic_g1_sparse_rowval", "dynamic_g1_sparse_colval")
        haskey(m.raw, k) && (M[k] = _col(Float64.(m.raw[k])))
    end
    nothing
end

"The fields of M_ that a model with heterogeneous agents has beside the usual ones, as MATLAB lines see them."
const _HET_M_FIELDS = ("heterogeneity", "heterogeneity_aggregates", "equations_tags", "set_auxiliary_variables", "aux_vars", "lead_lag_incidence",
                       "dynamic_g1_sparse_rowval", "dynamic_g1_sparse_colval")
function _het_M(m::Model)
    M = get!(() -> build_M(m), m.cache, :het_M)::MStruct
    _het_elements(M["heterogeneity"])[1]["Sigma_e"] = ret(copy(m.cache[:het_Sigma_e]))
    M
end
_het_M_fields(m::Model) = String[f for f in _HET_M_FIELDS if haskey(_het_M(m), f)]

"`shocks(heterogeneity=...)`: the variances of the individual shocks, which no command of Dynare 7.2 reads."
function _het_shocks!(m::Model, st)
    M = MStruct()
    _het_into_M!(M, m)
    H = _het_elements(M["heterogeneity"])[1]
    names = _het_names(H["exo_names"])
    S = m.cache[:het_Sigma_e]::Matrix{Float64}
    get(st, "overwrite", false) == true && (S .= 0)
    at(n) = (k = findfirst(==(n), names); k === nothing && merr("shocks: unknown shock $n of the heterogeneity dimension"); k)
    for (key, pw) in (("variance", 1), ("stderr", 2)), d in get_or(st, key, [])
        v = Float64(_value(m, d[key]))
        S[at(d["name"]), at(d["name"])] = pw == 2 ? _opow2(v) : v
    end
    for key in ("covariance", "correlation"), d in get_or(st, key, [])
        i, j = at(d["name"]), at(d["name2"])
        v = Float64(_value(m, d[key]))
        S[i, j] = S[j, i] = key == "correlation" ? v * sqrt(S[i, i] * S[j, j]) : v
    end
    nothing
end

"`mshocks` of a model with heterogeneous agents, into the list of deterministic shocks."
function _het_mshocks!(m::Model, st)
    get(st, "relative_to_initval", false) == true && merr("Option relative_to_initval of mshocks block cannot be used without an endval block")
    get(st, "overwrite", false) == true && (empty!(m.det_shocks); delete!(m.cache, :het_multiply))
    for d in get_or(st, "deterministic_shocks", []), v in d["values"]
        p1, p2 = Int(_numval(v["period1"])), Int(_numval(v["period2"]))
        for (q1, q2, val) in _period_values(m, v["value"], p1, p2, "mshocks: $(d["var"])")
            push!(m.det_shocks, (m.ix[d["var"]], q1, q2, val))
            push!(get!(() -> Set{Int}(), m.cache, :het_multiply), length(m.det_shocks))
        end
    end
    nothing
end

# ------------------------------------------------------------------------------------------------ options
"`options_.heterogeneity` of default_option_values.m."
function _het_default_options()
    s(p...) = MStruct(Pair{String,Any}[p...])
    s("steady_state_file_name" => "", "steady_state_variable_name" => "steady_state",
      "check" => s("tol_check_sum" => 1e-6, "tolf" => 1e-6, "no_warning_redundant" => true, "no_warning_d_grids" => true),
      "solve" => s("truncation_horizon" => 300.0),
      "rouwenhorst" => s("grid_size" => 7.0, "max_iter" => 1000.0),
      "forward" => s("max_iter" => 1e4, "tol" => 1e-10, "check_every" => 100.0, "verbosity" => 1.0),
      "time_iteration" => s("max_iter" => 1e3, "tol" => 1e-8, "learning_rate" => 1.0, "early_stopping" => 3.0, "verbosity" => 2.0,
                            "solver_tolf" => 1e-10, "solver_tolx" => 1e-10, "solver_factor" => 100.0, "solver_max_iter" => 1e3,
                            "solver_stop_on_error" => false),
      "calibration" => s("tolf" => 1e-4, "max_iter" => 50.0, "verbosity" => 2.0, "target_equations" => Cell(Any[], (0, 0))))
end

const _HET_FLAGS = ("no_warning_redundant", "no_warning_d_grids", "solver_stop_on_error")

"options_.heterogeneity as named tuples of numbers, flags, strings and cells."
function _het_options(s::MStruct)
    ks = Symbol.(collect(keys(s)))
    vs = map(collect(keys(s))) do k
        v = s[k]
        v isa MStruct && return _het_options(v)
        k in _HET_FLAGS && return v isa Bool ? v : !isempty(v) && first(v) != 0
        k == "target_equations" && return v
        v isa Real && return Float64(v)
        v isa AbstractArray{<:Real} && length(v) == 1 && return Float64(first(v))
        v
    end
    NamedTuple{Tuple(ks)}(Tuple(vs))
end

function _het_need(opt, paths)
    for p in paths
        d = opt
        for k in split(p, ".")
            (d isa NamedTuple && haskey(d, Symbol(k))) || merr("invalid use of undefined value (options_.heterogeneity.$p)")
            d = d[Symbol(k)]
        end
    end
end

const _HET_CHECK = ["check.tolf", "check.tol_check_sum", "check.no_warning_redundant", "check.no_warning_d_grids"]
const _HET_COMPUTE = vcat(_HET_CHECK, ["calibration.tolf", "calibration.max_iter", "calibration.verbosity", "calibration.target_equations",
    "forward.max_iter", "forward.tol", "forward.check_every", "forward.verbosity"],
    ["time_iteration." * k for k in ("max_iter", "tol", "learning_rate", "early_stopping", "verbosity", "solver_tolf", "solver_tolx",
                                     "solver_factor", "solver_max_iter", "solver_stop_on_error")])

_het_print(s) = (print(stdout, s); flush(stdout))
_het_warn(s) = @warn s

"The steady state that steady_state_file_name and steady_state_variable_name name: a MAT-file or a variable of the workspace."
function _het_read(ws, opt, command)
    m = ws.model
    name, var = Base.get(opt, :steady_state_file_name, ""), Base.get(opt, :steady_state_variable_name, "")
    var isa AbstractString || merr("options_.heterogeneity.steady_state_variable_name must be a character array")
    var = String(var)
    if !(name isa AbstractString && !isempty(name))
        sc = m.session === nothing ? nothing : m.session.sc.vars
        sc !== nothing && haskey(sc, var) && return sc[var]
        haskey(ws.vars, var) && return ws.vars[var]
        merr("$command: variable '$var' not found in workspace. Provide either 'filename' or 'variable' option.")
    end
    name = String(name)
    base = m.mod_dir
    if isempty(splitext(name)[2])
        isfile(joinpath(base, name * ".mat")) || merr("$command: Cannot find file: $name.mat")
        name *= ".mat"
    end
    path = joinpath(base, name)
    isfile(path) || merr("$command: File not found: $name")
    data = try
        mat_read(path)
    catch e
        e isa InterruptException && rethrow()
        merr("$command: cannot read $name: $(sprint(showerror, e))")
    end
    haskey(data, var) || merr("$command: Variable '$var' not found in file '$name'.")
    _mat_value(data[var])
end

# ------------------------------------------------------------------------------------------------ oo_.heterogeneity
"The plain arrays of `oo_.heterogeneity` that the solution works on."
function _het_arrays(H::HetContext, het::MStruct)
    mat, sizes = Base.get(het, "mat", nothing), Base.get(het, "sizes", nothing)
    mat isa MStruct && Base.get(mat, "d", nothing) isa MStruct && haskey(mat, "dF") && haskey(mat, "dG") || merr("invalid use of undefined value")
    ns = length(H.states)
    pol, d = mat["pol"], mat["d"]
    Nsp, Nom, Ne = (Int(_het_scalar(sizes[k])) for k in ("N_sp", "N_om", "N_e"))
    num(v) = v isa Real ? fill(Float64(v), 1, 1) : Array{Float64}(v)
    two(v, n) = Matrix{Float64}(reshape(num(v), n, ns))
    ind(v, n) = Matrix{Int32}(reshape(num(v), n, ns) .- 1)
    csc(v) = v isa SparseMatrixCSC{Float64,Int} ? v : sparse(Matrix{Float64}(num(v)))
    grids(c) = Vector{Float64}[_het_vector(g) for g in c.items]
    pg, dg = grids(pol["grids_array"]), grids(d["grids_array"])
    dF = num(mat["dF"])
    HetArrays(x_bar=Matrix{Float64}(reshape(num(pol["x_bar"]), H.nh, Nsp)), pol_ind=ind(pol["ind"], Nsp), pol_w=two(pol["w"], Nsp),
              pol_inv_h=two(pol["inv_h"], Nsp), pol_dims=Int.(_het_vector(pol["dims"])), d_dims=Int.(_het_vector(d["dims"])),
              Mu=Matrix{Float64}(reshape(num(mat["Mu"]), Ne, Ne)), Phi_e=csc(pol["Phi_e"]), Phi=csc(d["Phi"]),
              same_grid=length(pg) == length(dg) && all(i -> pg[i] == dg[i], eachindex(pg)), hist=_het_vector(d["hist"]),
              d_ind=ind(d["ind"], Nom), d_w=two(d["w"], Nom), d_inv_h=two(d["inv_h"], Nom),
              d_x_bar=Matrix{Float64}(reshape(num(d["x_bar"]), H.nh, Nom)), dF=Array{Float64,3}(reshape(dF, size(dF, 1), size(dF, 2), size(dF, 3))),
              dG=csc(mat["dG"]), Ne=Ne, Nsp=Nsp, Nom=Nom)
end

# ------------------------------------------------------------------------------------------------ the three computations
function _het_do_load(ws, M::MStruct, options_het::MStruct, given=nothing, guess::Bool=false)
    H, opt = HetContext(ws.model, M), _het_options(options_het)
    _het_need(opt, _HET_CHECK)
    given === nothing && (given = _het_read(ws, opt, "heterogeneity_load_steady_state"))
    fields, _ = _het_load(H, opt, given, guess, _het_warn, guess ? nothing : _het_print)
    fields
end

"`(fields, parameters)`"
function _het_do_compute(ws, M::MStruct, options_het::MStruct, given=nothing)
    H, opt = HetContext(ws.model, M), _het_options(options_het)
    _het_need(opt, _HET_COMPUTE)
    given === nothing && (given = _het_read(ws, opt, "heterogeneity_compute_steady_state"))
    fields, _, params = _het_compute(H, opt, given, _het_warn, _het_print)
    fields, _col(copy(params))
end

function _het_do_solve(ws, M::MStruct, options_solve::MStruct, het::MStruct)
    H = HetContext(ws.model, M)
    haskey(het, "indices") || merr("invalid use of undefined value")
    opt = _het_options(options_solve)
    _het_need(opt, ["truncation_horizon"])
    _het_solve(H, Int(opt.truncation_horizon), het, _het_arrays(H, het))
end

function _het_oo(ws)
    h = Base.get(ws.oo_, "heterogeneity", nothing)
    h isa MStruct ? h : MStruct()
end
_het_opts(ws) = (o = Base.get(ws.options_, "heterogeneity", nothing); o isa MStruct ? o : merr("invalid use of undefined value (options_.heterogeneity)"))

"The statements heterogeneity_* as Dynare's driver runs them."
function _het_statement!(ws, kind::AbstractString, var_list::Vector{String})
    _het_is_model(ws.model) || merr("$kind: the model has no heterogeneity_dimension")
    if kind == "heterogeneity_load_steady_state"
        ws.oo_["heterogeneity"] = MStruct()
        ws.oo_["heterogeneity"] = _het_do_load(ws, ws.M_, _het_opts(ws))
    elseif kind == "heterogeneity_compute_steady_state"
        ws.oo_["heterogeneity"] = MStruct()
        ws.oo_["heterogeneity"], params = _het_do_compute(ws, ws.M_, _het_opts(ws))
        ws.M_.params = params
        ws.model.params .= vec(params)
        _mark_synced!(ws)
    elseif kind == "heterogeneity_solve"
        h = _het_oo(ws)
        dr = _het_do_solve(ws, ws.M_, _het_opts(ws)["solve"], h)
        h = _het_clone(h)
        h["dr"] = dr
        ws.oo_["heterogeneity"] = h
    else
        _het_simulate!(ws, var_list)
    end
    nothing
end

# ------------------------------------------------------------------------------------------------ functions of MATLAB lines
function _het_structs(name, a, n, more=0)
    n <= length(a) <= n + more && all(x -> x isa MStruct, view(a, 1:n)) || merr("Invalid call to heterogeneity.$name")
end

"A workspace on the structs a function is given."
_het_ws(ws, M, O, oo) = DynareWorkspace(ws.model, M, O, oo, ws.vars, ws.state)

_het_list(v) = String[String(strip(s)) for s in _het_names(v)]

function _register_heterogeneity_functions!()
    reg(name, f) = (PKG_FUNCS["heterogeneity." * name] = f)
    reg("load_steady_state", function (I, a, nout)
        _het_structs("load_steady_state", a, 2, 3)
        guess = length(a) > 4 && !isempty(a[5]) && first(a[5]) != 0
        out = length(a) > 2 && a[3] isa MStruct ? _het_clone(a[3]) : MStruct()
        fields = _het_do_load(_bv_ws(I), a[1], a[2], length(a) > 3 ? a[4] : nothing, guess)
        for k in keys(fields)
            out[k] = fields[k]
        end
        Any[out]
    end)
    reg("compute_steady_state", function (I, a, nout)
        _het_structs("compute_steady_state", a, 2, 2)
        out = length(a) > 2 && a[3] isa MStruct ? _het_clone(a[3]) : MStruct()
        fields, params = _het_do_compute(_bv_ws(I), a[1], a[2], length(a) > 3 ? a[4] : nothing)
        for k in keys(fields)
            out[k] = fields[k]
        end
        Any[out, params][1:clamp(nout, 1, 2)]
    end)
    reg("solve", function (I, a, nout)
        length(a) == 4 && merr("heterogeneity.solve with impulse responses of your own (an argument Dynare has for its tests) is not supported")
        _het_structs("solve", a, 3)
        Any[_het_do_solve(_bv_ws(I), a[1], a[2], a[3])]
    end)
    reg("check_steady_state_input", function (I, a, nout)
        _het_structs("check_steady_state_input", a, 2, 2)
        ws = _bv_ws(I)
        opt = _het_options(a[2])
        H = HetContext(ws.model, a[1])
        out = _het_check(H, opt, length(a) > 2 ? a[3] : nothing, length(a) > 3 && !isempty(a[4]) && first(a[4]) != 0, _het_warn)
        Any[out...][1:clamp(nout, 1, 3)]
    end)
    reg("simulate", function (I, a, nout)
        _het_structs("simulate", a, 3, 1)
        ws = _bv_ws(I)
        O, oo = _het_clone(a[2]), _het_clone(a[3])
        _het_simulate!(_het_ws(ws, a[1], O, oo), length(a) > 3 ? _het_list(a[4]) : String[])
        Any[oo, O][1:clamp(nout, 1, 2)]
    end)
    part(name, run) = reg(name, function (I, a, nout)
        _het_structs(name, a[1:min(3, end)], 3)
        length(a) == 5 || merr("Invalid call to heterogeneity.$name")
        oo = _het_clone(a[3])
        w = _het_ws(_bv_ws(I), a[1], _het_clone(a[2]), oo)
        r = run(w, _het_list(a[4]), _het_list(a[5]))
        Any[r === nothing ? oo : r]
    end)
    part("simulate_irfs", _het_irfs)
    part("simulate_stochastic_shocks", _het_stochastic!)
    part("simulate_news_shocks", _het_news_shocks!)
    reg("plot_irfs", function (I, a, nout)
        _het_structs("plot_irfs", a[1:min(3, end)], 3)
        length(a) == 5 || merr("Invalid call to heterogeneity.plot_irfs")
        ws = _bv_ws(I)
        _het_plot_irfs(_het_ws(ws, a[1], a[2], ws.oo_), a[3], _het_list(a[4]), _het_list(a[5]))
        Any[]
    end)
    reg("plot_simulation", function (I, a, nout)
        _het_structs("plot_simulation", a[1:min(2, end)], 2)
        length(a) == 5 && a[5] isa MStruct || merr("Invalid call to heterogeneity.plot_simulation")
        ws = _bv_ws(I)
        vars = _het_list(a[4])
        c = a[5]
        a[3] isa AbstractArray && !isempty(a[3]) && !isempty(vars) &&
            _het_plot_simulation(_het_ws(ws, a[1], a[2], ws.oo_), Matrix{Float64}(a[3]), vars, c["figure_title"], c["filename_suffix"],
                                 c["tex_caption"], c["tex_label"])
        Any[]
    end)
    nothing
end
_register_heterogeneity_functions!()

bi!("rouwenhorst") do I, a, nout
    length(a) == 5 && nout == 3 || merr("Rouwenhorst routine: incorrect number of inputs and/or outputs")
    for (x, what) in zip(a, ("1st argument (rho) must be a double", "2nd argument (sigma) must be a double", "3rd argument (N) must be an integer",
                             "4th argument (tol) must be a double", "5th argument (maxiter) must be an integer"))
        (x isa Real || (x isa AbstractArray{<:Real} && length(x) == 1)) || merr(what * " scalar")
    end
    rho, sigma, N, tol, most = (Float64(first(x)) for x in a)
    y, p, P = het_rouwenhorst(rho, sigma, Int(N), tol, Int(most))
    Any[_het_col(y), _het_col(p), ret(P)]
end

bi!("find_bracket_linear_weight") do I, a, nout
    length(a) == 2 && nout == 2 || merr("Rouwenhorst routine: incorrect number of inputs and/or outputs")
    v = map(zip(a, ("1st argument (x)", "2nd argument (xq)"))) do (x, what)
        y = _het_number(x)
        y !== nothing && ndims(y) == 2 && 1 in size(y) || merr("$what should be a real dense vector")
        vec(y)
    end
    ind, w = _het_bracket(v[1], v[2])
    Any[_het_col(ind .+ 1.0), _het_col(w)]
end
