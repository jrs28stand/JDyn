# This file is part of JDyn.
#
# It follows matlab/ols/{get_ast, getEquationsByTags, parse_ols_style_equation, handle_constant_eqs, common_parsing, put_in_sur_form,
# write_param_init_inc_file}.m and matlab/dyn_table.m of Dynare 7.2 (Copyright (C) 2017-2026 Dynare Team, GPL-3.0-or-later) and
# pydyn/semistructural/{context, numerics, parse}.py, their translation in pydyn (GPL-3.0-or-later); modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
# the GNU General Public License (file LICENSE) for details.
#
# Dynare's semi-structural tools (docs/SEMI_STRUCTURAL.md), what they share: the model, parameters and results of a run as they see them, the
# arithmetic, and the way from the preprocessor's syntax tree of an equation to the dependent variable and the regressors. The tools:
#
#   semi_ols.jl     dyn_ols, sur, pooled_ols, pooled_fgls          semi_text.jl    cherrypick, aggregate
#   semi_gibbs.jl   olsgibbs, surgibbs                             semi_eval.jl    equation.evaluate, plot_contributions, and the MATLAB lines

# ---------------------------------------------------------------------------------------------- the run
"What a tool sees of a run: the host writes M_.params and M_.Sigma_e of the model and oo_; `ws` is `nothing` while `JDyn.load` reads a file."
struct SemiRun
    h::Host
    ws::Any
    m::Model
    rep::Bool                                              # replicate_dynare_bugs
end

"`f(run)` for a call from a MATLAB line: of the .mod file, or of a driver script (`run_matlab`)."
function _ss_with(f, I::Interp)
    if I.host === nothing || _in_driver(I)
        ws = _pfo_ws(I)
        try
            return _ss_with(f, ws)
        finally
            _driver_sync_out!(I, ws)
        end
    end
    h = _need_host(I)
    ws = _pf_host_ws(h)
    ws === nothing || _apply_matlab_options!(ws)
    f(SemiRun(h, ws, h.model, _model_replicate_bugs(h.model)))
end
"`f(run)` for a call from Julia on the workspace of a finished run: M_ and oo_ of the workspace are read and written."
function _ss_with(f, ws)
    m = ws.model
    _sync_model!(ws)
    h = m.session === nothing ? Host(m; live=true) : m.session.host
    old = h.oo.results
    h.oo.results = ws.oo_
    try
        return f(SemiRun(h, ws, m, _optb(ws, "replicate_dynare_bugs", false) || _model_replicate_bugs(m)))
    finally
        h.oo.results = old
        ws.M_.params = _col(m.params)
        ws.M_.Sigma_e = copy(m.Sigma_e)
        _mark_synced!(ws)
    end
end

_ss_noprint(c::SemiRun) = c.ws === nothing || _optb(c.ws, "noprint", false)
_ss_rng(c::SemiRun, who) = c.ws === nothing ? throw(Unsupported("$who draws random numbers: the file has to be run by dynare()", "random")) : dynare_rng(c.ws)
_ss_param(c::SemiRun, name) = get(() -> merr("$name is not a parameter of the model"), c.m.ip, name)
function _ss_set_sigma!(c::SemiRun, idx, block)
    c.h.sigma[idx, idx] .= block
    c.h.sigma_tainted = false
    c.h.nwrites += 1
end
"Positions of the equations' residuals among the exogenous variables."
_ss_residuals(c::SemiRun, names) = Int[get(() -> merr("=: nonconformant arguments (op1 is 1x1, op2 is 1x0)"), c.m.ix, n) for n in names]

"The struct oo_.<kind>.<name>, made when it is not there."
function _ss_slot(c::SemiRun, kind::String, name::String)
    r = _oo_root(c.h)
    r isa MStruct && haskey(r, kind) && r[kind] isa MStruct || (r[kind] = MStruct())
    haskey(r[kind], name) && r[kind][name] isa MStruct || (r[kind][name] = MStruct())
    r[kind][name]::MStruct
end
_ss_count(c::SemiRun, kind) = (r = _oo_root(c.h); haskey(r, kind) && r[kind] isa MStruct ? length(r[kind]) : 0)
_ss_colm(x::AbstractVector) = ret(reshape(Float64.(x), :, 1))
_ss_isname(s) = s isa AbstractString && occursin(r"^[A-Za-z]\w*$", s)

"A path of the .mod file's folder, Dynare's current folder."
_ss_path(c::SemiRun, name) = isabspath(name) ? String(name) : joinpath(c.m.mod_dir, name)

"The JSON of the file as it is written (modfile-original.json): the equations and their syntax trees. Read once per model; not to be changed."
function _ss_json(c::SemiRun)
    get!(c.m.cache, :semi_json) do
        f = joinpath(c.m.json_dir, "modfile-original.json")
        isfile(f) || merr("Could not find $f! Please use the json=compute option (see the Dynare invocation section in the reference manual).")
        JSON.parsefile(f)                                  # JSON.Object keeps the order of the tags
    end
end
_ss_aslist(x) = x isa AbstractVector ? collect(Any, x) : Any[x]

_ss_percent_f(v::Float64) = isnan(v) ? "NaN" : isinf(v) ? (v > 0 ? "Inf" : "-Inf") : @sprintf("%f", v)
"write_param_init_inc_file.m: `<fname>/model/<folder>/<root>-declare.inc` and `-initialize.inc`."
function _ss_write_inc(c::SemiRun, folder, root, positions::Vector{Int}, values)
    length(positions) == length(values) || merr("the two arguments must be vectors of the same length")
    any(iszero, positions) && merr("index (0): out of bound; value 0 out of bound $(length(c.m.param_names))")
    ALLOW_RANDOM[] || c.ws !== nothing || return           # JDyn.load writes nothing into the user's folder
    dir = joinpath(c.m.mod_dir, c.m.name, "model", folder)
    mkpath(dir)
    names = c.m.param_names[positions]
    write(joinpath(dir, root * "-declare.inc"), "parameters" * prod(" " .* names; init="") * ";\n")
    write(joinpath(dir, root * "-initialize.inc"), join("$n = $(_ss_percent_f(Float64(v)));\n" for (n, v) in zip(names, values)))
    nothing
end

"dyn_table.m"
function _ss_table(title, preamble, afterward, rows::Vector{String}, cols::Vector{String}, data::AbstractMatrix)
    indent = 4
    w = max.(length.(cols), 16)
    lw = maximum(length, rows; init=0)
    centred(s, k) = (p = k - length(s); " "^(p ÷ 2) * s * " "^(p - p ÷ 2))
    pad = " "^(2indent + lw)
    head = pad * join((centred(c, k) for (c, k) in zip(cols, w)), " "^indent)
    line = pad * join(("_"^k for k in w), " "^indent)
    io = IOBuffer()
    println(io, "\n")
    println(io, length(title) >= length(head) ? "" : " "^((length(head) + indent - length(title)) ÷ 2), title, "\n")
    foreach(p -> println(io, " "^indent, p), preamble)
    println(io, head, "\n", line, "\n")
    for (i, r) in enumerate(rows)
        println(io, " "^indent, rpad(r, lw), join(" "^indent * _cfmt("%$k.5g", Float64(data[i, j])) for (j, k) in enumerate(w)))
    end
    println(io)
    foreach(p -> println(io, " "^indent, p), afterward)
    println(io, "_"^length(line), "\n")
    print(String(take!(io)))
end
_ss_f(x) = _ss_percent_f(Float64(x))

# ---------------------------------------------------------------------------------------------- arithmetic: Octave's in Octave mode, else Julia's
_ss_mul(A, B; kw...) = _bv_mul(A, B; kw...)
_ss_log(x::Float64) = x < 0 ? NaN : octave_exact() ? _mlog(x) : log(x)
_ss_exp(x::Float64) = octave_exact() ? _mexp(x) : exp(x)
"`a'*b` of two columns."
_ss_dot(a::AbstractVector{Float64}, b::AbstractVector{Float64}) = octave_exact() ? _ss_mul(a, b; ta=true, same=a === b)[1] : dot(a, b)

_ss_singular() = @warn "matrix singular to machine precision"
"`A \\ B`; a singular matrix gives the least-squares solution of smallest norm, with a warning, as in Octave."
function _ss_solve(A::Matrix{Float64}, B::AbstractVecOrMat{Float64})
    octave_exact() && return omldivide(A, B; warn=_ -> _ss_singular())
    n = size(A, 1)
    if istriu(A)
        d = abs.(diag(A))
        n > 0 && minimum(d) > maximum(d) * eps() && return UpperTriangular(A) \ B
    else
        F = lu(A; check=false)
        issuccess(F) && return F \ B
    end
    _ss_singular()
    pinv(A) * B
end
function _ss_inv(A::Matrix{Float64})
    octave_exact() && return oinv(A)
    F = lu(A; check=false)
    issuccess(F) && return inv(F)
    _ss_singular()
    fill(Inf, size(A))
end
"`chol(A)`: the upper factor, from the upper triangle."
function _ss_chol(A::Matrix{Float64})
    octave_exact() && return try
        ochol(A)
    catch e
        e isa LinearAlgebra.PosDefException ? merr("chol: input matrix must be positive definite") : rethrow()
    end
    F = cholesky(Symmetric(A); check=false)
    issuccess(F) || merr("chol: input matrix must be positive definite")
    Matrix{Float64}(F.U)
end
"`[Q, R] = qr(A, 0)`"
function _ss_qr(A::Matrix{Float64})
    m, n = size(A)
    octave_exact() || (F = qr(A); return Matrix{Float64}(F.Q), Matrix{Float64}(F.R))
    if m <= n
        q = oqr_q(A)
        return q, triu(_ss_mul(q, A; ta=true))
    end
    af = copy(A); tau = zeros(n); info = Ref{Int32}(0); wq = zeros(1)
    qrf(w, l) = ccall(_rsym(:dgeqrf_), Cvoid, (_BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, n, af, m, tau, w, l, info)
    gqr(w, l) = ccall(_rsym(:dorgqr_), Cvoid, (_BI, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Int32}), m, n, n, af, m, tau, w, l, info)
    qrf(wq, -1); l = max(1, Int(wq[1])); qrf(zeros(l), l)
    R = triu(af[1:n, 1:n])
    gqr(wq, -1); l = max(1, Int(wq[1])); gqr(zeros(l), l)
    af, R
end

"""
`kron(L, eye(n)) * X`, without the large matrix: block by block, each sum in the order of the reference BLAS, so that the numbers are those of the
product with it (the terms left out are zeros).
"""
function _ss_kronleft(L::AbstractMatrix{Float64}, X::AbstractMatrix{Float64})
    m = size(L, 1)
    n = size(X, 1) ÷ m
    out = zeros(size(X))
    @inbounds for c in axes(X, 2), j in 1:m, i in 1:m
        l = L[i, j]
        for t in 1:n
            out[(i-1)*n+t, c] += l * X[(j-1)*n+t, c]
        end
    end
    out
end

"Sums from the first element on."
_ss_sum(x::AbstractVector{Float64}) = (s = 0.0; for v in x; s += v; end; s)
_ss_mean(x::AbstractVector{Float64}) = _ss_sum(x) / length(x)
"`var` of a column (divided by n - 1)."
function _ss_var(x::AbstractVector{Float64})
    n = length(x)
    n == 1 && return 0.0
    mu, s = _ss_mean(x), 0.0
    for v in x
        d = v - mu
        s += d * d
    end
    s / (n - 1)
end
"`cov` of the columns of a matrix."
function _ss_cov(X::Matrix{Float64})
    n = size(X, 1)
    D = X .- [_ss_mean(view(X, :, j)) for _ in 1:1, j in axes(X, 2)]
    _ss_mul(D, D; ta=true, same=true) ./ (n > 1 ? n - 1 : 1)
end

# ---------------------------------------------------------------------------------------------- series
"The data of a dseries whose periods follow one another: periods in rows, the date code of the first one, the frequency."
struct SemiSeries
    data::Matrix{Float64}
    names::Vector{String}
    init::Float64
    freq::Int
end
_ss_empty() = SemiSeries(zeros(0, 0), String[], 1.0, 1)
_ss_isempty(s::SemiSeries) = isempty(s.data)
_ss_nobs(s::SemiSeries) = size(s.data, 1)
_ss_last(s::SemiSeries) = s.init + _ss_nobs(s) - 1
_ss_with_data(s::SemiSeries, data, names=s.names) = SemiSeries(data, names, s.init, s.freq)
_ss_scale(k, s::SemiSeries) = _ss_with_data(s, k .* s.data)
_ss_map(f, s::SemiSeries) = _ss_with_data(s, f.(s.data))
_ss_date(t, freq) = date2string(t, freq)
_ss_object(s::SemiSeries) = _pe_new_ds(s.data, s.names, s.init, s.freq)
_ss_object(data::AbstractVecOrMat, names, s::SemiSeries) = _pe_new_ds(reshape(data, size(data, 1), :), names, s.init, s.freq)

function _ss_series(ds::MDseries)
    t = ds.dates.time
    all(i -> t[i+1] == t[i] + 1, 1:length(t)-1) || throw(Unsupported("a series or a range of dates with periods that do not follow one another", "function"))
    SemiSeries(ds.data, copy(ds.name), t[1], ds.dates.freq)
end

"The rows of two series over all of their periods, NaN where one is not known: `(first period, a, b)`."
function _ss_align(a::SemiSeries, b::SemiSeries)
    a.freq == b.freq || merr("dseries::align: 'o' and 'p' dseries objects must have common frequencies!")
    a.init == b.init && _ss_nobs(a) == _ss_nobs(b) && return a.init, a.data, b.data
    first, last = min(a.init, b.init), max(_ss_last(a), _ss_last(b))
    full(s) = (d = fill(NaN, Int(last - first) + 1, size(s.data, 2)); k = Int(s.init - first); d[k+1:k+_ss_nobs(s), :] = s.data; d)
    first, full(a), full(b)
end
"An operation of two series, element by element (one of them may be a single column)."
function _ss_op(f, a::SemiSeries, b::SemiSeries)
    init, x, y = _ss_align(a, b)
    size(x, 2) == size(y, 2) || size(x, 2) == 1 || size(y, 2) == 1 || merr("dseries: wrong number of variables")
    SemiSeries(f.(x, y), size(x, 2) >= size(y, 2) ? a.names : b.names, init, a.freq)
end
_ss_add(a, b) = _ss_isempty(a) ? b : _ss_isempty(b) ? a : _ss_op(+, a, b)
_ss_sub(a, b) = _ss_isempty(b) ? a : _ss_isempty(a) ? _ss_scale(-1.0, b) : _ss_op(-, a, b)

function _ss_index(s::SemiSeries, name)
    j = findfirst(==(name), s.names)
    j === nothing ? merr("dseries::extract: Variable $name is unknown in dseries object!") : j
end
_ss_column(s::SemiSeries, name) = _ss_with_data(s, s.data[:, [_ss_index(s, name)]], [String(name)])
_ss_remove(s::SemiSeries, name) = (keep = setdiff(eachindex(s.names), _ss_index(s, name)); _ss_with_data(s, s.data[:, keep], s.names[keep]))
"`s.name = value` (dseries/subsasgn.m): a merge, after which the names are in alphabetical order."
function _ss_assign(s::SemiSeries, name, v::SemiSeries)
    _ss_isempty(s) && return _ss_with_data(v, v.data, [String(name)])
    init, a, b = _ss_align(s, v)
    keep = findall(!=(name), s.names)
    names = vcat(s.names[keep], String(name))
    p = sortperm(names)
    SemiSeries(hcat(a[:, keep], b)[:, p], names[p], init, s.freq)
end
function _ss_hcat(a::SemiSeries, b::SemiSeries)
    isempty(a.names) && return b
    isempty(b.names) && return a
    init, x, y = _ss_align(a, b)
    SemiSeries(hcat(x, y), vcat(a.names, b.names), init, a.freq)
end
"`s(first:last)`"
function _ss_period(s::SemiSeries, first::Float64, last::Float64)
    last < first && merr("dseries::subsref: empty set of dates")
    first < s.init && merr("dseries::subsref: Indices are out of bounds! Subsample cannot start before $(_ss_date(s.init, s.freq)).")
    last > _ss_last(s) && merr("dseries::subsref: Indices are out of bounds! Subsample cannot end after $(_ss_date(_ss_last(s), s.freq)).")
    first == s.init && last == _ss_last(s) && return s
    k = Int(first - s.init)
    SemiSeries(s.data[k+1:k+1+Int(last - first), :], s.names, first, s.freq)
end
"firstobservedperiod.m and lastobservedperiod.m: the periods in which no variable is NaN."
function _ss_observed(s::SemiSeries)
    ok = [!any(isnan, r) for r in eachrow(s.data)]
    a, b = findfirst(ok), findlast(ok)
    a === nothing && merr("No overlapping non-NaN data points found in dseries.")
    s.init + a - 1, s.init + b - 1
end

"The data of a call: `ds`, or its periods `range` (dates or nothing)."
function _ss_data(ds, range, position)
    ds isa MDseries && !ds_isempty(ds) || merr("the first argument must be a dseries")
    range === nothing || isempty(range.time) || begin
        t = ds.dates.time
        range.freq == ds.dates.freq && t[1] <= range.time[1] && range.time[end] <= t[end] ||
            merr("There is a problem with the $position argument: the date range does not correspond to that of the dseries")
        ds = ds_index(nothing, ds, Any[range])
    end
    _ss_series(ds)
end

# ---------------------------------------------------------------------------------------------- the syntax trees
_ss_tag(e, name) = (t = get(e, "tags", nothing); t isa AbstractDict ? get(t, name, nothing) : nothing)

"getEquationsByTags.m"
function _ss_by_tags(eqs::Vector{Any}, tags::Vector{String})
    keep = Int[]
    for v in tags
        j = findfirst(e -> _ss_tag(e, "name") == v, eqs)
        j === nothing ? @warn("getEquationsByTags: no equation tag found by the name of '$v'") : j in keep || push!(keep, j)
    end
    isempty(keep) && merr("getEquationsByTags: no equations selected")
    eqs[keep]
end
"get_ast.m: the syntax trees of the equations with these names, all of them without names."
function _ss_ast(c::SemiRun, tags::Vector{String})
    ast = get(_ss_json(c), "abstract_syntax_tree", nothing)
    ast === nothing && merr("The JSON output of the preprocessor has no abstract syntax tree")
    ast = _ss_aslist(ast)
    ast = isempty(tags) ? ast : _ss_by_tags(ast, tags)
    Any[_ss_all_digits(c, e) for e in ast]
end

"""
The equation `e` of the syntax trees with the constants as the file has them: the preprocessor writes six digits of a number into the trees, all of them into the text of the equation
(`ols-constant-rounded`). Constants that agree to six digits are told apart by their order, which is the same in the text and in the tree.
"""
function _ss_all_digits(c::SemiRun, e)
    texts, k = _ss_aslist(get(_ss_json(c), "model", Any[])), Int(get(e, "number", -1)) + 1
    1 <= k <= length(texts) && get(texts[k], "line", nothing) == get(e, "line", nothing) || return e
    written = Float64[parse(Float64, m.match) for m in eachmatch(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", 
                                replace(string(get(texts[k], "lhs", ""), " ", get(texts[k], "rhs", "")), r"(?<=\w)\([+-]?\d+\)" => ""))]           # without the leads and lags
    short(x) = parse(Float64, @sprintf("%.6g", x))
    lost = Dict{Float64,Float64}(short(x) => x for x in written if short(x) != x)
    isempty(lost) && return e
    queue = Dict{Float64,Vector{Float64}}(k => filter(x -> short(x) == k, written) for k in keys(lost))      # in the order of the text
    met = false
    function restore(n)
        n isa AbstractDict || return n
        if get(n, "node_type", "") == "NumConstNode"
            v = get(lost, _ss_const(n), nothing)
            v === nothing && return n
            met = true
            q = queue[_ss_const(n)]
            isempty(q) || (v = popfirst!(q))
            return merge(Dict{String,Any}(n), Dict{String,Any}("value" => v))
        end
        out = Dict{String,Any}(String(q) => x for (q, x) in n)
        for q in ("arg", "arg1", "arg2"); haskey(out, q) && (out[q] = restore(out[q])); end
        out
    end
    tree = restore(e["AST"])
    met && !dynare_bug("ols-constant-rounded", c.rep) ? merge(Dict{String,Any}(e), Dict{String,Any}("AST" => tree)) : e
end
"handle_constant_eqs.m: equations `X = number;` are left out."
function _ss_without_constants(ast::Vector{Any})
    filter(ast) do e
        t = e["AST"]
        t["node_type"] == "BinaryOpNode" && t["op"] == "=" || merr("Expecting equation")
        t["arg2"]["node_type"] == "NumConstNode" || return true
        t["arg1"]["node_type"] == "VariableNode" || merr("At the moment only handling Variable Nodes on LHS")
        false
    end
end

# ---------------------------------------------------------------------------------------------- one equation
_ss_const(n) = (v = n["value"]; v isa AbstractString ? parse(Float64, v) : Float64(v))
_ss_isnumber(s) = (v = tryparse(Float64, s); v !== nothing && !isnan(v))

function _ss_print(n)
    t = n["node_type"]
    if t == "NumConstNode"
        return _num2str(_ss_const(n))
    elseif t == "VariableNode"
        lag = get(n, "lag", 0)
        return n["type"] in ("endogenous", "exogenous") && lag != 0 ? "$(n["name"])($lag)" : String(n["name"])
    elseif t == "UnaryOpNode"
        return "$(n["op"])($(_ss_print(n["arg"])))"
    elseif t == "BinaryOpNode"
        return "($(_ss_print(n["arg1"]))$(n["op"])$(_ss_print(n["arg2"])))"
    end
    String(t)
end

"parse_ols_style_equation.m for the data `ds`."
struct SemiParser
    c::SemiRun
    ds::SemiSeries
    line::Int
end
_ss_fail(p::SemiParser, msg, node=nothing) = node === nothing ? merr("\nERROR encountered parsing of equation on line $(p.line): $msg") :
    merr("\nERROR encountered parsing `$(_ss_print(node))` in equation on line $(p.line): $msg")

"An endogenous variable, or an exogenous one that is in the data (the others are residuals)."
_ss_observable(p::SemiParser, n) = n["type"] == "endogenous" || (n["type"] == "exogenous" && n["name"] in p.ds.names)
_ss_olsvar(p, n) = n["node_type"] == "VariableNode" ? _ss_observable(p, n) : n["node_type"] == "UnaryOpNode" && _ss_olsvar(p, n["arg"])
_ss_unlagged(n) = n["node_type"] == "VariableNode" ? get(n, "lag", 0) == 0 : n["node_type"] == "UnaryOpNode" && _ss_unlagged(n["arg"])
_ss_constant(p::SemiParser, v, name) = _ss_with_data(p.ds, fill(Float64(v), _ss_nobs(p.ds), 1), [String(name)])

function _ss_eval(p::SemiParser, n)::SemiSeries
    t = n["node_type"]
    if t == "NumConstNode"
        return _ss_constant(p, _ss_const(n), "const")
    elseif t == "VariableNode"
        name = String(n["name"])
        if _ss_observable(p, n)
            name in p.ds.names || merr("Variable $name is not available in the database.")
            x, lag = _ss_column(p.ds, name), Int(get(n, "lag", 0))
            return lag == 0 ? x : _ss_with_data(x, reshape(_pe_shift(vec(x.data), lag), :, 1))
        elseif n["type"] == "parameter"
            # Dynare takes every parameter whose name contains this one (strfind)
            v = _semi_params(p.c.h)[[i for (i, q) in enumerate(p.c.m.param_names) if occursin(name, q)]]
            all(isfinite, v) || _ss_fail(p, "Value incorrectly set for parameter: $name")
            length(v) == 1 || merr("parse_ols_style_equation: parameter $name is part of the name of another parameter (Dynare takes the values of all of them)")
            return _ss_constant(p, v[1], name)
        end
        _ss_fail(p, "unexpected variable type found", n)
    elseif t == "UnaryOpNode"
        x, op = _ss_eval(p, n["arg"]), n["op"]
        y = op == "uminus" ? _ss_map(-, x) : op == "log" ? _ss_map(_ss_log, x) : op == "exp" ? _ss_map(_ss_exp, x) : op == "abs" ? _ss_map(abs, x) :
            op == "diff" ? _ss_op(-, x, _ss_with_data(x, reshape(_pe_shift(vec(x.data), -1), :, 1))) : _ss_fail(p, "Error applying $op", n)
        any(isinf, y.data) && _ss_fail(p, "Error applying $op", n)
        return y
    elseif t == "BinaryOpNode"
        a, b, op = _ss_eval(p, n["arg1"]), _ss_eval(p, n["arg2"]), n["op"]
        y = op == "*" ? _ss_op(*, a, b) : op == "/" ? _ss_op(/, a, b) : op == "+" ? _ss_op(+, a, b) : op == "-" ? _ss_op(-, a, b) :
            _ss_fail(p, "got unexpected binary op $op", n)
        any(isinf, y.data) && _ss_fail(p, "Error applying $op", n)
        return y
    end
    _ss_fail(p, "got unexpected node type $t", n)
end

"The terms of a sum with their signs."
function _ss_terms!(out::Vector{Tuple{Any,Int}}, n, sign::Int)
    t = n["node_type"]
    if t == "UnaryOpNode" && n["op"] == "uminus"
        _ss_terms!(out, n["arg"], -sign)
    elseif t == "BinaryOpNode" && n["op"] in ("+", "-")
        _ss_terms!(out, n["arg1"], sign)
        _ss_terms!(out, n["arg2"], n["op"] == "+" ? sign : -sign)
    else
        push!(out, (n, sign))
    end
    out
end
_ss_terms(n) = _ss_terms!(Tuple{Any,Int}[], n, 1)

function _ss_isparam(p::SemiParser, n)
    t = n["node_type"]
    t == "NumConstNode" && return true
    t == "VariableNode" && return n["type"] == "parameter"
    t == "UnaryOpNode" && return false
    t == "BinaryOpNode" || _ss_fail(p, "got unexpected type $t", n)
    tf = _ss_isparam(p, n["arg1"]) && _ss_isparam(p, n["arg2"])
    tf && n["op"] != "-" && _ss_fail(p, "got unexpected op $(n["op"])", n)
    tf
end
function _ss_hasparam(p::SemiParser, n)
    t = n["node_type"]
    t == "NumConstNode" && return false
    t == "VariableNode" && return n["type"] == "parameter"
    t == "UnaryOpNode" && return _ss_hasparam(p, n["arg"])
    t == "BinaryOpNode" || _ss_fail(p, "got unexpected type $t", n)
    _ss_hasparam(p, n["arg1"]) || _ss_hasparam(p, n["arg2"])
end

"`(parameter - ...) * variable`: one column of the variable for each term of the parenthesis, under its name, and the terms."
function _ss_times(p::SemiParser, n)
    pe, ve = _ss_isparam(p, n["arg1"]) ? (n["arg1"], n["arg2"]) : _ss_isparam(p, n["arg2"]) ? (n["arg2"], n["arg1"]) :
             _ss_fail(p, "expecting (param expr)*(var expr)", n)
    terms = _ss_terms(pe)
    x = _ss_eval(p, ve)
    names = String[_ss_termname(p, q, n) for (q, _) in terms]
    allunique(names) || merr("dseries::horzcat: I cannot concatenate dseries objects with common variable names ($(join(names, ", ")))!")
    _ss_with_data(x, repeat(x.data, 1, length(names)), names), terms
end
"""
The column name of a term, from which a constant's value is read again. Dynare writes the constant with num2str, which keeps five significant digits (`ols-constant-rounded`):
here all digits are kept.
"""
function _ss_constname(p::SemiParser, v::Float64)
    short = _num2str(v)
    parse(Float64, short) == v || dynare_bug("ols-constant-rounded", p.c.rep) ? short : string(v)
end
_ss_termname(p, q, n) = q["node_type"] == "NumConstNode" ? _ss_constname(p, _ss_const(q)) : q["node_type"] == "VariableNode" ? String(q["name"]) : _ss_fail(p, "unexpected type", n)

"What parse_ols_style_equation.m returns for one equation: `Y = X*beta + residual`, with the terms without a parameter (`lhssub`) taken from the left-hand side."
mutable struct SemiEquation
    Y::SemiSeries
    lhssub::SemiSeries
    X::SemiSeries
    first::Float64
    last::Float64
    residual::String
end

function _ss_parse(c::SemiRun, ds::SemiSeries, e)
    p = SemiParser(c, ds, Int(get(e, "line", 0)))
    tree = e["AST"]
    tree["node_type"] == "BinaryOpNode" && tree["op"] == "=" || _ss_fail(p, "expecting equation with equal sign")
    lhs = tree["arg1"]
    lhs["node_type"] in ("VariableNode", "UnaryOpNode") || _ss_fail(p, "expecting Variable or UnaryOp on LHS")
    _ss_olsvar(p, lhs) && _ss_unlagged(lhs) ||
        _ss_fail(p, "the LHS of the equation must be an Variable or UnaryOp with lag == 0 that exists in the dataset")
    Y = _ss_eval(p, lhs)
    lhssub, X, residual = _ss_empty(), _ss_empty(), ""
    for (n, sign) in _ss_terms(tree["arg2"])
        t = n["node_type"]
        new = _ss_empty()
        if t == "VariableNode"
            name = String(n["name"])
            if n["type"] == "parameter"                                       # an intercept
                new = _ss_constant(p, sign, name)
            elseif _ss_observable(p, n)
                lhssub = _ss_add(lhssub, _ss_scale(sign, _ss_eval(p, n)))
            elseif n["type"] == "exogenous"
                isempty(residual) || _ss_fail(p, "only one residual allowed per equation; encountered $residual & $name")
                residual = name
            else
                _ss_fail(p, "unexpected variable type found", n)
            end
        elseif t == "UnaryOpNode" || (t == "BinaryOpNode" && n["op"] == "/")
            t == "BinaryOpNode" && _ss_hasparam(p, n) && _ss_fail(p, "unexpected node found", n)
            x = _ss_eval(p, n)
            sign < 0 && !dynare_bug("ols-term-sign-dropped", c.rep) && (x = _ss_scale(-1.0, x))
            lhssub = _ss_add(lhssub, x)
        elseif t == "BinaryOpNode" && n["op"] == "*"
            new, terms = _ss_times(p, n)
            new = _ss_scale(sign, new)
            for name in new.names                                             # str2double reads these names as numbers
                occursin(r"^(i|j|[Ii][Nn][Ff])$", name) && dynare_bug("ols-parameter-named-i", c.rep) &&
                    merr("the parameter '$name' of this equation: Dynare 7.2 reads the name as " * (length(name) == 1 ? "the imaginary unit" : "infinity") *
                         " and takes the term to the left-hand side, so its estimates are " * (length(name) == 1 ? "complex numbers" : "NaN") *
                         " or it stops. JDyn does not reproduce that; without replicate_dynare_bugs the name is a parameter like any other")
            end
            if length(new.names) > 1 || _ss_isnumber(new.names[1])            # (1 - a - b)*x: a constraint
                for (q, s) in terms
                    name = _ss_termname(p, q, n)
                    if q["node_type"] == "NumConstNode"
                        lhssub = _ss_add(lhssub, _ss_scale(s * parse(Float64, name), _ss_column(new, name)))
                        new = _ss_remove(new, name)
                    else
                        new = _ss_assign(new, name, _ss_scale(s, _ss_column(new, name)))
                    end
                end
            end
        else
            _ss_fail(p, "didn't expect to arrive here", n)
        end
        for name in reverse(new.names)                                        # the regressors of a parameter met before are added
            name in X.names || continue
            X = _ss_assign(X, name, _ss_add(_ss_column(X, name), _ss_column(new, name)))
            new = _ss_remove(new, name)
        end
        X = _ss_hcat(X, new)
    end
    Y = _ss_sub(Y, lhssub)
    first, last = _ss_observed(Y)
    for s in (X, lhssub)
        _ss_isempty(s) && continue
        a, b = _ss_observed(s)
        first, last = max(first, a), min(last, b)
    end
    sample = _ss_tag(e, "sample")
    if sample isa AbstractString && !isempty(sample)
        a, b = (as_dates(String(x), "dates") for x in split(sample, ":"; limit=2))
        a.freq == ds.freq && b.freq == ds.freq || merr("dates:gt:ArgCheck: Input arguments must have common frequency!")
        note(what, t) = @warn "The sample over which you want to estimate contains NaNs. Adjusting estimation range to $what on: $(_ss_date(t, ds.freq))"
        first > a.time[1] ? note("begin", first) : (first = a.time[1])
        last < b.time[1] ? note("end", last) : (last = b.time[1])
    end
    Y = _ss_period(Y, first, last)
    if !_ss_isempty(X)
        X = _ss_period(X, first, last)
        for name in copy(X.names)
            all(iszero, view(X.data, :, _ss_index(X, name))) && (X = _ss_remove(X, name))
        end
    end
    _ss_isempty(lhssub) || (lhssub = _ss_period(lhssub, first, last))
    SemiEquation(Y, lhssub, X, first, last, residual)
end

# ---------------------------------------------------------------------------------------------- several equations
"The names of the parameters to estimate: none given, one list for the system, or one list per equation."
const SemiNames = Union{Nothing,Vector{String},Vector{Vector{String}}}

"common_parsing.m: the parameters that are not to be estimated go to the left-hand side with their values."
function _ss_equations(c::SemiRun, ds::SemiSeries, ast::Vector{Any}, overlapping::Bool, wanted::SemiNames)
    eqs = SemiEquation[_ss_parse(c, ds, e) for e in ast]
    cut(s, a, b) = _ss_isempty(s) ? s : _ss_period(s, a, b)
    if overlapping && !isempty(eqs)
        a, b = maximum(e.first for e in eqs), minimum(e.last for e in eqs)
        for e in eqs
            e.Y, e.X, e.lhssub, e.first, e.last = cut(e.Y, a, b), cut(e.X, a, b), cut(e.lhssub, a, b), a, b
        end
    end
    (wanted === nothing || isempty(wanted)) && return eqs
    nested = wanted isa Vector{Vector{String}}
    nested && length(wanted) != length(eqs) && merr("error w param_names arg")
    seen = Set{String}()
    for (i, e) in enumerate(eqs)
        names = nested ? wanted[i] : wanted
        found = Set{String}()
        known = _ss_empty()
        for name in copy(e.X.names)
            name in names && (push!(found, name); continue)
            k = get(c.m.ip, name, 0)
            v = k == 0 ? NaN : _semi_params(c.h)[k]
            isfinite(v) || merr("Could not find param init value for $name")
            known = _ss_add(known, _ss_scale(v, _ss_column(e.X, name)))
            e.X = _ss_remove(e.X, name)
        end
        e.Y = _ss_sub(e.Y, known)
        e.lhssub = _ss_add(e.lhssub, known)
        union!(seen, found)
        missing_ = nested ? filter(!in(found), names) : String[]
        # Dynare stops only when it finds none of them
        isempty(missing_) || (!isempty(found) && dynare_bug("ols-param-names-unchecked", c.rep)) ||
            merr("parameters specified in param_names ($(join(missing_, ", "))) were not found in eq $i to be estimated")
    end
    if !nested
        missing_ = filter(!in(seen), wanted)
        isempty(missing_) || merr("parameters specified in param_names ($(join(missing_, ", "))) were not found in the equation(s) to be estimated")
    end
    eqs
end

"A system of equations stacked into one regression (put_in_sur_form.m)."
struct SemiSystem
    Y::Vector{Float64}
    lhssub::Vector{Float64}
    X::Matrix{Float64}
    names::Vector{String}                                  # the parameters: the columns of X
    constrained::Vector{String}                            # those that more than one equation has
    nobs::Vector{Int}                                      # observations of each equation
    residuals::Vector{String}
    first::SemiSeries                                      # Y of the first equation: where the stacked series start
end
function _ss_stack(eqs::Vector{SemiEquation})
    nobs = [_ss_nobs(e.Y) for e in eqs]
    N = sum(nobs)
    cols, names, constrained = Dict{String,Vector{Float64}}(), String[], String[]
    start = 0
    for (e, n) in zip(eqs, nobs)
        added, again = String[], false
        for (j, name) in enumerate(e.X.names)
            _ss_nobs(e.X) == n || merr("Y{i} and X{i} must have the same nuber of observations")
            c = zeros(N)
            c[start+1:start+n] = view(e.X.data, :, j)
            if haskey(cols, name)
                cols[name] = cols[name] .+ c
                push!(constrained, name)
                again = true
            else
                cols[name] = c
                push!(added, name)
            end
        end
        again && sort!(names)                              # Xmat.(name) = ... is a merge
        append!(names, added)
        start += n
    end
    zero_or(s, n) = _ss_isempty(s) ? zeros(n) : s.data[:, 1]
    SemiSystem(reduce(vcat, [e.Y.data[:, 1] for e in eqs]), reduce(vcat, [zero_or(e.lhssub, n) for (e, n) in zip(eqs, nobs)]),
               isempty(names) ? zeros(N, 0) : reduce(hcat, [cols[n] for n in names]), names, constrained, nobs, [e.residual for e in eqs], eqs[1].Y)
end
