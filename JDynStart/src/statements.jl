# The precompile statements named in the precompile_statements.txt of JDyn, JDynWarm and JDynStart: how they are written and read.
#
# A statement names compiler-generated functions and closure types, e.g. JDynCore.var"##newrat#2668": the number counts the generated
# names of the module, so any new closure or keyword function anywhere in JDynCore shifts it. The list therefore stores the RANK among the
# generated names with the same stem, var"##newrat#@1", and the number is looked up when the image is built: the list survives
# source changes elsewhere. Anonymous closures (var"#954#955") have no stem: they are stored as var"#@dir/file.jl@1a2b3c4d@1", the file and a
# hash of the source line they start on, with a rank if
# several start on equal lines (generators have no line: a hash of their lowered code).
module Statements
const _GEN = r"^(.*#)(\d+)$"
const _TABLE = Dict{Tuple{Module,String},Vector{Int}}()
const _DONE = Set{Module}()
function _numbers(mod::Module, stem::String)
    if !(mod in _DONE)
        for n in names(mod; all=true)
            m = match(_GEN, String(n))
            (m === nothing || occursin(_ANON, String(n))) || push!(get!(Vector{Int}, _TABLE, (mod, String(m[1]))), parse(Int, m[2]))
        end
        foreach(sort!, values(_TABLE)); push!(_DONE, mod)
    end
    get(_TABLE, (mod, stem), Int[])
end
const _ANON = r"^#\d+#\d+$"
const _ANON_KEYS = Dict{Module,Tuple{Dict{Symbol,String},Dict{String,Symbol}}}()
"Key of every anonymous closure type of `mod` (name => key, key => name), from the file and text of the line it starts on."
function _anonymous(mod::Module)
    get!(_ANON_KEYS, mod) do
        dir = pkgdir(mod); by = Dict{Symbol,String}(); back = Dict{String,Symbol}()
        dir === nothing && return (by, back)
        src = Dict{String,Vector{String}}(); rows = Tuple{String,Int,Int,Symbol}[]
        for n in names(mod; all=true)
            occursin(_ANON, String(n)) || continue
            T = getglobal(mod, n); T isa Type || continue
            ms = Base._methods_by_ftype(Tuple{T,Vararg{Any}}, -1, Base.get_world_counter())
            (ms === nothing || isempty(ms)) && continue
            m = ms[1].method
            if m.line == 0                              # a generator's function: no line is recorded; its lowered code names it
                code = try replace(string(Base.uncompressed_ir(m).code), r"#\d+#\d+" => "#") catch; continue end
                push!(rows, (string("none@", string(Base._crc32c(code); base=16)), 0, parse(Int, split(String(n), '#')[2]), n)); continue
            end
            f = replace(String(m.file), '\\' => '/')
            push!(rows, (String(last(split(f, "/src/"))), Int(m.line), parse(Int, split(String(n), '#')[2]), n))
        end
        seen = Dict{String,Int}()
        for (f, line, _, n) in sort!(rows)
            if line == 0
                k = "#@" * f; c = seen[k] = get(seen, k, 0) + 1
                by[n] = string(k, "@", c); back[by[n]] = n; continue
            end
            L = get!(() -> (p = joinpath(dir, "src", f); isfile(p) ? readlines(p) : String[]), src, f)
            1 <= line <= length(L) || continue
            h = string(Base._crc32c(strip(L[line])); base=16)
            k = string("#@", f, "@", h); c = seen[k] = get(seen, k, 0) + 1
            by[n] = string(k, "@", c); back[by[n]] = n
        end
        (by, back)
    end
end
_named(stem) = occursin(r"[A-Za-z_]", stem)
"The module an expression `A.B` names, seen from `root`; nothing if there is none."
function _module(root::Module, ex)
    ex isa Symbol && return isdefined(root, ex) ? (v = getglobal(root, ex); v isa Module ? v : nothing) : nothing
    ex isa Expr && ex.head == :. && ex.args[2] isa QuoteNode || return nothing
    p = _module(root, ex.args[1]); p === nothing ? nothing : _module(p, ex.args[2].value)
end
_walk(f, root, ex) = ex
function _walk(f, root::Module, ex::Expr)
    if ex.head == :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode && ex.args[2].value isa Symbol
        mod = _module(root, ex.args[1])
        return mod === nothing ? ex : Expr(:., ex.args[1], QuoteNode(f(mod, ex.args[2].value)))
    end
    Expr(ex.head, Any[_walk(f, root, a) for a in ex.args]...)
end
_to_rank(mod, s::Symbol) = occursin(_ANON, String(s)) ? Symbol(get(_anonymous(mod)[1], s, String(s))) : (m = match(_GEN, String(s)); (m === nothing || !_named(m[1])) ? s :
    (k = findfirst(==(parse(Int, m[2])), _numbers(mod, String(m[1]))); k === nothing ? s : Symbol(m[1], "@", k)))
function _from_rank(mod, s::Symbol)
    startswith(String(s), "#@") && return get(_anonymous(mod)[2], String(s), s)
    m = match(r"^(.*#)@(\d+)$", String(s)); m === nothing && return s
    v = _numbers(mod, String(m[1])); k = parse(Int, m[2]); k <= length(v) ? Symbol(m[1], v[k]) : s
end
"A traced statement as it is stored / a stored statement as it is evaluated (`root` holds the loaded modules by name)."
encode(root::Module, line::AbstractString) = string(_walk(_to_rank, root, Meta.parse(line)))
# (a trace writes 'd' in Val{'d'}, Printf's format types, by its bits as Char(0x64000000), which is no call that gives it back)
decode(root::Module, line::AbstractString) = _walk(_from_rank, root, Meta.parse(replace(line, r"\bChar\((0x[0-9a-f]{8})\)" => s"reinterpret(Char, \1)")))
"Bind every loaded package in `root`, as the statements name them."
function bind_modules!(root::Module)
    for (id, m) in Base.loaded_modules
        nm = Symbol(id.name)
        nm in (:Base, :Core, :Main) || isdefined(root, nm) || Core.eval(root, :(const $nm = $m))
    end
    root
end
# A method that Julia's image (or that of a package loaded earlier) holds inferred but not compiled. Julia would compile it again in every
# session: `precompile` finds the inferred code and marks it, but code of another image is not written into the one being built, and a copy of one's
# own is dropped at load because "we already got a code instance". So the package infers its own copy, keeps it in a vector (`own`), which
# is saved with its machine code, and `register!`, called from the package's `__init__`, checks the copies with Julia's own function for the code of a
# package (they are valid only if everything they were inferred from is unchanged, and are discarded like any other code when a method they use is
# redefined) and puts them into the method caches. Julia 1.12's internals: any other version compiles these methods at run time as before.
const _OWN_COPIES = v"1.12" <= VERSION < v"1.13-" && isdefined(Base, :StaticData) && isdefined(Base.StaticData, :_insert_backedges)
"Add a compiled copy of the method `T` (a signature) to `own` if a loaded image holds it without machine code."
function own!(own::Vector{Core.CodeInstance}, T)
    C = Core.Compiler
    world = Base.get_world_counter()
    interp = C.NativeInterpreter(world)
    mi = C.compileable_specialization_for_call(interp, T)
    mi isa Core.MethodInstance && mi.def isa Method || return
    cache = C.code_cache(interp)
    old = C.get(cache, mi, nothing)
    old isa Core.CodeInstance && old.invoke == C_NULL && ccall(:jl_object_in_image, UInt8, (Any,), old) != 0 || return
    ci = C.engine_reserve(interp, mi)
    result = C.InferenceResult(mi, C.typeinf_lattice(interp)); result.ci = ci
    frame = C.InferenceState(result, :global, interp)
    frame === nothing && (C.engine_reject(interp, ci); return)
    C.typeinf(interp, frame)
    ci = result.ci
    ci.max_world == typemax(UInt) && isdefined(ci, :inferred) && ci.inferred !== nothing || return
    c = mi.cache                                                 # typeinf leaves the cache alone when it holds an equivalent
    while c !== ci && isdefined(c, :next); c = c.next; end
    c === ci || C.setindex!(cache, ci, mi)
    push!(own, ci)
    nothing
end
"Put a package's copies into the method caches (from its `__init__`)."
function register!(own::Vector{Core.CodeInstance})
    _OWN_COPIES && !isempty(own) || return
    try
        Base.StaticData._insert_backedges(Vector{Any}(own), Core.CodeInstance[], IdDict{Core.CodeInstance,Int}())
        for ci in own
            ci.max_world == typemax(UInt) && ci.invoke != C_NULL && ccall(:jl_mi_cache_insert, Cvoid, (Any, Any), ci.def, ci)
        end
    catch                                                        # without them the methods are compiled when first called
    end
    nothing
end
"The signature of a `precompile(Tuple{...})` statement."
_signature(root, ex) = ex isa Expr && ex.head == :call && ex.args[1] === :precompile && length(ex.args) == 2 ? Core.eval(root, ex.args[2]) : nothing
"Compile the statements of `file` into the image being built; prints how many no longer apply. A statement that fails is skipped: the list only saves time."
function run(root::Module, file::AbstractString, label::AbstractString, own::Vector{Core.CodeInstance}=Core.CodeInstance[]; full::Bool=false)
    bind_modules!(root); empty!(_TABLE); empty!(_DONE); empty!(_ANON_KEYS)
    ok = bad = failed = 0
    for l in eachline(file)
        l == "#full" && !full && break                      # the rest of the list belongs to JDYN_PRECOMPILE_WORKLOAD=full
        (isempty(l) || startswith(l, "#")) && continue
        r = try
            ex = Base.invokelatest(decode, root, l)
            if _OWN_COPIES
                T = _signature(root, ex)
                T === nothing || try own!(own, T) catch; failed += 1; end
            end
            Core.eval(root, ex) === true
        catch
            false
        end
        r ? (ok += 1) : (bad += 1)
    end
    bad > 0 && println(stderr, label, " precompile: ", bad, " of ", ok + bad, " statements do not apply (regenerate: tools/precompile/README.md)")
    failed > 0 && println(stderr, label, " precompile: no own copy could be made for ", failed, " methods")
    (ok, bad)
end
end
