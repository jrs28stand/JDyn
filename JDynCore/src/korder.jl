# Higher-order perturbation (any order) through Dynare's own C++ k-order library (libkorder), called with
# `ccall` (port of pydyn/korder.py). The library is built as a plain shared library by deps/korder/build.sh;
# Dynare's model derivatives (the preprocessor's G1-G3, sparse, symmetric entries once) are passed in.
using Libdl

struct KOrderError <: Exception
    msg::String
end
Base.showerror(io::IO, e::KOrderError) = print(io, "KOrderError: ", e.msg)

"Names of the folded tensors of the C API and Dynare's names for them in `oo_.dr`."
const _KORDER_NAMES = ["gy" => "ghx", "gu" => "ghu", "gyy" => "ghxx", "gyu" => "ghxu", "guu" => "ghuu",
                       "gss" => "ghs2", "gyyy" => "ghxxx", "gyyu" => "ghxxu", "gyuu" => "ghxuu",
                       "guuu" => "ghuuu", "gyss" => "ghxss", "guss" => "ghuss"]

const _korder_lib = Ref{Ptr{Cvoid}}(C_NULL)
"For tests: as if none of the compiled libraries were here."
const _NO_COMPILED = Ref(false)
const _korder_path = Ref{String}("")
const _korder_lock = ReentrantLock()      # the C++ library keeps process-wide state
const _KORDER_CACHE = Tuple{UInt64,Any,Dict{String,Any}}[]       # (hash, inputs, result) of the last solves
const _KORDER_CACHE_MAX = 8
const _KORDER_CACHE_BYTES = 64 * 2^20        # (order 3 of a model with 120 variables has 40 MB of tensors)

"Default location of the library: `deps/korder/libjdyn_korder.so` in the package folder."
default_korder_library() = joinpath(dirname(@__DIR__), "deps", "korder", "libjdyn_korder." * Libdl.dlext)

const _ARTIFACTS_TOML = joinpath(dirname(@__DIR__), "Artifacts.toml")

# The library is a lazy artifact: installing JDyn does not need it (order 1 works without it), the first use of order 2 or 3 downloads it. The programs of the
# Markov-switching VARs (artifact `msbvar`, src/ms_sbvar_files.jl) come the same way.
const _ARTIFACT_DOWNLOADS = Dict{String,String}()                        # name => "" or what went wrong: each is tried once per session
"Download the artifact `name` (`what` it is, for the message); true if it is there afterwards."
function _download_artifact(name::String, what::String)
    haskey(_ARTIFACT_DOWNLOADS, name) && return isempty(_ARTIFACT_DOWNLOADS[name])
    _ARTIFACT_DOWNLOADS[name] = try
        @info "JDyn: downloading $what"
        pkg = Base.require(Base.PkgId(Base.UUID("44cfe95a-1eb2-52ea-b672-e2afdf69b78f"), "Pkg"))
        try
            Base.invokelatest(getproperty(getproperty(pkg, :Artifacts), :ensure_artifact_installed), name, _ARTIFACTS_TOML)
        catch e
            (e isa InterruptException || !Base.invokelatest(_git_artifact, pkg, name)) && rethrow()
        end
        ""
    catch e
        e isa InterruptException && rethrow()
        first(sprint(showerror, e), 300)
    end
    isempty(_ARTIFACT_DOWNLOADS[name])
end

"""
The same file through git, for a clone of a private repository: its web address answers without a password only when the repository is public, but
whoever has cloned it can fetch its `binaries` branch. The contents are checked against `Artifacts.toml` in the same way.
"""
function _git_artifact(pkg, name::String)
    root = dirname(dirname(_ARTIFACTS_TOML))
    ispath(joinpath(root, ".git")) && Sys.which("git") !== nothing || return false
    meta = Artifacts.artifact_meta(name, _ARTIFACTS_TOML)
    dl = first(meta["download"])
    file = basename(dl["url"])
    env = merge(Dict{String,String}(ENV), Dict("GIT_TERMINAL_PROMPT" => "0"))
    run_(cmd; out=devnull) = success(pipeline(setenv(cmd, env); stdout=out, stderr=devnull))
    mktempdir() do tmp
        tar = joinpath(tmp, file)
        ok = any((`git -C $root fetch --quiet --depth 1 origin binaries`, `git -C $root rev-parse --verify --quiet origin/binaries`)) do cmd
            run_(cmd) && run_(`git -C $root show $(cmd.exec[4] == "fetch" ? "FETCH_HEAD" : "origin/binaries"):$file`; out=tar)
        end
        (ok && pkg.PlatformEngines.verify(tar, dl["sha256"])) || return false
        h = pkg.Artifacts.create_artifact(dir -> pkg.PlatformEngines.unpack(tar, dir))
        h == Base.SHA1(meta["git-tree-sha1"])
    end
end

"The folder of the artifact `name`, downloaded when it is first asked for, or `nothing` if there is no build for this platform or the download failed."
function _artifact_folder(name::String, what::String)
    isfile(_ARTIFACTS_TOML) || return nothing
    meta = Artifacts.artifact_meta(name, _ARTIFACTS_TOML)
    meta === nothing && return nothing
    h = Base.SHA1(meta["git-tree-sha1"])
    Artifacts.artifact_exists(h) || _download_artifact(name, what) || return nothing
    Artifacts.artifact_path(h)
end

_download_failure(name) = isempty(get(_ARTIFACT_DOWNLOADS, name, "")) ? "" : " (the download failed: $(_ARTIFACT_DOWNLOADS[name]))"

"Path of the prebuilt k-order library (artifact `korder` in `Artifacts.toml`; x86_64 Linux and Windows), or `nothing`."
function artifact_korder_library()
    d = _artifact_folder("korder", "Dynare's k-order library (needed once, for approximation orders above 1)")
    d === nothing ? nothing : joinpath(d, "libjdyn_korder." * Libdl.dlext)
end

# On Windows, load the BLAS/runtime DLLs that sit beside the library first, so the loader finds them by name.
function _preload_dependencies(lib)
    Sys.iswindows() || return
    for d in ("vcruntime140.dll", "openblas.dll", "libopenblas.dll")
        f = joinpath(dirname(lib), d)
        isfile(f) && Libdl.dlopen(f; throw_error=false)
    end
end

# Dynare's code starts a pool of threads and ends it when the library is unloaded. On Windows a thread cannot end while a library is being unloaded,
# so Julia never came to its end after a solution at order 4 or above. The pool is therefore ended before Julia starts to unload anything.
const _korder_exit_libs = Set{Ptr{Cvoid}}()
function _korder_threads_at_exit(h)
    (Sys.iswindows() && !(h in _korder_exit_libs)) || return
    f = Libdl.dlsym(h, :_ZN11thread_pool8shutdownEv; throw_error=false)
    f === nothing && return
    push!(_korder_exit_libs, h)
    atexit(() -> ccall(f, Cvoid, ()))
    nothing
end

"""
    korder_library(path=nothing) -> String

Path of Dynare's k-order library that JDyn uses: `path`, else the environment variable `JDYN_KORDER_LIB`, else
`deps/korder/libjdyn_korder.so` (`.dll` on Windows) in the package folder (built with `deps/korder/build.sh` or
`build_windows.sh`), else the prebuilt library `Pkg` downloads with JDyn on x86_64 Linux and Windows. Loads it on
first use; throws `KOrderError` with build instructions if none is found.
"""
function korder_library(path=nothing)
    _NO_COMPILED[] && throw(KOrderError("Dynare's k-order library was not found (JDynCore._NO_COMPILED is set)"))
    lock(_korder_lock) do
        if path === nothing && _korder_lib[] != C_NULL
            return _korder_path[]
        end
        path !== nothing && !isfile(path) && throw(KOrderError("k-order library $path does not exist"))
        cands = String[]
        path !== nothing && push!(cands, String(path))
        haskey(ENV, "JDYN_KORDER_LIB") && push!(cands, ENV["JDYN_KORDER_LIB"])
        push!(cands, default_korder_library())
        failed = ""
        function open_(c)
            isfile(c) || return false
            _korder_lib[] != C_NULL && _korder_path[] == abspath(c) && return true
            _preload_dependencies(c)
            h = try
                Libdl.dlopen(c, Libdl.RTLD_LAZY | Libdl.RTLD_LOCAL)
            catch e
                c == path && rethrow()                  # the file that the caller asked for
                failed *= " $c could not be opened: $(first(sprint(showerror, e), 200))."
                return false
            end
            _korder_lib[], _korder_path[] = h, abspath(c)
            _korder_threads_at_exit(h)
            true
        end
        any(open_, cands) && return _korder_path[]
        # the published library is asked for (and downloaded) only when none at hand can be used
        art = artifact_korder_library()
        art === nothing || (push!(cands, art); open_(art) && return _korder_path[])
        throw(KOrderError("Dynare's k-order library was not found (looked for $(join(cands, ", "))).$failed JDyn ships a " *
                          "prebuilt one for x86_64 Linux (glibc >= 2.38) and Windows, downloaded when it is first needed" *
                          _download_failure("korder") * "; otherwise build " *
                          "it with `deps/korder/build.sh /path/to/dynare-7.2` (needs g++ >= 13, BLAS and LAPACK; " *
                          "`build_windows.sh` on Windows) or set the environment variable JDYN_KORDER_LIB to the built library."))
    end
end

"Whether the k-order library can be found (for tests that skip without it)."
korder_available() = try; korder_library(); true; catch e; e isa KOrderError ? false : rethrow(); end

# The k-order library is linked to `liblapack.so.3` / `libblas.so.3`. Opened in the process's base namespace those names are satisfied
# by the BLAS/LAPACK that Julia already loaded under the same SONAME (OpenBLAS), whereas Octave's k_order_perturbation.mex runs on the
# system's reference (netlib) LAPACK/BLAS: the generalised Schur decomposition and the matrix products of the solver then differ in
# the last bits (fs2000k3_m: ghx, g_1..g_3 up to 6e-15 from Octave's). In Octave mode (`octave_exact()`) the library is therefore
# opened a second time with dlmopen in a namespace of its own, where the dependencies are resolved by the system's search path (the
# reference libraries, like reflapack.jl and mex.jl); otherwise the base-namespace copy (fast OpenBLAS) is used. `JDYN_KORDER_REF=0`
# switches the namespace copy off.
const _korder_ref_lib = Ref{Ptr{Cvoid}}(C_NULL)
const _korder_ref_state = Ref{Symbol}(:untried)

function _korder_active()
    base = _korder_lib[]
    (Sys.islinux() && octave_exact() && get(ENV, "JDYN_KORDER_REF", "") != "0") || return base
    lock(_korder_lock) do
        if _korder_ref_state[] === :untried
            _korder_ref_state[] = :failed
            h = ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), -1, _korder_path[], 1)      # LM_ID_NEWLM, RTLD_LAZY
            if h != C_NULL
                _korder_ref_lib[] = h
                _korder_ref_state[] = :ok
            end
        end
        _korder_ref_state[] === :ok ? _korder_ref_lib[] : base
    end
end

_ksym(name, lib=_korder_lib[]) = Libdl.dlsym(lib, name)

"""
Dynare's refusals of orders above 1 (stochastic_solvers.m; k_order_pert.m for the k-order solver): models without a lag of an endogenous
variable (static ones too) and models without a lead.
"""
function _check_order_against_leads_lags(m::Model, order::Int)
    order > 1 || return nothing
    lli = m.lead_lag_incidence
    any(>(0), lli[:, 1]) || throw(ModelError("2nd and 3rd order approximation not implemented for purely forward models (to circumvent this restriction, add a backward-looking dummy equation of the form: junk=0.9*junk(-1))", :dynare))
    any(>(0), lli[:, 3]) || throw(ModelError("2nd and 3rd order approximation not implemented for purely backward models (to circumvent this restriction, add a forward-looking dummy equation of the form: junk=0.9*junk(+1))", :dynare))
    nothing
end

"""
k_order_perturbation.cc refuses parameters without a value, also one that the equations do not read: with osr_params or planner_objective in the file the preprocessor declares
`optimal_policy_discount_factor`, which has no value before osr or the policy command has run (`osr-discount-factor-blocks-order-3`). That one may be NaN here; for any other
parameter the solution stops as Dynare's does.
"""
function _check_korder_params(m::Model, params::Vector{Float64})
    bad = findall(!isfinite, params)
    isempty(bad) && return nothing
    bad == [get(m.ip, "optimal_policy_discount_factor", 0)] && !dynare_bug("osr-discount-factor-blocks-order-3", _model_replicate_bugs(m)) && return nothing
    throw(BlanchardKahnError("k_order_pert was unable to compute the solution (M_.params contains NaN or Inf: $(join(m.param_names[bad], ", ")))", 0.0, ComplexF64[], 9))
end

"""
    k_order(m; order=nothing, ys=nothing, params=nothing, pruning=nothing, threads=1, library=nothing,
            qz_criterium=nothing) -> Dict{String,Any}

Solve the model by perturbation at `order` (any order) with Dynare's C++ solver (`order` and `pruning` default to the
`stoch_simul` options of the `.mod` file, Dynare's default order being 2). Returns Dynare's `oo_.dr` fields as a Dict:
`ghx`, `ghu`, `ghxx`, `ghxu`, `ghuu`, `ghs2` (order 2) and `ghxxx`, `ghxxu`, `ghxuu`, `ghuuu`, `ghxss`, `ghuss`
(order 3), with rows in decision-rule order and state columns (state variables, then shocks) as in Dynare, plus
the folded tensors `g_0` ... `g_k` (`pruning_g_i` with pruning), `ys`, `order_var`, `state_var` (1-based),
`order`, `pruning`, `params`. The Dict goes straight into `simulate` and `irf`.
"""
function k_order(m::Model; order=nothing, ys=nothing, params=nothing, pruning=nothing, threads=1, library=nothing,
                 qz_criterium=nothing, loglinear=nothing, Sigma_e=nothing)
    so = stoch_options(m)
    order === nothing && (order = Int(get(so, "order", 2)))
    pruning === nothing && (pruning = get(so, "pruning", false) == true)
    loglinear === nothing && (loglinear = get(so, "loglinear", false) == true)
    _check_order_against_leads_lags(m, order)              # stochastic_solvers.m, k_order_pert.m: before the library, which crashes on these models
    loglinear && order > 1 && throw(KOrderError("The loglinear-option currently only works at order 1"))
    order >= 1 || throw(KOrderError("order must be at least 1"))
    if loglinear                                           # k_order_pert.m l.69-74: ghx and ghu in logs of every variable; g_0, g_1 stay in levels
        dr = k_order(m; order=1, ys=ys, params=params, pruning=pruning, threads=threads, library=library, qz_criterium=qz_criterium, loglinear=false, Sigma_e=Sigma_e)
        lv = Vector{Float64}(dr["ys"]); mask = log_mask(m)
        bad = [m.endo_names[i] for i in findall(mask .& (lv .< 1e-16))]
        isempty(bad) || throw(LoglinearError("The loglinearization of the model cannot be performed, because the steady state is not strictly positive: $(join(bad, ", "))", sum(abs2, lv[lv .< 1e-16])))
        k1 = dr["order_var"]
        # k_order_pert.m also divides by the steady state of the variables that are not logged (auxiliary variables of lagged exogenous ones, with
        # a steady state of zero as a rule)
        sc = any(i -> !mask[i] && lv[i] != 1, eachindex(lv)) && dynare_bug("loglinear-korder-aux-nan", _model_replicate_bugs(m)) ? lv : ifelse.(mask, lv, 1.0)
        dr["ghx"] = (1 ./ sc[k1]) .* dr["ghx"] .* sc[dr["state_var"]]'
        dr["ghu"] = (1 ./ sc[k1]) .* dr["ghu"]
        dr["ys"] = [mask[i] ? _mlog(lv[i]) : lv[i] for i in eachindex(lv)]
        dr["ys_level"] = lv
        return dr
    end
    qz = JDynCore.qz_criterium(m, qz_criterium)
    order > m.max_deriv_order && throw(KOrderError("the preprocessor output only has derivatives up to order " *
        "$(m.max_deriv_order); load the model with `JDyn.load(file; output=\"third\")` (or \"second\") or set order in the .mod file"))
    products = library === nothing && !octave_exact() && order in (2, 3) && _PRODUCTS[]      # third_order.jl
    products || korder_library(library)
    if ys === nothing
        ys, params = steady_state(m; params=params)
    end
    params = Vector{Float64}(params === nothing ? m.params : params)
    (order >= 3 || get(so, "k_order_solver", false) == true) && _check_korder_params(m, params)              # where Dynare solves with this library
    ys = Vector{Float64}(ys)
    sigma = Matrix{Float64}(Sigma_e === nothing ? m.Sigma_e : Sigma_e)      # `Sigma_e`: the shock covariance to use instead of the model's (estimation)
    (all(isfinite, ys) && all(isfinite, sigma)) ||
        throw(KOrderError("steady state or Sigma_e contain NaN or Inf"))
    n, nx = m.n_endo, m.n_exo
    order_var, state_var, cnt = dr_ordering(m.lead_lag_incidence)
    yy, x0 = repeat(ys, 3), _derivatives_exo(m, "k-order-zero-exogenous", ys, params)
    nnz = Int32[]; rows = Int32[]; cols = Int32[]; vals = Float64[]
    lists = Tuple{Vector{Int},Matrix{Int},Vector{Float64}}[]
    for o in 1:order
        r, c, v = dynamic_sparse_derivs(m, o, yy, x0, params, ys)
        push!(lists, (r, c, v))
        push!(nnz, length(r))
        append!(rows, Int32.(r .- 1))
        # row-major (nnz, o), 0-based; columns in the preprocessor's layout [y(-1), y, y(+1), u]
        append!(cols, Int32.(vec(permutedims(c .- 1))))
        append!(vals, v)
    end
    if !all(isfinite, vals)
        bad = [m.param_names[i] for i in eachindex(params) if !isfinite(params[i])]
        throw(KOrderError("the derivatives of the model contain NaN or Inf" *
                          (isempty(bad) ? "" : " (parameters without a value: $(join(bad, ", ")))")))
    end
    params_c = replace(params, NaN => 0.0, Inf => 0.0, -Inf => 0.0)       # not used by the solver itself
    dr = Int32.(order_var .- 1)
    # Dynare's own library is not bit-reproducible between identical calls (rounding of the order of 1e-15 in ghxx): its thread pool
    # starts the jobs of a Faa di Bruno step in the order of their heap addresses, and every job adds its term into the same tensor
    # (utils/thread_pool.cc). The library built by deps/korder/build.sh runs the jobs in a fixed order instead (the order that
    # Octave's heap produces, thread_pool_order.patch), which makes a solve reproducible and Octave's; identical inputs are still
    # answered from a small cache, which also keeps a library built without the patch consistent with itself
    # (example2_simul_replic compares the simulated moments of two identical stoch_simul calls with isequal).
    klib = products ? C_NULL : _korder_active()
    ckey = (products ? :products : klib == _korder_ref_lib[] && klib != C_NULL ? :reference : :library, order, cnt, nx, length(params), qz, pruning, ys, sigma, params_c, dr, nnz, rows, cols, vals)
    chash = hash(ckey)
    cached = lock(_korder_lock) do
        for (hh, k, r) in _KORDER_CACHE
            hh == chash && isequal(k, ckey) && return r
        end
        nothing
    end
    if cached !== nothing
        res = Dict{String,Any}(k => (v isa AbstractArray ? copy(v) : v) for (k, v) in cached)
        res["ys"] = ys; res["order_var"] = order_var; res["state_var"] = state_var; res["params"] = copy(params); res["_counts"] = cnt
        return res
    end
    bytes(d) = sum(v -> v isa Array{Float64} ? sizeof(v) : 0, values(d); init=0)
    keep(res) = lock(_korder_lock) do
        size_ = bytes(res)
        while !isempty(_KORDER_CACHE) && (length(_KORDER_CACHE) >= _KORDER_CACHE_MAX || size_ + sum(c -> bytes(c[3]), _KORDER_CACHE) > _KORDER_CACHE_BYTES)
            popfirst!(_KORDER_CACHE)
        end
        push!(_KORDER_CACHE, (chash, deepcopy(ckey), Dict{String,Any}(k => (v isa AbstractArray ? copy(v) : v) for (k, v) in res)))
    end
    if products
        res = solve_by_products(m, lists, sigma, qz; pruning=pruning)
        if res !== nothing
            delete!(res, "fuu"); delete!(res, "_risk")
            merge!(res, Dict{String,Any}("ys" => ys, "order_var" => order_var, "state_var" => state_var, "order" => order, "pruning" => pruning,
                                         "params" => copy(params), "_counts" => cnt))
            keep(res)
            return res
        end
        korder_library(library)                      # no solution by products: the library's, or its error
        klib = _korder_active()
    end
    for (r, c, _) in lists[2:end]
        allunique((r[k], Tuple(sort(c[k, :]))) for k in eachindex(r)) || throw(KOrderError("duplicate symmetric entries in the derivative list"))
    end
    h = lock(_korder_lock) do
        ccall(_ksym(:jdyn_korder_solve, klib), Ptr{Cvoid},
              (Cint, Cint, Cint, Cint, Cint, Cint, Cint, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Cint},
               Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Float64}, Float64, Cint, Cint),
              order, cnt.nstatic, cnt.npred, cnt.nboth, cnt.nfwrd, nx, length(params), ys, sigma, params_c, dr,
              nnz, rows, cols, vals, qz, Int(pruning), threads)
    end
    try
        err = unsafe_string(ccall(_ksym(:jdyn_korder_error, klib), Cstring, (Ptr{Cvoid},), h))
        isempty(err) || throw(KOrderError(err))
        fetch(name) = begin
            nr, nc = Ref{Cint}(0), Ref{Cint}(0)
            ok = ccall(_ksym(:jdyn_korder_dims, klib), Cint, (Ptr{Cvoid}, Cstring, Ptr{Cint}, Ptr{Cint}), h, name, nr, nc)
            ok == 0 && return nothing
            out = Matrix{Float64}(undef, nr[], nc[])
            ccall(_ksym(:jdyn_korder_copy, klib), Cvoid, (Ptr{Cvoid}, Cstring, Ptr{Float64}), h, name, out)
            out
        end
        res = Dict{String,Any}("ys" => ys, "order_var" => order_var, "state_var" => state_var, "order" => order,
                               "pruning" => pruning, "params" => copy(params), "_counts" => cnt)
        for (nm, dn) in _KORDER_NAMES
            a = fetch(nm)
            a === nothing && continue
            res[dn] = dn == "ghs2" ? vec(a) : a
        end
        for i in 0:order
            res["g_$i"] = fetch("g_$i")
            pruning && (res["pruning_g_$i"] = fetch("pruning_g_$i"))
        end
        keep(res)
        return res
    finally
        ccall(_ksym(:jdyn_korder_free, klib), Cvoid, (Ptr{Cvoid},), h)
    end
end

"""
    k_order_welfare(m; order=nothing, ys=nothing, params=nothing, pruning=nothing, qz_criterium=nothing, Sigma_e=nothing,
                    threads=1, replicate_dynare_bugs=false) -> Dict{String,Matrix{Float64}}

Dynare's `k_order_welfare` MEX file (mex/sources/k_order_welfare, Dynare's own C++ classes in libjdyn_korder): the k-order rule,
then the derivatives of the conditional welfare of a Ramsey model, `Dict("W_0" => ..., ..., "W_order" => ...)` (folded tensors, one
row, as the MEX file returns them), from the planner objective's derivatives and the planner discount factor (the
`optimal_policy_discount_factor` parameter). Only for Ramsey models (Dynare: "The considered model must be a Ramsey-typed model !").
`replicate_dynare_bugs` reproduces Dynare 7.2's assertion failure when the planner objective depends on several variables whose
decision-rule order differs from their declaration order (objective_m.cc asserts that the mapped index is sorted).
"""
function k_order_welfare(m::Model; order=nothing, ys=nothing, params=nothing, pruning=nothing, qz_criterium=nothing, Sigma_e=nothing,
                         threads=1, library=nothing, replicate_dynare_bugs::Bool=false)
    is_ramsey(m) || throw(KOrderError("The considered model must be a Ramsey-typed model !"))
    so = stoch_options(m)
    order === nothing && (order = Int(get(so, "order", 2)))
    order >= 1 || throw(KOrderError("options_.order must be at least 1"))
    _check_order_against_leads_lags(m, order)
    pruning === nothing && (pruning = get(so, "pruning", false) == true)
    qz = JDynCore.qz_criterium(m, qz_criterium)
    order > m.max_deriv_order && throw(KOrderError("the preprocessor output only has derivatives up to order $(m.max_deriv_order)"))
    korder_library(library)
    Libdl.dlsym(_korder_lib[], :jdyn_korder_welfare; throw_error=false) === nothing &&
        throw(KOrderError("the k-order library was built without k_order_welfare; rebuild it with deps/korder/build.sh"))
    if ys === nothing
        ys, params = steady_state(m; params=params)
    end
    params = Vector{Float64}(params === nothing ? m.params : params)
    ys = Vector{Float64}(ys)
    all(isfinite, params) || throw(KOrderError("M_.params contains NaN or Inf"))
    sigma = Matrix{Float64}(Sigma_e === nothing ? m.Sigma_e : Sigma_e)
    all(isfinite, sigma) || throw(KOrderError("M_.Sigma_e contains NaN or Inf"))
    all(isfinite, ys) || throw(KOrderError("dr.ys contains NaN or Inf"))
    beta = planner_discount(m, params)
    order_var, _, cnt = dr_ordering(m.lead_lag_incidence)
    nx = m.n_exo
    yy, x0 = repeat(ys, 3), _derivatives_exo(m, "k-order-zero-exogenous", ys, params)
    nnz = Int32[]; rows = Int32[]; cols = Int32[]; vals = Float64[]
    for o in 1:order
        r, c, v = dynamic_sparse_derivs(m, o, yy, x0, params, ys)
        push!(nnz, length(r)); append!(rows, Int32.(r .- 1)); append!(cols, Int32.(vec(permutedims(c .- 1)))); append!(vals, v)
    end
    all(isfinite, vals) || throw(KOrderError("the derivatives of the model contain NaN or Inf"))
    po = planner_objective(m)
    onnz = Int32[]; ocols = Int32[]; ovals = Float64[]
    for o in 1:order
        c, v = objective_sparse_derivs(m, o, ys, params)
        push!(onnz, length(v)); append!(ocols, Int32.(vec(permutedims(c .- 1)))); append!(ovals, v)
    end
    U = objective_value(po, ys, params)
    dr = Int32.(order_var .- 1)
    klib = _korder_active()
    # the planner objective and a k_order_welfare(...) line of one file ask for the same solve
    ckey = (:welfare, klib == _korder_ref_lib[] && klib != C_NULL, replicate_dynare_bugs, order, cnt, nx, qz, pruning, beta, U, ys, sigma, params, dr, nnz, rows, cols, vals, onnz, ocols, ovals)
    chash = hash(ckey)
    cached = lock(_korder_lock) do
        for (hh, k, r) in _KORDER_CACHE
            hh == chash && isequal(k, ckey) && return r
        end
        nothing
    end
    cached === nothing || return Dict{String,Matrix{Float64}}(k => copy(v) for (k, v) in cached)
    call(sort_keys) = lock(_korder_lock) do
        ccall(_ksym(:jdyn_korder_welfare, klib), Ptr{Cvoid},
              (Cint, Cint, Cint, Cint, Cint, Cint, Cint, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Cint},
               Ptr{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Float64}, Float64, Cint, Cint, Float64, Float64, Ptr{Cint}, Ptr{Cint},
               Ptr{Float64}, Cint),
              order, cnt.nstatic, cnt.npred, cnt.nboth, cnt.nfwrd, nx, length(params), ys, sigma, params, dr,
              nnz, rows, cols, vals, qz, Int(pruning), threads, beta, U, onnz, ocols, ovals, sort_keys)
    end
    err_of(h) = unsafe_string(ccall(_ksym(:jdyn_korder_error, klib), Cstring, (Ptr{Cvoid},), h))
    free(h) = ccall(_ksym(:jdyn_korder_free, klib), Cvoid, (Ptr{Cvoid},), h)
    # strict first (Dynare's objective_m.cc asserts that every mapped derivative index is sorted); only a model that reaches the
    # assertion is a case of the Dynare bug, and then the index is sorted unless the bug is replicated
    h = call(0)
    if occursin("isSorted", err_of(h))
        if dynare_bug("korder-welfare-index-order", replicate_dynare_bugs)
            msg = err_of(h); free(h)
            throw(KOrderError(msg))
        end
        free(h)
        h = call(1)
    end
    try
        err = err_of(h)
        isempty(err) || throw(KOrderError(err))
        out = Dict{String,Matrix{Float64}}()
        for i in 0:order
            nr, nc = Ref{Cint}(0), Ref{Cint}(0)
            ccall(_ksym(:jdyn_korder_dims, klib), Cint, (Ptr{Cvoid}, Cstring, Ptr{Cint}, Ptr{Cint}), h, "W_$i", nr, nc)
            a = Matrix{Float64}(undef, nr[], nc[])
            ccall(_ksym(:jdyn_korder_copy, klib), Cvoid, (Ptr{Cvoid}, Cstring, Ptr{Float64}), h, "W_$i", a)
            out["W_$i"] = a
        end
        lock(_korder_lock) do
            length(_KORDER_CACHE) >= _KORDER_CACHE_MAX && popfirst!(_KORDER_CACHE)
            push!(_KORDER_CACHE, (chash, deepcopy(ckey), Dict{String,Any}(k => copy(v) for (k, v) in out)))
        end
        return out
    finally
        free(h)
    end
end
