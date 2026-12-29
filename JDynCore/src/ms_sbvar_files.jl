# The two input files of Dynare's MS-SBVAR C programs, and running those programs.
#
# The files are ported from pydyn (pydyn/ms_sbvar/setup.py), which follows matlab/ms-sbvar/{ms_sbvar_setup,ms_write_markov_file,
# check_datafile_years_assigned}.m of Dynare 7.2 (Copyright (C) 2011-2026 Dynare Team) and contrib/ms-sbvar/TZcode/MatlabFiles/
# fn_fprintmatrix.m (Copyright (C) 1997-2012 Tao Zha); the runner from pydyn/ms_sbvar/programs.py. GPL-3.0-or-later, modified in 2026.
#
# The programs talk to each other through files with fixed names (est_final_<tag>.out, simulation_<tag>.out ...) in the current folder,
# call exit on errors and do not free all their memory. So each call is a process of its own, in a scratch folder that holds copies of the
# files of its tags; what it wrote is handed back only when it has ended well. A run that fails or is interrupted leaves the user's folder
# as it was.

"""
`options_.ms.ms_chain(i)`: the expected duration of each regime, and the equations whose coefficients and variances the chain controls
(numbers, or `:all`). `targets`: for each regime of today the regimes it can go to tomorrow (`nothing`: Dynare's rule, the neighbours).
"""
mutable struct MsChain
    durations::Vector{Float64}
    coefficients::Union{Symbol,Vector{Int}}
    variances::Union{Symbol,Vector{Int}}
    targets::Union{Nothing,Vector{Vector{Int}}}
end

"The restrictions `[today, tomorrow, probability]` of `markov_switching`. The C programs can fix a probability at 0 only."
function _ms_restrict!(c::MsChain, rows)
    n = length(c.durations)
    out = [Set(1:n) for _ in 1:n]
    for (today, tomorrow, p) in rows
        (today in 1:n && tomorrow in 1:n) ||
            _ms_err("markov_switching: restriction [$(_ms_fmt("%g", today)), $(_ms_fmt("%g", tomorrow)), $(_ms_fmt("%g", p))]: the regimes are numbered 1 to $n")
        if p == 1
            intersect!(out[Int(today)], (Int(tomorrow),))
        elseif p == 0
            delete!(out[Int(today)], Int(tomorrow))
        else
            _ms_err("markov_switching: the C programs cannot fix a transition probability at $(_ms_fmt("%g", p)), only at 0 or 1")
        end
    end
    all(!isempty, out) || _ms_err("markov_switching: the restrictions leave a regime without a transition")
    c.targets = [sort!(collect(t)) for t in out]
    c
end

"`check_datafile_years_assigned.m`: the last year and subperiod of the sample."
function _ms_sample_dates(nobs, freq, year, subperiod, final_year, final_subperiod)
    year === nothing && _ms_err("Must set initial_year option")
    final_year === nothing && return year + fld(nobs - 1, freq), mod(subperiod + nobs - 2, freq) + 1
    final_year, final_subperiod === nothing ? freq : final_subperiod
end

"The rows of `data` from the first period to the last one."
function _ms_sample(data, freq, year, subperiod, final_year, final_subperiod)
    n = (final_year - year) * freq + (final_subperiod - subperiod + 1)
    n > size(data, 1) && _ms_err("index ($n,_): out of bound; value $n out of bound $(size(data, 1)) (the sample to " *
                                 "$final_year:$final_subperiod is longer than the data)")
    n <= 0 && _ms_err("the sample is empty: the last period lies before the first")
    z = Matrix{Float64}(data[1:n, :])
    any(isnan, z) && _ms_err("some data for estimation period are unavailable.")
    z
end

function _ms_print_matrix(io, M::AbstractMatrix, integer::Bool=false)
    for i in axes(M, 1)
        for j in axes(M, 2)
            integer ? @printf(io, " %d ", M[i, j]) : @printf(io, " %.16e ", M[i, j])
        end
        print(io, "\n")
    end
    print(io, "\n\n")
end

function _ms_print_plain(io, M::AbstractMatrix)
    for i in axes(M, 1)
        for j in axes(M, 2)
            @printf(io, " %20.15f ", M[i, j])
        end
        print(io, "\n")
    end
    print(io, "\n\n")
end

"The text of `matlab_<tag>.prn` for an `MsEstimate`."
function _ms_matlab_file(est::MsEstimate, nlags, alpha, beta, gsig2_lmdm, specification)
    d = est.data
    nvar = size(d.y, 2)
    n0, npar = [size(u, 2) for u in est.U], [size(v, 2) for v in est.V]
    io = IOBuffer()
    head(t) = print(io, "\n//== ", t, " ==//\n")
    for (t, v) in (("gxia: alpha parameter for gamma prior of xi", alpha), ("gxib: beta parameter for gamma prior of xi", beta),
                   ("glamdasig: sigma parameter for normal prior of lamda", sqrt(gsig2_lmdm)))
        head(t); @printf(io, " %20.15f \n\n", v)
    end
    head("lags, nvar, nStates, T"); @printf(io, " %d  %d  %d  %d\n\n\n", nlags, nvar, -1, _ms_fss(d))
    head("A0hat: nvar-by-nvar"); _ms_print_matrix(io, est.A0)
    head("Aphat: ncoef(lags*nvar+1)-by-nvar"); _ms_print_matrix(io, est.Aplus)
    head("n0const: nvar-by-1"); _ms_print_matrix(io, reshape(n0, 1, :), true)
    head("npconst: nvar-by-1"); _ms_print_matrix(io, reshape(npar, 1, :), true)
    head("Specification (0=default  1=Sims-Zha  2=Random Walk)"); @printf(io, "%d\n\n", specification)
    head("Uiconst: cell(nvar,1) and nvar-by-n0const(i) for the ith cell (equation)"); foreach(u -> _ms_print_matrix(io, u), est.U)
    head("Viconst: cell(nvar,1) and ncoef-by-n0const(i) for the ith cell (equation)"); foreach(v -> _ms_print_matrix(io, v), est.V)
    head("H0barconstcell: cell(nvar,1) and n-by-n for the ith cell (equation)"); foreach(_ -> _ms_print_matrix(io, est.H0), 1:nvar)
    head("Hpbarconstcell: cell(nvar,1) and ncoef-by-ncoef for the ith cell (equation)"); foreach(_ -> _ms_print_matrix(io, est.Hp), 1:nvar)
    head("Xright -- X: T-by-ncoef"); _ms_print_plain(io, d.phi)
    head("Yleft -- Y: T-by-nvar"); _ms_print_plain(io, d.y)
    String(take!(io))
end

"The `n`-by-2 matrix that ties column `i` of the transition matrix to two free probabilities: only moves to a neighbouring regime."
function _ms_column_restrictions(n, i)
    M = zeros(n, 2)
    if i == 1
        for k in 1:min(n, 2)
            M[k, k] = 1.0
        end
    elseif i == n
        M[n-1, 1] = M[n, 2] = 1.0
    else
        M[i-1, 1] = M[i+1, 1] = 0.5
        M[i, 2] = 1.0
    end
    M
end

"The text of `<tag>_markov_file.dat`."
function _ms_markov_file(chains::Vector{MsChain}, nvar, nlags)
    io = IOBuffer()
    @printf(io, "//== Markov State Variables with Simple Restrictions ==//\n\n//== Number Observations ==//\n0\n\n//== Number independent state variables ==//\n%d\n\n",
            length(chains))
    for (c, chain) in enumerate(chains)
        n = length(chain.durations)
        n == 0 && _ms_err("Chain $c does not feature any regime states. Did you forget to specify them?")
        @printf(io, "//== Number of states for state_variable[%d] ==//\n%d\n\n//== Transition matrix prior for state_variable[%d] ==//\n", c, n, c)
        alpha = ones(n, n)
        for (i, duration) in enumerate(chain.durations)
            p = 1 - 1 / duration
            # with fewer moves than n the prior mean of staying keeps the declared duration
            t = chain.targets
            moves = t !== nothing && i in t[i] && length(t[i]) > 1 ? length(t[i]) : n
            alpha[i, i] = p * (moves - 1) / (1 - p)
            for v in view(alpha, i, :)
                @printf(io, "%22.16f", v)
            end
            print(io, "\n")
        end
        columns = chain.targets === nothing ? [_ms_column_restrictions(n, i) for i in 1:n] :
                  [Matrix{Float64}(I, n, n)[:, t] for t in chain.targets]
        @printf(io, "\n//== Dirichlet dimensions for state_variable[%d] ==//\n", c)
        for M in columns
            @printf(io, "%d ", size(M, 2))
        end
        @printf(io, "\n\n//== Column restrictions for state_variable[%d] ==//\n", c)
        for M in columns
            for r in axes(M, 1)
                for v in view(M, r, :)
                    @printf(io, "%f ", v)
                end
                print(io, "\n")
            end
            print(io, "\n")
        end
    end
    @printf(io, "//== Number Variables ==//\n%d\n\n//== Number Lags ==//\n%d\n\n//== Exogenous Variables ==//\n1\n\n", nvar, nlags)
    table(what) = for eq in 1:nvar
        for c in chains
            which = getfield(c, what)
            @printf(io, "%d ", which === :all || eq in which)
        end
        print(io, "\n")
    end
    print(io, "//== Controlling states variables for coefficients ==//\n"); table(:coefficients)
    print(io, "\n//== Controlling states variables for variance ==//\n"); table(:variances)
    String(take!(io))
end

# ------------------------------------------------------------------------------------------------ the programs
const _MS_INIT, _MS_COMMAND = "ms_sbvar_create_init_file", "ms_sbvar_command_line"

"""
The path of one of Dynare's MS-SBVAR programs: in the folder named by `JDYN_MSBVAR_DIR`, else in `deps/msbvar` (built by `deps/msbvar/build.sh`), else in the
lazy artifact `msbvar` (x86_64 Linux), which is downloaded when it is first needed.
"""
function _ms_program(name)
    exe = Sys.iswindows() ? name * ".exe" : name
    places = String[]
    haskey(ENV, "JDYN_MSBVAR_DIR") && push!(places, ENV["JDYN_MSBVAR_DIR"])
    push!(places, joinpath(dirname(@__DIR__), "deps", "msbvar"))
    usable(f) = isfile(f) && Sys.isexecutable(f)
    for p in places
        usable(joinpath(p, exe)) && return joinpath(p, exe)
    end
    p = _artifact_folder("msbvar", "Dynare's programs for Markov-switching VARs (3 MB, needed once)")
    p !== nothing && usable(joinpath(p, exe)) && return joinpath(p, exe)
    _ms_err("the program $name was not found (looked in $(join(places, ", ")))$(_download_failure("msbvar")): the ms_* commands run Dynare's own C programs. " *
            "There are ready ones for x86_64 Linux only; elsewhere they are built with JDynCore/deps/msbvar/build.sh <Dynare 7.2 source tree> " *
            "(docs/MS_SBVAR.md; JDYN_MSBVAR_DIR names another folder)")
end

"Run `f(dir)` in a temporary folder with copies of `sources` (name in the folder => path)."
function _ms_scratch(f, sources)
    d = mktempdir(; prefix="jdyn_msbvar_")
    try
        for (name, path) in sources
            cp(path, joinpath(d, name); follow_symlinks=true)
            chmod(joinpath(d, name), 0o644)
        end
        f(d)
    finally
        rm(d; recursive=true, force=true)
    end
end

"Run a program in `folder`, echoing its output when `echo`; an error with the last lines when it fails. Returns the last lines."
function _ms_run(name, words, folder, echo::Bool)
    exe = _ms_program(name)
    env = copy(ENV)
    env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"] = "1"
    env["LC_ALL"] = "C"
    delete!(env, "LD_LIBRARY_PATH")                 # Julia's own libraries are not for this process
    out = Pipe()
    p = run(pipeline(ignorestatus(setenv(Cmd(`$exe $words`; dir=folder), env)); stdin=devnull, stdout=out, stderr=out); wait=false)
    close(out.in)
    last_ = String[]
    try
        for line in eachline(out)
            if !isempty(strip(line))
                push!(last_, line)
                length(last_) > 8 && popfirst!(last_)
            end
            echo && println(line)
        end
        wait(p)
    finally
        process_running(p) && (kill(p, Base.SIGKILL); wait(p))
    end
    if !success(p)
        how = p.termsignal != 0 ? "was stopped by signal $(p.termsignal)" : "stopped with an error"
        _ms_err("the program $name $how" * (isempty(last_) ? "" : ":\n  " * join(last_, "\n  ")))
    end
    last_
end
