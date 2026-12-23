# One call of Dynare's posterior sampler as far as its files go (posterior_sampler.m with posterior_sampler_initialization.m and
# posterior_sampler_core.m): a new run, `load_mh_file`, `mh_recover`. Writes <fname>/metropolis/<fname>_mh<k>_blck<b>.mat, the
# history files <fname>_mh_history_<n>.mat and metropolis.log with Dynare's names, variables and order (MAT-file level 5, src/matv5.jl),
# in files of MAX_nruns = ceil(MaxNumberOfBytes / (npar + 2) / 8) draws. The samplers (src/mcmc_driver.jl) run the draws; this file
# plans which draws go to which file and keeps the generator states at the end of each file (`snapshots`).
# Documented in docs/MH_FILES.md.

# ---------------------------------------------------------------------------------------------------- small helpers
_mh_now() = Libc.strftime("%d-%b-%Y %H:%M:%S", time())

"Octave's `num2str` of a real scalar (what the metropolis.log prints)."
function _num2str(x::Real)
    x = Float64(x)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    x == round(x) && abs(x) < 1e15 && return string(Int(x))
    nd = x == 0 ? 0 : Int(floor(log10(abs(x))))
    nd = min(max(nd + 5, 5), 16)
    strip(Printf.format(Printf.Format("%." * string(nd) * "g"), x))
end

_mh_blck(dir, name, k, b) = joinpath(dir, "$(name)_mh$(k)_blck$(b).mat")
_mh_hist(dir, name, n) = joinpath(dir, "$(name)_mh_history_$(n).mat")
_mh_files(dir, name, re::AbstractString) = isdir(dir) ? sort!([f for f in readdir(dir) if occursin(Regex("^" * replace(name, r"[^A-Za-z0-9_]" => s -> "\\" * s) * re * "\$"), f)]) : String[]
"`dir([BaseName '_mh*_blck*.mat'])` without the temporary files."
_mh_blck_files(dir, name) = _mh_files(dir, name, "_mh\\d+_blck\\d+\\.mat")
_mh_tmp_files(dir, name) = _mh_files(dir, name, "_mh_tmp\\d*_blck\\d+\\.mat")

"The files `<fname>_mh*.mat` (chains, temporary files and history files), as `dir([ MetropolisFolder filesep ModelName '_mh*.mat'])`."
_mh_any_files(dir, name) = _mh_files(dir, name, "_mh[^/]*\\.mat")

"`segments`: the files one chain's `nruns` new draws fill, as posterior_sampler_core.m saves them: `(file, rows of the file, new draws in it, first new row (0-based))`; the first file starts at line `fline` of file `newfile`."
function _mh_segments(nruns::Int, max_nruns::Int, fline::Int, newfile::Int)
    out = NTuple{4,Int}[]
    nruns <= 0 && return out
    size_ = min(max_nruns, fline + nruns - 1)
    done, k, row0 = 0, newfile, fline - 1
    while true
        take = size_ - row0
        push!(out, (k, size_, take, row0))
        done += take
        done >= nruns && break
        size_ = min(nruns - done, max_nruns)
        k += 1; row0 = 0
    end
    out
end

# ---------------------------------------------------------------------------------------------------- the record on disk
_seed_ms(s::ChainSeeds; initial::Bool=false) = initial ?
    MatStruct("Unifor" => UInt32.(s.unifor), "Normal" => UInt32.(s.normal), "global_stream" => zeros(0, 0), "algo" => "state") :
    MatStruct("Unifor" => UInt32.(s.unifor), "Normal" => UInt32.(s.normal), "algo" => "state", "global_stream" => zeros(0, 0))
_seeds_ms(v::Vector{ChainSeeds}; initial::Bool=false) = MatStruct(MatStruct[_seed_ms(s; initial) for s in v])
_col1(x) = reshape(Float64.(collect(x)), :, 1)

"The `record` of Dynare's history file as an ordered struct."
function _record_ms(r::MHRecord)
    ps = Pair{String,Any}["Sampler" => r.sampler, "Nblck" => Float64(r.nblck), "MhDraws" => r.mhdraws, "MAX_nruns" => _col1(r.max_nruns),
                          "AcceptanceRatio" => _row(r.acceptance), "FunctionEvalPerIteration" => _row(r.feval)]
    r.initial_seeds === nothing || push!(ps, "InitialSeeds" => _seeds_ms(r.initial_seeds; initial=r.initial_first))
    push!(ps, "InitialParameters" => r.initial_parameters, "InitialLogPost" => _col1(r.initial_logpost), "LastParameters" => r.last_parameters,
          "LastLogPost" => _col1(r.last_logpost), "LastFileNumber" => Float64(r.last_file), "LastLineNumber" => Float64(r.last_line),
          "MCMCConcludedSuccessfully" => r.concluded, "ProposalScaleVec" => _col1(r.proposal_scale), "ProposalCovariance" => r.proposal_covariance)
    r.last_seeds === nothing || push!(ps, "LastSeeds" => _seeds_ms(r.last_seeds))
    r.keeped === nothing || push!(ps, "KeepedDraws" => MatStruct(Pair{String,Any}["FirstMhFile" => r.keeped.first_file, "FirstLine" => r.keeped.first_line,
                                                                 (r.keeped.distribution === nothing ? Pair{String,Any}[] : ["Distribution" => r.keeped.distribution])...]...))
    r.inefficiency === nothing || push!(ps, "InefficiencyFactorsPerBlock" => r.inefficiency)
    MatStruct(ps...)
end

"`write_mh_history_file.m`: a new history file (the next number); returns the number."
function _write_history!(dir, name, r::MHRecord)
    n = length(_mh_files(dir, name, "_mh_history_.*\\.mat"))
    mat5_write(_mh_hist(dir, name, n), "record" => _record_ms(r), "version" => 2.0)
    r.id = n
    n
end

"`update_last_mh_history_file.m`: rewrites the last history file."
function _update_history!(dir, name, r::MHRecord)
    fs = _mh_files(dir, name, "_mh_history_.*\\.mat")
    isempty(fs) && throw(EstimationError("update_last_mh_history_file: I cannot find any mh-history file in $(dir)!"))
    n = length(fs) - 1
    mat5_write(_mh_hist(dir, name, n), "record" => _record_ms(r), "version" => 2.0)
    r.id = n
    r
end

_mh_log(dir, text; new::Bool=false) = (mkpath(dir); open(joinpath(dir, "metropolis.log"), new ? "w" : "a") do io; write(io, text); end)

function _mh_log_header(nblck, replic, session)
    s = session == 1 ? "% MH log file (Dynare).\n% $(_mh_now()).\n \n\n" : "\n"
    s * "% Session $session.\n \n  Number of blocks...............: $nblck\n  Number of simulations per block: $replic\n \n"
end

function _mh_log_seeds(r::MHRecord)
    r.initial_seeds === nothing && return ""
    io = IOBuffer()
    for (j, s) in enumerate(r.initial_seeds)
        print(io, "    Initial state of the Gaussian random number generator for chain number $j:\n")
        for x in s.normal; print(io, "      ", _num2str(x), "\n"); end
        print(io, "    Initial state of the Uniform random number generator for chain number $j:\n")
        for x in s.unifor; print(io, "      ", _num2str(x), "\n"); end
    end
    String(take!(io))
end

# ---------------------------------------------------------------------------------------------------- reading a chain file
struct MHChainFile
    x2::Matrix{Float64}
    logpo2::Vector{Float64}
    seeds::Vector{Pair{Int,ChainSeeds}}      # LastSeeds: file<k> in order
    accepted_chain::Union{Nothing,Float64}
    feval_chain::Union{Nothing,Float64}
end

function _read_chain_file(path::AbstractString)
    d = MAT.matread(path)
    sd = Pair{Int,ChainSeeds}[]
    ls = get(d, "LastSeeds", nothing)
    if ls isa AbstractDict
        for k in sort!([k for k in keys(ls) if occursin(r"^file\d+$", k)]; by=k -> parse(Int, k[5:end]))
            v = ls[k]
            push!(sd, parse(Int, k[5:end]) => ChainSeeds(Float64.(vec(v["Unifor"])), Float64.(vec(v["Normal"]))))
        end
    end
    sc(k) = haskey(d, k) ? Float64(only(d[k])) : nothing
    MHChainFile(_matmat(d["x2"]), _vecf(d["logpo2"]), sd, sc("accepted_draws_this_chain"), sc("feval_this_chain"))
end

# ---------------------------------------------------------------------------------------------------- writing the files of one chain
"""
posterior_sampler_core.m: the files of one chain from its new draws. `old` is the file the new draws continue (`load_mh_file`,
`mh_recover`). `snaps[i]`: generator states at the end of the i-th file written (nothing without Octave's generators).
Returns `(accepted, feval)` of the session's draws of the chain; appends to metropolis.log.
"""
function _write_chain_files!(dir, name, npar, chain, segs, draws, logpo, acc, neval, snaps, old::Union{Nothing,MHChainFile})
    done = 0
    acc_chain = feval_chain = 0.0
    seeds = old === nothing ? Pair{Int,ChainSeeds}[] : copy(old.seeds)
    for (i, (k, rows, take, row0)) in enumerate(segs)
        x2 = zeros(rows, npar); lp2 = zeros(rows, 1)
        if row0 > 0
            old === nothing && throw(EstimationError("I cannot continue file $k of chain $chain: it is missing"))
            # posterior_sampler_core.m appends rows - row0 rows of zeros to what the file holds: row0 rows, except when mh_recover restarts in a
            # file that was already completed (mh-recover-several-saved-files); the zeros then stay
            x2 = vcat(Matrix{Float64}(old.x2), zeros(rows - row0, npar))
            lp2 = vcat(reshape(Float64.(vec(old.logpo2)), :, 1), zeros(rows - row0, 1))
        end
        x2[row0+1:row0+take, :] = draws[done+1:done+take, :]
        lp2[row0+1:row0+take, 1] = logpo[done+1:done+take]
        a_file = Float64(sum(acc[done+1:done+take]))
        f_file = Float64(sum(neval[done+1:done+take]))
        acc_chain += a_file; feval_chain += f_file
        snaps === nothing || begin
            filter!(p -> first(p) != k, seeds)
            push!(seeds, k => snaps[i])
        end
        # one struct whose fields are the files' structs: names file<k>, one value each
        lsm = MatStruct(String["file$(f)" for (f, _) in seeds], [Any[MatStruct("Unifor" => UInt32.(s.unifor), "Normal" => UInt32.(s.normal), "global_stream" => zeros(0, 0)) for (_, s) in seeds]], (1, 1))
        mat5_write(_mh_blck(dir, name, k, chain), "x2" => x2, "logpo2" => lp2, "LastSeeds" => lsm,
                   "accepted_draws_this_chain" => acc_chain, "accepted_draws_this_file" => a_file,
                   "feval_this_chain" => feval_chain, "feval_this_file" => f_file)
        done += take
        io = IOBuffer()
        print(io, "\n% Mh$(k)Blck$(chain) ($(_mh_now()))\n \n  Number of simulations.: $rows\n")
        print(io, "  Acceptance ratio......: $(_num2str(a_file / rows))\n  Feval per iteration...: $(_num2str(f_file / rows))\n  Posterior mean........:\n")
        for i2 in 1:npar; print(io, "    params:$i2: ", _num2str(_mean(view(x2, :, i2))), "\n"); end
        print(io, "    log2po:", _num2str(_mean(view(lp2, :, 1))), "\n  Minimum value.........:\n")
        for i2 in 1:npar; print(io, "    params:$i2: ", _num2str(minimum(view(x2, :, i2))), "\n"); end
        print(io, "    log2po:", _num2str(minimum(lp2)), "\n  Maximum value.........:\n")
        for i2 in 1:npar; print(io, "    params:$i2: ", _num2str(maximum(view(x2, :, i2))), "\n"); end
        print(io, "    log2po:", _num2str(maximum(lp2)), "\n \n")
        _mh_log(dir, String(take!(io)))
    end
    acc_chain, feval_chain
end
_mean(v) = (s = 0.0; for x in v; s += x; end; s / length(v))

# what the record keeps of chain j after it ran (posterior_sampler_core.m / posterior_sampler.m)
function _record_chain_end!(r::MHRecord, j, x_last, lp_last, acc_chain, feval_chain, nruns, state::Union{Nothing,ChainSeeds})
    r.last_parameters[j, :] = x_last
    r.last_logpost[j] = lp_last
    r.acceptance[j] = acc_chain / nruns
    r.feval[j] = feval_chain / nruns
    if state !== nothing
        if r.last_seeds === nothing
            r.last_seeds = r.initial_seeds === nothing ? ChainSeeds[state for _ in 1:r.nblck] : copy(r.initial_seeds)
        end
        r.last_seeds[j] = state
    end
    r
end

_neval_of(mc, replic) = mc.neval === nothing ? ones(size(mc.log_posterior, 1), replic) : Float64.(mc.neval[:, end-replic+1:end])
_acc_of(mc, replic) = Float64.(mc.accepted[:, end-replic+1:end])

# ---------------------------------------------------------------------------------------------------- sessions
"Files of the chains of `rec` as an MCMCResult (every draw of the files `1..LastFileNumber`, GetAllPosteriorDraws.m)."
function mh_chains_from_files(est::Estimation, rec::MHRecord)
    m = est.model
    draws, lp = load_mh_draws(m, rec.nblck, rec.last_file)
    size(draws, 3) == est.n || throw(EstimationError("load_mh_file: the stored draws are for $(size(draws, 3)) parameters, the model estimates $(est.n)"))
    info = Dict{Symbol,Any}(:method => rec.sampler, :loaded => true)
    rec.last_seeds === nothing || (info[:last_seeds] = rec.last_seeds)
    rec.keeped === nothing || (info[:first_kept] = Int((rec.keeped.first_file - 1) * _max_nruns(est.options, est.n) + rec.keeped.first_line))
    if !isempty(rec.proposal_covariance) && !isempty(rec.proposal_scale)
        info[:proposal_chol] = rec.proposal_covariance; info[:jscale_vector] = rec.proposal_scale; info[:jscale] = rec.proposal_scale[1]
    end
    x0 = size(rec.initial_parameters, 2) == est.n ? rec.initial_parameters : draws[:, 1, :]
    acc = isempty(rec.acceptance) ? fill(NaN, rec.nblck) : rec.acceptance
    MCMCResult(draws, lp, acc, est.names, x0, est.options["mh_drop"], falses(rec.nblck, size(draws, 2)), nothing, info)
end

_max_nruns(o, npar) = Int(ceil(Float64(get(o, "MaxNumberOfBytes", 1e8)) / (npar + 2) / 8))   # options_.MaxNumberOfBytes (copied into est.options by the MCMC stage)

"""
    mh_new_session!(est, mc, replic; ...)

Writes the files of a new Metropolis-Hastings run (posterior_sampler_initialization.m, then posterior_sampler_core.m): the old files, log
and history are deleted first. `mc` holds the draws, `info[:snapshots]` the generator states at the end of each file.
"""
function mh_write_new!(est::Estimation, mc, replic::Int, max_nruns::Int; dir=mh_directory(est.model), init_prev=nothing)
    m = est.model; name = m.name
    mkpath(dir)
    npar = est.n; nb = size(mc.draws, 1)
    for f in _mh_blck_files(dir, name); rm(joinpath(dir, f); force=true); end
    rm(joinpath(dir, "metropolis.log"); force=true)
    for f in _mh_files(dir, name, "_mh_history_.*\\.mat"); rm(joinpath(dir, f); force=true); end
    segs = _mh_segments(replic, max_nruns, 1, 1)
    info = mc.info
    seeds_ok = haskey(info, :initial_seeds) && haskey(info, :snapshots)
    n_files = Int(ceil(replic / max_nruns)); last_lines = replic - (n_files - 1) * max_nruns
    x0 = Matrix{Float64}(reshape(mc.x0, nb, npar)); lp0 = Float64.(get(info, :initial_logpost, zeros(nb)))
    d = get(info, :proposal_chol, zeros(0, 0))
    rec = MHRecord(String(get(info, :method, RWMH)), nb, [Float64(replic) Float64(n_files) Float64(last_lines)], Float64[max_nruns],
                   zeros(nb, npar), zeros(nb), x0, lp0, nothing, seeds_ok ? ChainSeeds[info[:initial_seeds][j] for j in 1:nb] : nothing,
                   Matrix{Float64}(d), Float64.(get(info, :jscale_vector, Float64[])), zeros(nb), fill(NaN, nb), 0.0, n_files, last_lines, 0,
                   nothing, nothing, true)
    log = _mh_log_header(nb, replic, 1)
    init_prev === nothing || (log *= "  Loading initial values from previous MH\n  Past MH path: $(init_prev.path)\n  Past model name: $(init_prev.model)\n \n")
    log *= "  Initial values of the parameters:\n"
    if nb > 1 || init_prev !== nothing
        for j in 1:nb
            log *= "    Blck $j:\n" * join(("      params:$i: $(_num2str(x0[j, i]))\n" for i in 1:npar)) * "      logpo2: $(_num2str(lp0[j]))\n"
        end
    else
        log *= "    Blck 1params:\n" * join(("      $i:$(_num2str(x0[1, i]))\n" for i in 1:npar)) * "    Blck 1logpo2:$(_num2str(lp0[1]))\n"
    end
    log *= " \n \n"
    _mh_log(dir, log; new=true)
    _write_history!(dir, name, rec)
    _mh_log(dir, "  CREATION OF THE MH HISTORY FILE!\n\n    Expected number of files per block.......: $(length(segs)).\n" *
                 "    Expected number of lines in the last file: $(segs[end][2]).\n\n" * _mh_log_seeds(rec) * " \n")
    new = size(mc.draws, 2) - replic
    nev = _neval_of(mc, replic); acc = _acc_of(mc, replic)
    method_tarb = String(get(info, :method, "")) == TARB
    for j in 1:nb
        ac, fe = _write_chain_files!(dir, name, npar, j, segs, mc.draws[j, new+1:end, :], mc.log_posterior[j, new+1:end], acc[j, :],
                                     method_tarb ? ones(replic) : nev[j, :], seeds_ok ? info[:snapshots][j] : nothing, nothing)
        _record_chain_end!(rec, j, mc.draws[j, end, :], mc.log_posterior[j, end], ac, fe, replic, seeds_ok ? info[:last_seeds][j] : nothing)
    end
    rec.concluded = 1.0
    _update_history!(dir, name, rec)
    rec
end

"The record of the last history file with the session of `load_mh_file` added (posterior_sampler_initialization.m)."
function mh_prepare_load!(est::Estimation, rec::MHRecord, replic::Int, nblck::Int, max_nruns::Int, method; dir=mh_directory(est.model))
    m = est.model; name = m.name
    isempty(_mh_any_files(dir, name)) && throw(EstimationError("Estimation::mcmc: I cannot find any MH file to load here!"))
    rec.concluded = 0.0
    LastFile, LastLine = rec.last_file, rec.last_line
    newfile, fline = LastLine < max_nruns ? (LastFile, LastLine + 1) : (LastFile + 1, 1)
    rec.sampler != method && (@warn "Estimation::mcmc: The posterior_sampling_method $method selected differs from the $(rec.sampler) of the original chain. This may create problems with the convergence diagnostics."; rec.sampler = method)
    nsess = size(rec.mhdraws, 1)
    rec.mhdraws = vcat(rec.mhdraws, zeros(1, 3))
    written = max_nruns - LastLine
    to_save = replic - written
    nfiles = Int(ceil(to_save / max_nruns))
    lines = to_save - (nfiles - 1) * max_nruns
    rec.last_file = LastFile + nfiles
    rec.last_line = lines
    rec.mhdraws[end, :] = [replic, nfiles, lines]
    rec.max_nruns = vcat(isempty(rec.max_nruns) ? fill(NaN, nsess) : rec.max_nruns, Float64(max_nruns))
    rec.initial_seeds = rec.last_seeds === nothing ? nothing : copy(rec.last_seeds)
    rec.initial_first = false
    _mh_log(dir, _mh_log_header(rec.nblck, replic, nsess + 1))
    _write_history!(dir, name, rec)
    segs = _mh_segments(replic, max_nruns, fline, newfile)
    (; segs, newfile, fline, nsess)
end

"Writes the files of the new draws of a continued run and finishes the record."
function mh_write_load!(est::Estimation, rec::MHRecord, mc, replic::Int, plan; dir=mh_directory(est.model))
    m = est.model; name = m.name; npar = est.n; nb = rec.nblck
    info = mc.info
    seeds_ok = haskey(info, :snapshots)
    new = size(mc.draws, 2) - replic
    nev = _neval_of(mc, replic); acc = _acc_of(mc, replic)
    method_tarb = rec.sampler == TARB
    old = plan.fline > 1 ? [_read_chain_file(_mh_blck(dir, name, plan.newfile, b)) for b in 1:nb] : nothing
    for j in 1:nb
        ac, fe = _write_chain_files!(dir, name, npar, j, plan.segs, mc.draws[j, new+1:end, :], mc.log_posterior[j, new+1:end], acc[j, :],
                                     method_tarb ? ones(replic) : nev[j, :], seeds_ok ? info[:snapshots][j] : nothing, old === nothing ? nothing : old[j])
        _record_chain_end!(rec, j, mc.draws[j, end, :], mc.log_posterior[j, end], ac, fe, replic, seeds_ok ? info[:last_seeds][j] : nothing)
    end
    rec.concluded = 1.0
    _update_history!(dir, name, rec)
    rec
end

# ---------------------------------------------------------------------------------------------------- mh_recover
"""
posterior_sampler_initialization.m (`mh_recover`): which chains of the last run did not finish, from the files present, and what each
has to redo. Returns a plan: for each chain to run (`todo`) its start, generator state and the files to write; writes the history files as
Dynare does (the record of a finished chain is updated). `replicate_dynare_bugs`: Dynare stores the acceptance ratio in
`record.FunctionEvalPerIteration` of a chain found complete (corrected: the function evaluations per iteration), and goes on in the wrong file
when the crashed run had saved two or more files of a chain (corrected: after the last file saved).
"""
function mh_prepare_recover!(est::Estimation, rec::MHRecord, replic::Int, max_nruns::Int, method; dir=mh_directory(est.model), bugs::Bool=false)
    m = est.model; name = m.name; npar = est.n
    nb = rec.nblck
    !isempty(_mh_tmp_files(dir, name)) && throw(EstimationError("mh_recover with a temporary file (<fname>_mh_tmp_blck<b>.mat, posterior_sampler_options 'save_tmp_file') is not supported"))
    md = rec.mhdraws
    if Int(md[end, 1]) != replic
        @warn "Estimation::mcmc: You cannot specify a different mh_replic than in the chain you are trying to recover; I am resetting mh_replic to $(Int(md[end, 1]))"
        replic = Int(md[end, 1])
    end
    if !isnan(rec.max_nruns[end]) && Int(rec.max_nruns[end]) != max_nruns
        @warn "Estimation::mcmc: You cannot specify a different MaxNumberOfBytes than in the chain you are trying to recover; I am resetting MAX_nruns to $(Int(rec.max_nruns[end]))"
        max_nruns = Int(rec.max_nruns[end])
    end
    old_exists = size(md, 1) > 1
    ilogpo2 = copy(old_exists ? rec.last_logpost : rec.initial_logpost)
    ix2 = copy(old_exists ? rec.last_parameters : rec.initial_parameters)
    nruns = fill(replic, nb)
    if old_exists
        last_line_prev = Int(md[end-1, 3]); last_file_prev = Int(sum(md[1:end-1, 2]))
        if last_line_prev < max_nruns
            newfile, fline, last_full = fill(last_file_prev, nb), fill(last_line_prev + 1, nb), false
        else
            newfile, fline, last_full = fill(last_file_prev + 1, nb), ones(Int, nb), true
        end
    else
        last_line_prev = last_file_prev = 0
        newfile, fline, last_full = ones(Int, nb), ones(Int, nb), true
    end
    rec.sampler != method && method != SLICE && (@warn "Estimation::mcmc: The posterior_sampling_method $method selected differs from the $(rec.sampler) of the original chain. This may create problems with the convergence diagnostics."; rec.sampler = method)
    expected_per = Int(sum(md[:, 2])); expected = expected_per * nb
    total = length(_mh_blck_files(dir, name))
    if expected_per > last_file_prev && total == expected
        throw(EstimationError("Estimation::mcmc: mh_recover option not required! It appears that you don't need to use the mh_recover option! You have to edit the mod file and remove the mh_recover option in the estimation command."))
    end
    nfiles = zeros(Int, nb); complete = trues(nb)
    for b in 1:nb
        nfiles[b] = length(_mh_files(dir, name, "_mh\\d+_blck$(b)\\.mat"))
        if expected_per == last_file_prev
            lp = _vecf(MAT.matread(_mh_blck(dir, name, last_file_prev, b))["logpo2"])
            length(lp) == last_line_prev && (complete[b] = false)
        end
    end
    fblock = [nfiles[b] < expected_per || !complete[b] for b in 1:nb]
    existing_last = zeros(Int, nb)
    update_record = false
    states = Vector{Union{Nothing,ChainSeeds}}(nothing, nb)
    for k in 1:nb
        if fblock[k]
            saved = nfiles[k]
            if !last_full
                if saved == newfile[k]
                    loaded = MAT.matread(_mh_blck(dir, name, newfile[k], k))
                    if size(_matmat(loaded["x2"]), 1) == max_nruns
                        newfile[k] += 1; fline[k] = 1
                        existing_last[k] = max_nruns - Int(md[end-1, 3])
                    else
                        existing_last[k] = 0
                    end
                end
            else
                existing_last[k] = 0
                saved == newfile[k] && (newfile[k] += 1)
            end
            # posterior_sampler_initialization.m (l. 540 and 553) moves NewFile on only when the number of files saved EQUALS it: after a crash that
            # left two or more new files, the recovered draws overwrite the first of them and the last files are never written. Corrected: go on after
            # the last file saved, which is full (saved < expected_per); the crashed run also completed the partly full file of the session before.
            if newfile[k] < saved < expected_per && !dynare_bug("mh-recover-several-saved-files", bugs)
                last_full || (existing_last[k] = max_nruns - last_line_prev)
                newfile[k] = saved + 1; fline[k] = 1
            end
            if 0 < saved < expected_per
                cf = _read_chain_file(_mh_blck(dir, name, saved, k))
                ilogpo2[k] = cf.logpo2[end]
                ix2[k, :] = cf.x2[end, :]
                nruns[k] = nruns[k] - existing_last[k] - (saved - last_file_prev) * max_nruns
                idx = findfirst(p -> first(p) == saved, cf.seeds)
                if idx !== nothing
                    s = last(cf.seeds[idx])
                    rec.initial_seeds === nothing && (rec.initial_seeds = ChainSeeds[s for _ in 1:nb])
                    rec.initial_seeds[k] = s
                else
                    @warn "Estimation::mcmc: You are trying to recover a chain generated with an older Dynare version. I am using the default seeds to continue the chain."
                end
                update_record ? _update_history!(dir, name, rec) : _write_history!(dir, name, rec)
                update_record = true
            end
        else
            cf = _read_chain_file(_mh_blck(dir, name, expected_per, k))
            ilogpo2[k] = cf.logpo2[end]
            ix2[k, :] = cf.x2[end, :]
            nruns[k] = 0
            idx = findfirst(p -> first(p) == expected_per, cf.seeds)
            if idx !== nothing
                rec.last_seeds === nothing && (rec.last_seeds = rec.initial_seeds === nothing ? ChainSeeds[] : copy(rec.initial_seeds))
                while length(rec.last_seeds) < nb; push!(rec.last_seeds, rec.initial_seeds[length(rec.last_seeds)+1]); end
                rec.last_seeds[k] = last(cf.seeds[idx])
            else
                @warn "Estimation::mcmc: You are trying to recover a chain generated with an older Dynare version. I am using the default seeds to continue the chain."
            end
            if cf.accepted_chain !== nothing
                a = cf.accepted_chain / md[end, 1]
                rec.acceptance[k] = a
                # Dynare 7.2 stores the acceptance ratio in FunctionEvalPerIteration too (posterior_sampler_initialization.m)
                fe = cf.feval_chain === nothing ? a : cf.feval_chain / md[end, 1]
                rec.feval[k] = (fe != a ? dynare_bug("mh-recover-function-evals", bugs) : bugs) ? a : fe
            end
            rec.last_logpost[k] = ilogpo2[k]
            rec.last_parameters[k, :] = ix2[k, :]
            _update_history!(dir, name, rec)
        end
    end
    todo = [k for k in 1:nb if fblock[k]]
    isempty(todo) && throw(EstimationError("mh_recover found no unfinished chain"))
    fb0 = todo[1]
    any(k -> !fblock[k], fb0:nb) && throw(EstimationError("mh_recover of a chain followed by a complete chain (a run in parallel) is not supported (Dynare's posterior_sampler_core.m itself fails there)"))
    (; todo, nruns, newfile, fline, ix2, ilogpo2, max_nruns, replic)
end

# the earlier state of one chain as an MCMCResult the samplers continue from
function _chain_previous(est::Estimation, rec::MHRecord, x, lp, state::Union{Nothing,ChainSeeds})
    info = Dict{Symbol,Any}(:method => rec.sampler, :loaded => true)
    state === nothing || (info[:last_seeds] = ChainSeeds[state])
    if !isempty(rec.proposal_covariance) && !isempty(rec.proposal_scale)
        info[:proposal_chol] = rec.proposal_covariance; info[:jscale_vector] = rec.proposal_scale; info[:jscale] = rec.proposal_scale[1]
    end
    MCMCResult(reshape(Float64.(x), 1, 1, :), reshape([Float64(lp)], 1, 1)[:, :], [NaN], est.names, reshape(Float64.(x), 1, :), est.options["mh_drop"], falses(1, 1), nothing, info)
end

"""
Runs the unfinished chains of a recovery one after the other (`sampler(previous, nruns, snapshots)` returns the MCMCResult of the continued
chain), writes their files and finishes the record; returns the chains of the whole run read back from the files.
"""
function mh_run_recover!(est::Estimation, rec::MHRecord, plan, sampler::Function; dir=mh_directory(est.model))
    m = est.model; name = m.name; npar = est.n
    final_state = nothing
    for k in plan.todo
        plan.nruns[k] <= 0 && continue
        segs = _mh_segments(plan.nruns[k], plan.max_nruns, plan.fline[k], plan.newfile[k])
        bounds = cumsum([s[3] for s in segs])
        st = rec.initial_seeds === nothing ? nothing : rec.initial_seeds[k]
        prev = _chain_previous(est, rec, plan.ix2[k, :], plan.ilogpo2[k], st)
        mc = sampler(prev, plan.nruns[k], bounds)
        n = plan.nruns[k]
        old = segs[1][4] > 0 ? _read_chain_file(_mh_blck(dir, name, plan.newfile[k], k)) : nothing
        info = mc.info
        seeds_ok = haskey(info, :snapshots)
        nev = mc.neval === nothing ? ones(1, n) : Float64.(mc.neval[:, end-n+1:end])
        rec.sampler == TARB && (nev = ones(1, n))
        ac, fe = _write_chain_files!(dir, name, npar, k, segs, mc.draws[1, end-n+1:end, :], mc.log_posterior[1, end-n+1:end], Float64.(mc.accepted[1, end-n+1:end]),
                                     nev[1, :], seeds_ok ? info[:snapshots][1] : nothing, old)
        fs = haskey(info, :last_seeds) ? info[:last_seeds][1] : nothing
        _record_chain_end!(rec, k, mc.draws[1, end, :], mc.log_posterior[1, end], ac, fe, n, fs)
        final_state = fs
    end
    rec.concluded = 1.0
    _update_history!(dir, name, rec)
    final_state
end

# ---------------------------------------------------------------------------------------------------- CutSample / diagnostics
"CutSample.m: the burn-in in the last history file (`record.KeepedDraws`)."
function mh_cut_sample!(est::Estimation, drop::Real; dir=mh_directory(est.model))
    m = est.model; name = m.name
    isempty(_mh_files(dir, name, "_mh_history_.*\\.mat")) && return nothing
    rec = load_last_mh_history(m; dir=dir)
    npar = size(rec.last_parameters, 2)
    maxn = _max_nruns(est.options, npar)
    tf, td = Int(sum(rec.mhdraws[:, 2])), Int(sum(rec.mhdraws[:, 1]))
    fd = max(1, Int(floor(Float64(drop) * td)) + 1)
    ff = Int(ceil(fd / maxn)); fl = fd - (ff - 1) * maxn
    dist = rec.keeped === nothing ? nothing : rec.keeped.distribution       # kept (or absent) where no branch below applies, as in CutSample.m
    if (tf - 1) - (ff + 1) + 1 > 0
        dist = reshape(vcat(Float64(maxn - fl + 1), fill(Float64(maxn), (tf - 1) - (ff + 1) + 1), rec.mhdraws[end, 3]), :, 1)
    elseif tf == 1
        dist = zeros(0, 0)
    elseif tf == 2 && ff > 1
        dist = reshape([Float64(maxn - fl + 1), rec.mhdraws[end, 3]], :, 1)
    end
    rec.keeped = (first_file=Float64(ff), first_line=Float64(fl), distribution=dist === nothing ? nothing : Matrix{Float64}(dist))
    _update_history!(dir, name, rec)
    rec
end

"mcmc_diagnostics.m: `record.InefficiencyFactorsPerBlock`."
function mh_store_inefficiency!(m::Model, ifac::AbstractMatrix; dir=mh_directory(m))
    isempty(_mh_files(dir, m.name, "_mh_history_.*\\.mat")) && return nothing
    rec = load_last_mh_history(m; dir=dir)
    rec.inefficiency = Matrix{Float64}(ifac)
    _update_history!(dir, m.name, rec)
    rec
end
