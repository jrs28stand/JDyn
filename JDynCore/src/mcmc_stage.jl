# The sampling stage of `estimation` (dynare_estimation_1.m, from the mode file / mode search to the posterior statistics) for the
# samplers of src/samplers.jl, src/smc.jl and src/mcmc_driver.jl, with Dynare's `mode_file`, `load_mh_file` and the MH files on disk.
# Hooks are called from results_estimation.jl.

"The workspace's seed (`options_.DynareRandomStreams.seed`) after syncing its stream."
function _ws_seed(ws)
    dynare_rng(ws)
    st = _streams(ws.model)
    something(st.written, st.seed)
end

function _estopt(est::Estimation, key, default)
    v = get(est.options, key, default)
    v === nothing ? default : v
end

"The posterior sampling method of the estimation (default random walk)."
sampling_method(est::Estimation) = String(_estopt(est, "posterior_sampling_method", RWMH))

"Does Dynare skip the mode search for this sampler? SMC samplers and the slice sampler that does not start from the mode."
function samples_without_mode(est::Estimation)
    _est_flag(get(est.options, "mh_posterior_mode_estimation", false)) && return true     # dynare_estimation_1.m: no smoother-only step, no mode search
    # dynare_estimation_init.m calls check_posterior_sampler_options.m (which sets mh_posterior_mode_estimation for SMC and the slice) only
    # when there is a sampler run: mh_replic > 0 or load_mh_file; without one the mode file is read and used
    meth = sampling_method(est)
    meth in SMC_METHODS && return true
    (Int(something(get(est.options, "mh_replic", 0), 0)) > 0 || _est_flag(get(est.options, "load_mh_file", false))) || return false
    meth == SLICE || return false
    !_est_flag(get(merge(Dict{String,Any}(_estopt(est, "posterior_sampler_fields", Pair{String,Any}[])),
                         _kv_dict(_estopt(est, "posterior_sampler_options", nothing))), "slice_initialize_with_mode", 0))
end
_kv_dict(spec) = Dict{String,Any}(_kv_pairs(spec))

"""
    mode_from_file(est, name) -> ModeResult

`mode_compute=0` with `mode_file`: the mode `xparam1` and Hessian `hh` of Dynare's file (`<fname>_mode.mat`; names matched as
`check_mode_file.m`), with the inverse Hessian and Laplace approximation as `dynare_estimation_1.m` computes them.
"""
function mode_from_file(est::Estimation, name::AbstractString)
    mf = read_mode_file(est.model, name)
    x, hh = match_mode_file(est, mf; mode_compute=0)
    out = ModeResult(copy(x), est.names, log_posterior(est, x), nothing, nothing, NaN, true, "mode_file", 0, 0)
    if est.options["cova_compute"] != 0
        hh === nothing && throw(EstimationError("mode_file $name has no Hessian (variable hh): use cova_compute=0 or a mode file written with the Hessian"))
        out.hessian = Matrix{Float64}(hh)
        _set_inv_hessian!(out, out.hessian)
        out.inv_hessian !== nothing && is_bayesian(est.prior) && (out.laplace = laplace(est, x, out.inv_hessian))
    end
    out
end

"The earlier MCMC of `load_mh_file` as an MCMCResult (Dynare's `load_last_mh_history_file` and the `_mh<k>_blck<j>` files)."
function load_previous_mcmc(est::Estimation)
    rec = load_last_mh_history(est.model)
    (!isnan(rec.concluded) && rec.concluded == 0) &&
        throw(EstimationError("You are trying to load an MCMC that did not finish successfully. Please use mh_recover."))
    mh_chains_from_files(est, rec), rec
end

"""
posterior_sampler_initialization.m with `mh_initialize_from_previous_mcmc`: the record of an earlier MCMC (the last history file of
`<directory>/metropolis`, or the `record` file named), the earlier run's prior definition (`<folder>/prior/definition.mat`, or the
`prior` file named); its last parameters are placed on the parameters both runs estimate (by name), the others (and those outside the
present bounds) are drawn as for a new chain; the chains continue from its last generator states. Paths are relative to the .mod file's
folder (Dynare runs there).
"""
function _previous_mcmc_init(est::Estimation, nblck::Int; replicate_dynare_bugs::Bool=false)
    o = est.options
    m = est.model
    disp = "Estimation::mcmc"
    str(k) = (v = get(o, "mh_initialize_from_previous_mcmc." * k, ""); v === nothing ? "" : v isa AbstractArray ? (isempty(v) ? "" : string(first(v))) : string(v))
    dir0, rec0, pri0 = str("directory"), str("record"), str("prior")
    at(p) = (q = replace(p, '\\' => '/'); isabspath(q) ? q : joinpath(m.mod_dir, q))
    if !isempty(rec0)
        f = at(rec0)
        isfile(f) || (println("$disp: Wrong value for mh_initialize_from_previous_mcmc_record option."); throw(EstimationError("$disp: Path to record file is not found!")))
        record = _read_mh_history(f, 0)
        metro_str = dirname(replace(rec0, '\\' => '/'))
        folder = dirname(dirname(f))
    else
        folder = at(dir0)
        metro_str = replace(dir0, '\\' => '/') * "/metropolis"
        record = load_last_mh_history(m; dir=joinpath(folder, "metropolis"), name=basename(normpath(folder)),
                                      msg="Estimation::load_mh_file: I cannot find any mh-history file in $(metro_str)!")
    end
    model0 = basename(normpath(folder))
    (!isnan(record.concluded) && record.concluded == 0) &&
        throw(EstimationError("$disp: You are trying to load an MCMC that did not finish successfully. Please use 'mh_recover'!"))
    println("$disp: Initializing from past Metropolis-Hastings simulations...")
    println("$disp: Past MH path $metro_str")
    println("$disp: Past model name $model0")
    if record.nblck != nblck
        println("$disp: The specified number of blocks doesn't match with the previous number of blocks!")
        println("$disp: You declared $nblck blocks, but the previous number of blocks was $(record.nblck).")
        println("$disp: I will run the Metropolis-Hastings with $(record.nblck) block.")
        nblck = record.nblck
    end
    pf = isempty(pri0) ? joinpath(folder, "prior", "definition.mat") : at(pri0)
    if !isempty(pri0) && !isfile(pf)
        print("$disp: Wrong value for mh_initialize_from_previous_mcmc_prior option.")
        throw(EstimationError("$disp: Path to prior file is not found!"))
    end
    names0 = String[string(x) for x in vec(mat_read(pf)["bayestopt_"]["name"])]
    lb, ub = prior_bounds(est.prior, o["prior_trunc"])                 # mh_bounds
    new = BitVector([!(nm in names0) for nm in est.names])
    ix2 = zeros(nblck, est.n)
    last = record.last_parameters
    for (i, nm) in enumerate(est.names)
        k = findfirst(==(nm), names0)
        k === nothing || (ix2[:, i] = last[:, k])
    end
    for j in 1:nblck
        if !(all(ix2[j, :] .>= lb) && all(ix2[j, :] .<= ub))
            new .|= (ix2[j, :] .< lb) .| (ix2[j, :] .> ub)
        end
    end
    record.last_seeds === nothing && throw(EstimationError("$disp: the previous MCMC's history file has no generator states (LastSeeds)"))
    # posterior_sampler_initialization.m:316/319: `record.InitialSeeds.algo = record0.InitialSeeds.algo` without an index (Dynare stops
    # with more than one chain); the corrected form assigns per chain InitialSeeds(j).algo / .global_stream from record0.InitialSeeds(j)
    # (the history files JDyn writes carry them for every chain).
    if nblck > 1 && dynare_bug("mh-init-previous-mcmc-multichain-seeds", replicate_dynare_bugs)
        throw(EstimationError("invalid dot name structure assignment because the structure array is empty.  Specify a subscript on the structure array to resolve."))
    end
    (nblck=nblck, ix2=ix2, new=new, seeds=record.last_seeds, path=metro_str, model=model0)
end

"""
Run the sampler of the estimation (`posterior_sampler`, or an SMC sampler), write Dynare's MH files, compute the posterior
statistics, diagnostics and the posterior analyses of `_posterior_stage!`; returns `(mc, post, theta)` with `theta` the posterior mean.
`mode` is nothing for samplers that do not start from a mode.
"""
function _mcmc_block!(ws, m::Model, est::Estimation, mode, vl, seed)
    o = est.options
    oo = ws.oo_
    method = sampling_method(est)
    kind = _mcmc_kind(est, nothing)
    sd = kind == :octave ? _ws_seed(ws) : seed
    load_mh = _est_flag(get(o, "load_mh_file", false))
    recover = _est_flag(get(o, "mh_recover", false))
    bugs = _optb(ws, "replicate_dynare_bugs", false)
    mhm = NaN
    # mh_posterior_mode_estimation (dynare_estimation_1.m): the chains start from the prior mode with the prior variances as the proposal
    # covariance, and the run only finds the posterior mode (the slice and SMC samplers switch the option off: check_posterior_sampler_options.m)
    mode_run = _est_flag(get(o, "mh_posterior_mode_estimation", false)) && !(method in SMC_METHODS) && method != SLICE
    start_cov = nothing
    if mode_run
        v = abs2.(est.prior.p2); v[isinf.(v)] .= 1.0
        start_cov = Matrix{Float64}(set_mcmc_jumping_covariance(Matrix{Float64}(Diagonal(v)), est.n, String(get(o, "mcmc_jumping_covariance", "hessian")), est; replicate_dynare_bugs=bugs))
        x = prior_mode(est.prior)
        for i in eachindex(x)
            (isnan(x[i]) || x[i] < est.lb[i] || x[i] > est.ub[i]) && (x[i] = est.prior.p1[i])
        end
        mode = x
    end
    local mc, smc
    max_nruns = _max_nruns(o, est.n)
    smc = nothing
    if method in SMC_METHODS
        smc = sample_smc(est; seed=method == ONLINE ? nothing : sd)              # (online_auxiliary_filter.m sets the 'default' seed)
        mc = as_mcmc(smc)
        try
            _write_sampler_files(m, smc)
        catch e
            @warn "estimation: the files of the sampler could not be written" exception = e
        end
        smc isa OnlineResult && _fig_est!(ws, :online, est; result=smc)
        # what follows the sampler (the sub-sample of draws, the forecast shocks) continues from the state it leaves Dynare's global stream in
        g = dynare_rng(ws)
        kind == :octave && g isa OctaveRNG && smc.rng isa OctaveRNG && ((g.u, g.n) = (smc.rng.u, smc.rng.n))
        if _est_flag(get(o, "smc_posterior_mode_estimation", false))
            _smc_mode_only!(oo, m, est, smc)
            return mc, nothing, copy(est.x0)                                    # dynare_estimation_1.m returns here: M_ stays at the initial values
        end
    else
        previous = nothing; rec = nothing
        replic = Int(o["mh_replic"])
        o["MaxNumberOfBytes"] = Float64(_optf(ws, "MaxNumberOfBytes", 1e8))        # options_.MaxNumberOfBytes: the size of the files
        max_nruns = _max_nruns(o, est.n)
        takes(fline, newfile, n) = cumsum([s[3] for s in _mh_segments(n, max_nruns, fline, newfile)])
        if recover
            # posterior_sampler_initialization.m: the chains that stopped are run again from the last draw saved, with the generator state saved with it
            rec = load_last_mh_history(m)
            plan = mh_prepare_recover!(est, rec, replic, max_nruns, method; bugs=bugs)
            sampler = (prev, n, bounds) -> sample_mcmc(est; as_dynare=true, mode=mode, cov=start_cov, previous=prev, replic=n, seed=sd, rng=kind, snapshots=bounds, replicate_dynare_bugs=bugs)
            fs = mh_run_recover!(est, rec, plan, sampler)
            mc = mh_chains_from_files(est, rec)
            g = dynare_rng(ws)
            kind == :octave && g isa OctaveRNG && fs !== nothing && (octave_set_state!(g.u, fs.unifor); octave_set_state!(g.n, fs.normal))
        else
            if load_mh
                previous, rec = load_previous_mcmc(est)
                ws.state[:mh_first_kept] = get(previous.info, :first_kept, nothing)       # before CutSample changes it
            end
            init_prev = (!load_mh && _est_flag(get(o, "mh_initialize_from_previous_mcmc.status", false))) ?
                        _previous_mcmc_init(est, Int(o["mh_nblck"]); replicate_dynare_bugs=bugs) : nothing
            plan = nothing
            if load_mh && replic > 0
                plan = mh_prepare_load!(est, rec, replic, rec.nblck, max_nruns, method)
            end
            # One sampler for both generator kinds: the chains are stepped draw by draw and the generator state is saved with each
            # MH file, so that load_mh_file and mh_recover continue the same stream (sample_posterior draws each chain's normals in
            # one block and saves no state).
            snapshots = replic == 0 ? nothing : plan === nothing ? takes(1, 1, replic) : [s[3] for s in plan.segs] |> cumsum
            # estimated initial states: posterior_sampler_initialization.m draws them with the global stream (the workspace's)
            mc = sample_mcmc(est; as_dynare=true, mode=mode, cov=start_cov, previous=previous, seed=sd, rng=kind, snapshots=snapshots, replicate_dynare_bugs=bugs,
                             init_prev=init_prev, nblocks=init_prev === nothing ? nothing : init_prev.nblck,
                             init_stream=(kind == :octave && !isempty(est.groups.i)) ? dynare_rng(ws) : nothing)
            # Dynare's chains draw from the global stream (re-seeded for each block): what follows the sampler (the sub-sample of draws,
            # the forecast shocks of the posterior stage) continues from the state the last chain ended in
            g = dynare_rng(ws)
            if replic > 0 && kind == :octave && g isa OctaveRNG && !isempty(get(mc.info, :last_seeds, ChainSeeds[]))
                ls = mc.info[:last_seeds][end]
                octave_set_state!(g.u, ls.unifor); octave_set_state!(g.n, ls.normal)
            end
            if replic > 0
                try
                    if load_mh
                        mh_write_load!(est, rec, mc, replic, plan)
                    else
                        mh_write_new!(est, mc, replic, max_nruns; init_prev=init_prev)
                    end
                catch e
                    @warn "estimation: the MH files could not be written" exception = e
                end
            end
        end
        # CutSample.m: the burn-in in the history file (every run that has MH files)
        try
            mh_cut_sample!(est, o["mh_drop"])
        catch e
            @warn "estimation: CutSample could not update the history file" exception = e
        end
    end
    _memtrace("after sampler")
    if mode_run
        # compute_posterior_covariance_matrix.m (the draws of the files after the burn-in; the mode is the best draw of those files), fill_mh_mode.m
        fd = floor(Int, o["mh_drop"] * size(mc.draws, 2)) + 1
        from = (cld(fd, max_nruns) - 1) * max_nruns + 1                       # the first draw of the first file used
        lp, at = findmax(view(mc.log_posterior, :, from:size(mc.draws, 2)))
        xb = mc.draws[at[1], from-1+at[2], :]
        V = _mh_covariance(MCMCResult(mc.draws, mc.log_posterior, mc.acceptance_rate, mc.names, mc.x0, mc.drop, mc.accepted, mc.neval, Dict{Symbol,Any}(:first_kept => fd)))[2]
        _fill_by_name!(oo, "posterior_mode", est, xb); _fill_by_name!(oo, "posterior_std_at_mode", est, haskey(o, "mom") ? fill(NaN, est.n) : sqrt.(diag(V)))
        out = output_folder(m, haskey(o, "mom") ? "method_of_moments" : "Output"); mkpath(out)
        mat_write(joinpath(out, m.name * "_mh_mode.mat"), Dict{String,Any}("xparam1" => reshape(xb, :, 1), "hh" => inv(V), "fval" => lp,
                                                                             "parameter_names" => reshape(copy(est.names), :, 1)))
        return mc, nothing, copy(est.x0)                                    # dynare_estimation_1.m returns here: M_ stays at the initial values
    end
    post = posterior_statistics(est, mc)
    _memtrace("after posterior_statistics")
    brooks = nothing                                                          # of the diagnostics, for their figures
    if smc === nothing
        mhm = marginal_density_mhm(mc; tolerance=_mhm_tolerance(est))
        _optb(ws, "nodiagnostic", false) || (brooks = _posterior_diagnostics!(ws, est, mc).brooks_gelman)
    end
    _memtrace("after diagnostics")
    _store_posterior_statistics!(oo, est, mc, post, mhm; maxbytes=_optf(ws, "MaxNumberOfBytes", 1e8), bugs=_optb(ws, "replicate_dynare_bugs", false))
    MD = oo["MarginalDensity"]
    if smc !== nothing
        haskey(MD, "ModifiedHarmonicMean") && delete!(MD, "ModifiedHarmonicMean")
        smc isa SMCResult ? setfield_md!(MD, smc.method, smc.log_marginal_density) : isempty(keys(MD)) && delete!(oo, "MarginalDensity")
        mu, V = _sampler_mean_variance(smc)                                     # GetPosteriorMeanVariance.m
        oo.posterior.metropolis.mean = _col(mu); oo.posterior.metropolis.Variance = V
        smc isa DIMEResult && _store_dime_mode!(ws, m, est, smc)
    end
    # marginal_density.m / compute_posterior_covariance_matrix.m: without a mode (or with the slice sampler) the posterior mode
    # is the draw with the highest kernel
    # (not for the SMC samplers: Dynare stores no posterior_mode for them)
    if smc === nothing && (!haskey(oo, "posterior_mode") || method == SLICE)
        best = -Inf; xb = nothing
        for j in 1:size(mc.draws, 1), t in 1:size(mc.draws, 2)
            if mc.log_posterior[j, t] > best
                best = mc.log_posterior[j, t]; xb = mc.draws[j, t, :]
            end
        end
        xb === nothing || (_fill_by_name!(oo, "posterior_mode", est, xb); _fill_by_name!(oo, "posterior_std_at_mode", est, fill(NaN, est.n)))
    end
    Base.invokelatest(_gsa_after_sampling!, ws, est, mc, post)
    _memtrace("before posterior stage")
    if smc !== nothing                                                         # GetPosteriorParametersStatistics.m and its figures come before the analyses
        _fig_est!(ws, :mcmc, est; mc=mc, mode=mode)
        _posterior_stage!(ws, m, est, mc, vl)
        return mc, post, Float64[post[nm].mean for nm in est.names]
    end
    _posterior_stage!(ws, m, est, mc, vl)
    _memtrace("after posterior stage")
    _fig_est!(ws, :mcmc, est; mc=mc, mode=mode, brooks=brooks)       # src/plots_hooks.jl
    theta = Float64[post[nm].mean for nm in est.names]
    mc, post, theta
end

"""
`smc_posterior_mode_estimation` (dynare_estimation_1.m): the particle with the highest kernel and the standard deviations of the particles
(compute_posterior_covariance_matrix.m, fill_mh_mode.m), and Dynare's mode file; for `dime_mcmc` over all the iterations of the chains. With `dsmh` and `online`
Dynare looks for Metropolis-Hastings files and stops.
"""
function _smc_mode_only!(oo, m::Model, est::Estimation, smc)
    file, x, lp, V = if smc isa DIMEResult
        (m.name * "_mh_mode.mat", posterior_mode_and_covariance(smc)...)
    elseif smc isa SMCResult && smc.method == HSSMC
        lp, k = findmax(smc.log_posterior)
        ("hssmc_mode.mat", smc.particles[k, :], lp, _sampler_mean_variance(smc)[2])
    else
        throw(EstimationError("smc_posterior_mode_estimation with $(smc.method): Dynare 7.2 stops here: Estimation::load_mh_file: I cannot find any mh-history file in $(m.name)/metropolis!"))
    end
    _fill_by_name!(oo, "posterior_mode", est, x)
    _fill_by_name!(oo, "posterior_std_at_mode", est, sqrt.(diag(V)))
    if smc isa SMCResult
        MD = get(oo, "MarginalDensity", nothing)
        MD isa MStruct || (MD = MStruct(); oo.MarginalDensity = MD)
        MD[smc.method] = smc.log_marginal_density
    end
    _write_sampler_mode(m, est, file, x, V, lp)
end

function _write_sampler_mode(m::Model, est::Estimation, file::AbstractString, x, V, lp)
    out = output_folder(m, "Output"); mkpath(out)
    mat_write(joinpath(out, file), Dict{String,Any}("xparam1" => reshape(copy(x), :, 1), "hh" => octave_exact() ? oinv(V) : inv(V), "fval" => lp,
                                                    "parameter_names" => reshape(copy(est.names), :, 1)))
    nothing
end

"dynare_estimation_1.m for `dime_mcmc`: `oo_.lprob` (trace_plot_dime.m, unless `nodiagnostic`) and the best point of all iterations as the posterior mode."
function _store_dime_mode!(ws, m::Model, est::Estimation, r::DIMEResult)
    oo = ws.oo_
    if !_optb(ws, "nodiagnostic", false)
        oo.lprob = r.lprobs[r.first:end, :]
        _fig_est!(ws, :dime, est; result=r)
    end
    x, lp, V = posterior_mode_and_covariance(r)
    _fill_by_name!(oo, "posterior_mode", est, x)
    _fill_by_name!(oo, "posterior_std_at_mode", est, fill(NaN, est.n))
    _write_sampler_mode(m, est, m.name * "_mh_mode.mat", x, V, lp)
end

"""
What the posterior analyses need and the samplers without Metropolis-Hastings files do not have, looked for before a long run: posterior_analysis.m and
get_posterior_subsample.m know `hssmc` and `dime_mcmc` only (`dsmh` runs here: DYNARE_STOPS, `dsmh-no-subsample`).
"""
function _check_sampler_analyses(ws, est::Estimation)
    method = sampling_method(est)
    method in (DSMH, ONLINE) || return
    method == ONLINE && _online_grid(est.n, _optb(ws, "replicate_dynare_bugs", false))
    _est_flag(get(est.options, "smc_posterior_mode_estimation", false)) &&
        throw(EstimationError("smc_posterior_mode_estimation with $method: Dynare 7.2 stops here: Estimation::load_mh_file: I cannot find any mh-history file in $(est.model.name)/metropolis!"))
    method == DSMH && !_optb(ws, "replicate_dynare_bugs", false) && return
    sd = _unwrap1(get(est.options, "sub_draws", nothing))
    sd isa Real && sd == 0 && return
    flag(k) = _est_flag(get(est.options, k, false))
    flag("moments_varendo") && throw(EstimationError("moments_varendo: Dynare 7.2 stops here: posterior_analysis.m has no branch for posterior_sampling_method=$method"))
    flag("bayesian_irf") && throw(EstimationError("bayesian_irf: Dynare 7.2 stops here: get_posterior_subsample.m has no branch for posterior_sampling_method=$method ('pdraws' undefined)"))
    (_optb(ws, "smoother", false) || !isempty(_fsa(ws)) || _optb(ws, "filtered_vars", false) || Int(get(est.options, "forecast", 0)) > 0) || return
    s = sampler_options(method, get(est.options, "posterior_sampler_options", nothing); warn=false, fields=get(est.options, "posterior_sampler_fields", Pair{String,Any}[]))
    n = method == DSMH ? Int(s["N"] * s["G"]) : Int(s["particles"])
    used = sd isa Real ? Int(sd) : min(Int(_unwrap1(get(est.options, "posterior_max_subsample_draws", 1200))), n)
    used == n || throw(EstimationError("smoother / filtered variables / forecast: Dynare 7.2 stops here: get_posterior_subsample.m has no branch for posterior_sampling_method=$method " *
                                       "('pdraws' undefined), so these work only with sub_draws equal to the number of particles ($n; now $used)"))
    nothing
end

setfield_md!(MD::MStruct, name::AbstractString, v) = (MD[name] = v)
