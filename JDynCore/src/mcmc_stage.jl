# The sampling stage of `estimation` (dynare_estimation_1.m, from the mode file / mode search to the posterior statistics) for the
# samplers of src/samplers.jl, src/smc.jl and src/mcmc_driver.jl, with Dynare's `mode_file`, `load_mh_file` and the MH files on disk.
# Hooks are called from results_estimation.jl.

"The workspace's seed (`options_.DynareRandomStreams.seed`) after syncing its stream."
function _ws_seed(ws)
    dynare_rng(ws)
    _streams(ws.model).seed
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
    meth = sampling_method(est)
    meth in SMC_METHODS && return true
    meth == SLICE || return false
    !_est_flag(get(_kv_dict(_estopt(est, "posterior_sampler_options", nothing)), "slice_initialize_with_mode", 0))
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
    local mc, smc
    smc = nothing
    if method in SMC_METHODS
        smc = sample_smc(est; seed=sd)
        mc = as_mcmc(smc)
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
            sampler = (prev, n, bounds) -> sample_mcmc(est; mode=mode, previous=prev, replic=n, seed=sd, rng=kind, snapshots=bounds, replicate_dynare_bugs=bugs)
            fs = mh_run_recover!(est, rec, plan, sampler)
            mc = mh_chains_from_files(est, rec)
            g = dynare_rng(ws)
            kind == :octave && g isa OctaveRNG && fs !== nothing && (octave_set_state!(g.u, fs.unifor); octave_set_state!(g.n, fs.normal))
        else
            if load_mh
                previous, rec = load_previous_mcmc(est)
            end
            jcov = String(get(o, "mcmc_jumping_covariance", "hessian"))
            spec = _kv_dict(_estopt(est, "posterior_sampler_options", nothing))
            plain = method == RWMH && kind == :julia && previous === nothing && jcov == "hessian" && mode isa ModeResult &&
                    mode.inv_hessian !== nothing && _tune_target(o) === nothing && get(spec, "proposal_distribution", "rand_multivariate_normal") == "rand_multivariate_normal" &&
                    !_est_flag(get(spec, "use_mh_covariance_matrix", 0)) && !haskey(spec, "scale_file")
            plan = nothing
            if load_mh && replic > 0
                plan = mh_prepare_load!(est, rec, replic, rec.nblck, max_nruns, method)
            end
            if plain          # the default sampler with Julia's generators: JDyn's original chains (sample_posterior)
                mc = sample_posterior(est; mode=mode, seed=seed, replicate_dynare_bugs=bugs)
                js, base = JDynCore.jscale(est)
                mc.info[:method] = RWMH; mc.info[:jscale_vector] = js; mc.info[:jscale] = base
                mc.info[:proposal_chol] = Matrix(cholesky(Symmetric(Matrix{Float64}(mode.inv_hessian))).U)
            else
                snapshots = replic == 0 ? nothing : plan === nothing ? takes(1, 1, replic) : [s[3] for s in plan.segs] |> cumsum
                mc = sample_mcmc(est; mode=mode, previous=previous, seed=sd, rng=kind, snapshots=snapshots, replicate_dynare_bugs=bugs)
                # Dynare's chains draw from the global stream (re-seeded for each block): what follows the sampler (the sub-sample of draws,
                # the forecast shocks of the posterior stage) continues from the state the last chain ended in
                g = dynare_rng(ws)
                if kind == :octave && g isa OctaveRNG && !isempty(get(mc.info, :last_seeds, ChainSeeds[]))
                    ls = mc.info[:last_seeds][end]
                    octave_set_state!(g.u, ls.unifor); octave_set_state!(g.n, ls.normal)
                end
            end
            if replic > 0
                try
                    if load_mh
                        mh_write_load!(est, rec, mc, replic, plan)
                    else
                        mh_write_new!(est, mc, replic, max_nruns)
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
    post = posterior_statistics(est, mc)
    _memtrace("after posterior_statistics")
    if smc === nothing
        mhm = marginal_density_mhm(mc)
        _optb(ws, "nodiagnostic", false) || _posterior_diagnostics!(ws, est, mc)
    end
    _memtrace("after diagnostics")
    _store_posterior_statistics!(oo, est, mc, post, mhm; maxbytes=_optf(ws, "MaxNumberOfBytes", 1e8), bugs=_optb(ws, "replicate_dynare_bugs", false))
    MD = oo["MarginalDensity"]
    if smc !== nothing
        haskey(MD, "ModifiedHarmonicMean") && delete!(MD, "ModifiedHarmonicMean")
        setfield_md!(MD, smc.method, smc.log_marginal_density)
    end
    # marginal_density.m / compute_posterior_covariance_matrix.m: without a mode (or with the slice sampler) the posterior mode
    # is the draw with the highest kernel
    if !haskey(oo, "posterior_mode") || method == SLICE
        best = -Inf; xb = nothing
        for j in 1:size(mc.draws, 1), t in 1:size(mc.draws, 2)
            if mc.log_posterior[j, t] > best
                best = mc.log_posterior[j, t]; xb = mc.draws[j, t, :]
            end
        end
        xb === nothing || (_fill_by_name!(oo, "posterior_mode", est, xb); _fill_by_name!(oo, "posterior_std_at_mode", est, fill(NaN, est.n)))
    end
    _memtrace("before posterior stage")
    _posterior_stage!(ws, m, est, mc, vl)
    _memtrace("after posterior stage")
    _fig_est!(ws, :mcmc, est; mc=mc, mode=mode)       # src/plots_hooks.jl
    theta = Float64[post[nm].mean for nm in est.names]
    mc, post, theta
end

setfield_md!(MD::MStruct, name::AbstractString, v) = (MD[name] = v)
