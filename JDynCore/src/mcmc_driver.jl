# The MCMC driver for all of Dynare's chain samplers (random walk, Student random walk, independent, slice, TaRB): starting points,
# proposal covariances, random numbers per chain, continuation of earlier chains (`load_mh_file`), `mh_tune_jscale`.
# See src/samplers.jl for the sampler iterations and the conventions.

"The generator kind for the chains: the keyword, else the model's setting (`set_rng_kind!`, `dynare(...; particle_rng=)`)."
_mcmc_kind(est::Estimation, rng) = rng === nothing ? get(_MCMC_RNG_KIND, est.model, rng_kind(est.model)) : rng
const _MCMC_RNG_KIND = WeakKeyDict{Any,Symbol}()

"""
    set_mcmc_rng!(m::Model, kind)      kind = :julia (default) or :octave

Which generator the MCMC samplers of `m` draw from. `:octave` seeds them as Dynare does (the DynareRandomStreams seed, chain j with
seed + 1 + ... + j), so chains equal Dynare's draw for draw (src/octave_rng.jl). `set_rng_kind!` sets this together with the particle filters'.
"""
function set_mcmc_rng!(m, kind::Symbol)
    kind in RNG_KINDS || throw(ArgumentError("unknown random generator kind $kind (use :julia or :octave)"))
    _MCMC_RNG_KIND[m] = kind
    m
end

"Dynare's chain seeds: chain j of a run seeded with s is seeded with s + 1 + ... + j."
dynare_chain_seeds(seed::Integer, nblocks::Integer) = Int[seed + div(j * (j + 1), 2) for j in 1:nblocks]

function _chain_sources(kind::Symbol, seed::Integer, nblocks::Int; previous_seeds=nothing, offset::Int=0)
    # saved states are those of one kind of generator: a chain saved with the other kind starts from the seed
    previous_seeds === nothing || all(s -> _is_julia_state(s) == (kind == :julia), previous_seeds) || (previous_seeds = nothing)
    if kind == :octave
        init = OctaveRNG(seed)
        chains = if previous_seeds !== nothing && length(previous_seeds) >= nblocks
            AbstractRNG[rng_from_seeds(previous_seeds[j]) for j in 1:nblocks]
        else
            AbstractRNG[OctaveRNG(s) for s in dynare_chain_seeds(seed + offset, nblocks)]
        end
        return chains, init
    elseif kind == :julia
        chains = if previous_seeds !== nothing && length(previous_seeds) >= nblocks
            AbstractRNG[rng_from_seeds(previous_seeds[j]) for j in 1:nblocks]      # a continued chain goes on from its state, as Dynare's
        else
            AbstractRNG[Random.Xoshiro(seed * 7919 + j + 1_000_003 * offset) for j in 1:nblocks]
        end
        return chains, Random.Xoshiro(seed * 7919 + 999_983 + offset)
    end
    throw(ArgumentError("unknown random generator kind $(repr(kind)) (use :julia or :octave)"))
end

"MCMCResult with sampler information in `info` (see the keys set by `sample_mcmc`)."
function _mc_result(draws, logpo, acc, names, x0, drop, accepted; neval=nothing, info=Dict{Symbol,Any}())
    MCMCResult(draws, logpo, acc, names, x0, drop, accepted, neval, info)
end

"""
Mean and covariance of the kept draws of an earlier run (`compute_mh_covariance_matrix.m`): those after the burn-in its history file records
(`record.KeepedDraws`, in `info[:first_kept]`), whatever `mh_drop` is now.
"""
function _mh_covariance(prev::MCMCResult)
    # compute_mh_covariance_matrix.m: recursive_moments.m over the kept draws, block after block (Dynare's arithmetic, so that the rotated slice's
    # directions, the eigenvectors of this matrix, are Octave's)
    X = kept_draws(prev)
    if haskey(prev.info, :first_kept)
        k = clamp(Int(prev.info[:first_kept]), 1, size(prev.draws, 2))
        X = reduce(vcat, [prev.draws[b, k:end, :] for b in axes(prev.draws, 1)])
    end
    n = size(X, 2)
    m0 = zeros(n); s0 = zeros(n, n)
    for t in 1:size(X, 1)
        x = X[t, :]
        m1 = m0 .+ (x .- m0) ./ t
        qq = m1 * m1'                                 # outer products: one multiplication per element, as Octave's
        s0 = s0 .+ (((x * x' .- qq) .- s0) .+ (t - 1) .* (m0 * m0' .- qq')) ./ t
        m0 = m1
    end
    m0, s0
end

# The bounds the samplers check proposals against when none are given: the prior support (`set_mcmc_prior_bounds`, what the manual says); with
# `replicate_dynare_bugs` Dynare's stale `posterior_sampler_options.bounds`, the prior support intersected with the estimated_params bounds.
function _sampler_default_bounds(est::Estimation, mlb, mub, replicate::Bool)
    differs = any(est.lb .!= mlb) || any(est.ub .!= mub)
    differs && dynare_bug("mcmc-estimated-params-bounds", replicate)
    replicate ? (copy(est.lb), copy(est.ub)) : (copy(mlb), copy(mub))
end

"""
slice_sampler.m after the rotated slice directions with estimated initial states: the initial states are drawn from the smoother
(draw_init_state_from_smoother), or by the rotated slice along the eigenvectors of their prior (draw_init_state_with_rotated_slice). Updates `nev`.
"""
function _rotated_init_draws!(istates, logpost, x, lp, nev, slb, sub, r, rejpost, rej_pen, replicate_bugs)
    if istates.rotated_draws
        x, lp, nev_r = rotated_init_state_draw(istates, logpost, x, slb, sub, r; rejection=rejpost, rejection_penalty=rej_pen)
        nev[istates.index] .= nev_r[istates.index]
        # slice_sampler.m line 359 calls set_init_state(theta, varargin{3:end}) without ys0 (its result is not used): the arguments shift and
        # Octave stops in set_all_parameters.m ("structure has no member 'nvx'")
        dynare_bug("slice-init-state-missing-ys0", replicate_bugs) && throw(EstimationError("structure has no member 'nvx'"))
    else
        x, lp, nev_i = draw_init_state(istates, (false, 5), x, lp, r)
        nev[istates.index[1]] += nev_i
    end
    x, lp
end

"""
The number of threads that run the chains side by side (1: one after the other). Every chain has its own random numbers, so the draws are the same
bit for bit; the condition is that an evaluation of the likelihood leaves nothing behind for the next one (`parallel_objections`), and the
default arithmetic (Octave mode replays Dynare, which runs the chains one after the other). The environment variable `JDYN_PARALLEL=0` keeps
the chains in one thread.
"""
function _chain_threads(est::Estimation, nblocks::Int, replic::Int; say::Bool=false)
    (nblocks < 2 || replic < 1 || octave_exact() || get(ENV, "JDYN_PARALLEL", "1") == "0") && return 1
    Threads.nthreads() < 2 && nblocks * replic < 20_000 && return 1
    why = parallel_objections(est)
    if !isempty(why)
        say && Threads.nthreads() > 1 && @info "The $nblocks chains run one after the other, because the likelihood keeps something between evaluations, and chains side by side would give other draws: $(join(why, "; "))."
        return 1
    end
    if Threads.nthreads() < 2
        Sys.CPU_THREADS > 1 &&
            @info "The $nblocks chains run one after the other, because Julia was started with one thread. Started with `julia -t auto` (or JULIA_NUM_THREADS=auto) they run side by side, with the same draws."
        return 1
    end
    Threads.threadid() == 1 ? min(nblocks, Threads.nthreads()) : 1
end

"""
Run `job(j, worker)` for the chains `j`, spread over `threads` threads; `make(e)` gives a thread's worker for its own copy `e` of the estimation
(the first one keeps `est`). `x_warm`: a point at which each copy is evaluated once before, so that what is filled at the first use is there
when the threads start. When a chain fails, `stop[]` becomes true, at which the jobs beside it end, and the error of the first chain that failed is thrown with its number.
"""
function _parallel_chains(job, est::Estimation, nblocks::Int, threads::Int, make, x_warm::Vector{Float64}, stop::Threads.Atomic{Bool}=Threads.Atomic{Bool}(false))
    workers = Any[make(k == 1 ? est : deepcopy(est)) for k in 1:threads]
    with_logger(NullLogger()) do
        for w in workers; w[2](x_warm); end
    end
    errs = Vector{Any}(nothing, nblocks)
    Threads.@threads :static for k in 1:Threads.nthreads()
        for j in k:threads:nblocks
            k <= threads && !stop[] || break
            try
                job(j, workers[k])
            catch e
                errs[j] = e
                stop[] = true
            end
        end
    end
    for (j, e) in enumerate(errs)
        e === nothing && continue
        e isa InterruptException && throw(e)
        throw(EstimationError("chain $j stopped with an error, and the chains beside it were stopped too: $(e isa EstimationError ? e.msg : sprint(showerror, e))"))
    end
end

"""
`f(e, k)` for the draws `k = 1:n` that do not depend on each other and draw no random numbers, in the threads that `_chain_threads` allows; `e` is
`est` or a thread's own copy of it. An error is that of the first draw that fails.
"""
function _each_draw(@nospecialize(f), est::Estimation, n::Int)
    threads = n >= 50 ? _chain_threads(est, n, 1) : 1
    if threads < 2
        for k in 1:n; f(est, k); end
        return nothing
    end
    f(est, 1)                                              # what is filled at the first use is copied with `est`
    copies = [k == 1 ? est : deepcopy(est) for k in 1:threads]
    err = Vector{Any}(nothing, threads); at = fill(n + 1, threads)
    Threads.@threads :static for q in 1:Threads.nthreads()
        for k in q+1:threads:n
            q <= threads || break
            try
                f(copies[q], k)
            catch e
                err[q] = e; at[q] = k
                break
            end
        end
    end
    q = argmin(at)
    err[q] === nothing || throw(err[q])
    nothing
end

"""
    sample_mcmc(est; method, replic, nblocks, mode, cov, jscale, seed, x0, drop, init_scale_factor, jumping_covariance, previous,
                rng, sampler_options, tune_jscale, tune_guess, sampler_bounds, kernel_bounds, rotation, modes) -> MCMCResult

Dynare's chain samplers (`posterior_sampler.m`): `method` (default the `posterior_sampling_method` option) is
`random_walk_metropolis_hastings` (with `proposal_distribution='rand_multivariate_student'` in `sampler_options`, as the
`posterior_sampler_options` of the estimation command), `independent_metropolis_hastings`, `slice` (plain, `rotated`, multimodal with
`mode` or `mode_files`) or `tailored_random_block_metropolis_hastings`. `rng` is `:julia` or `:octave` (default: the model's
setting): with `:octave` the chains are Dynare's draw for draw. `mode` is a ModeResult (or a vector; `cov` gives the proposal
covariance then), `previous` an MCMCResult whose chains are continued (`load_mh_file`; with `:octave` the stored generator states of
`previous.info[:last_seeds]` are used). `sampler_bounds` / `kernel_bounds` replace the bounds proposals are checked against
(default the prior support; with `replicate_dynare_bugs` Dynare's `est.lb/est.ub`) and the bounds of the posterior kernel (the prior support with `prior_trunc`); with `prior_trunc > 0`
Dynare's bounds come from Octave's inverse CDFs, which differ from JDyn's by up to about 1e-8 (relative), so replays of Dynare's chains
may pass Dynare's. `tune_jscale` is the target acceptance rate of `mh_tune_jscale`.

The slice sampler starts at the mode of the prior, as in Dynare, unless `mode` or `x0` is given or `slice_initialize_with_mode` is set. `cov` (or the inverse Hessian of `mode`) gives
the directions of the rotated slice and, with `mode`, the spread of the starting points of several chains; without it they all start at `mode`.
`as_dynare=true` (`dynare()` and `estimate`): `mode` is the result of the mode search, which the slice sampler uses with `slice_initialize_with_mode` only.
"""
const _SLICE_TRUNC = "\ndynare_estimation_init: slice requires bounded support. Setting options_.prior_trunc=1e-10.\n"
function sample_mcmc(est::Estimation; mode=nothing, replicate_dynare_bugs::Bool=false, kw...)
    _periodic_reporting(est, "chains", replicate_dynare_bugs, _ -> _chain_mode(est, mode)) do
        _sample_mcmc(est; mode=mode, replicate_dynare_bugs=replicate_dynare_bugs, kw...)
    end
end
function _sample_mcmc(est::Estimation; method=nothing, replic=nothing, nblocks=nothing, mode=nothing, cov=nothing, jscale=nothing,
                     seed=0, x0=nothing, drop=nothing, init_scale_factor=nothing, jumping_covariance=nothing, previous=nothing,
                     rng=nothing, sampler_options=nothing, tune_jscale=nothing, tune_guess=nothing, tune_rng=nothing,
                     sampler_bounds=nothing, kernel_bounds=nothing, rotation=nothing, modes=nothing, mode_compute_ran=false, snapshots=nothing,
                     replicate_dynare_bugs::Bool=false, init_prev=nothing, init_stream=nothing, as_dynare::Bool=false)
    o = est.options
    is_bayesian(est.prior) || throw(EstimationError("the sampler needs priors"))
    method = String(method === nothing ? get(o, "posterior_sampling_method", RWMH) : method)
    method in SMC_METHODS && throw(EstimationError("$method is a sequential Monte Carlo sampler: use sample_smc"))
    method in MCMC_METHODS || (JDynCore.sampler_options(method, nothing); throw(EstimationError("unknown posterior_sampling_method $method")))
    spec = sampler_options === nothing ? get(o, "posterior_sampler_options", nothing) : sampler_options
    fields = sampler_options === nothing ? get(o, "posterior_sampler_fields", Pair{String,Any}[]) : Pair{String,Any}[]
    opts = JDynCore.sampler_options(method, spec; fields=fields)
    kind = _mcmc_kind(est, rng)
    replic = Int(replic === nothing ? o["mh_replic"] : replic)
    drop = drop === nothing ? o["mh_drop"] : Float64(drop)
    trunc = o["prior_trunc"]
    if method == SLICE && trunc == 0 && kernel_bounds === nothing          # (the estimation was made for another sampler)
        println(_SLICE_TRUNC)
        trunc = 1e-10
    end
    mlb, mub = kernel_bounds === nothing ? prior_bounds(est.prior, trunc) : (Float64.(kernel_bounds[1]), Float64.(kernel_bounds[2]))
    slb, sub = sampler_bounds === nothing ? _sampler_default_bounds(est, mlb, mub, replicate_dynare_bugs) : (Float64.(sampler_bounds[1]), Float64.(sampler_bounds[2]))
    method == SLICE && (any(isinf, slb) || any(isinf, sub)) && throw(EstimationError("The option \"slice\" is inconsistent with prior_trunc=0."))
    istates = nothing
    if !isempty(est.groups.i)
        # estimate_initial_states_endogenous_prior: check_posterior_sampler_options.m makes draw_init_state_from_smoother the default
        method == SLICE || throw(EstimationError("Init state estimation with endogenous prior is only compatible with slice sampler"))
        # several chains, slice_initialize_with_mode and mh_initialize_from_previous_mcmc start as Dynare's (posterior_sampler_initialization.m: the
        # initial states of each starting point are drawn from the smoother); load_mh_file / mh_recover continue the stored chains; `x0` (JDyn's
        # own starting points, no Dynare counterpart) is taken as given
        istates = InitStates(est, (mlb, mub), (slb, sub); fast_rejection=_est_flag(get(opts, "fast_likelihood_evaluation_for_rejection", false)),
                             replicate_bugs=replicate_dynare_bugs, rotated_draws=_est_flag(get(opts, "draw_init_state_with_rotated_slice", false)) &&
                                                                                !_est_flag(get(opts, "draw_init_state_from_smoother", false)))
        # use_prior_draws: slice_sampler.m keeps a prior draw only inside thetaprior0, whose rows for the initial states are the current values (a
        # zero-width interval, set at the top of the function), so no draw is ever valid and Dynare 7.2 loops for ever (Octave probe of 16 Dec)
        _est_flag(get(opts, "use_prior_draws", false)) &&
            throw(EstimationError("slice: use_prior_draws with estimate_initial_states_endogenous_prior is not supported: Dynare 7.2 never finds a valid prior draw (slice_sampler.m fixes the bounds of the initial states at their current values) and does not finish"))
        if !istates.rotated_draws
            # posterior_sampler_iteration.m: with draw_init_state_from_smoother the objective must be dsge_likelihood (the smoother's arguments are
            # dsge_likelihood's); dsge_conditional_likelihood_1, dsge_var_likelihood, non_linear_dsge_likelihood and occbin.IVF_posterior stop here
            oc = _occ_likelihood_options(est)
            other = _est_flag(get(o, "conditional_likelihood", false)) || dsge_var_active(est) || haskey(o, "nl") ||
                    (oc !== nothing && Bool(oc["likelihood.inversion_filter"]))
            other && throw(EstimationError("draw_init_state_from_smoother:: I cannot determine the input arguments for DsgeSmoother"))
        elseif _est_flag(get(o, "conditional_likelihood", false)) || dsge_var_active(est) || haskey(o, "nl") ||
               (_occ_likelihood_options(est) !== nothing && Bool(occbin_options(est)["likelihood.inversion_filter"]))
            # draw_init_state_with_rotated_slice with another objective function: Dynare 7.2 draws the initial states along the prior of the Kalman
            # filter's state while the chain's posterior is that other function, and still calls draw_init_state_from_smoother (dsge_likelihood and
            # the Kalman smoother) after projected slice steps
            throw(EstimationError("draw_init_state_with_rotated_slice with an objective function other than dsge_likelihood (conditional_likelihood, " *
                                  "dsge_var, order 2, the inversion filter) is not supported"))
        end
    elseif _est_flag(get(opts, "draw_init_state_from_smoother", false)) || _est_flag(get(opts, "draw_init_state_with_rotated_slice", false))
        # without the option, slice_sampler.m still projects every slice step on the initial states: set_init_state.m -> get_init_state.m reads
        # M_.endo_initial_state.values, which only dynare_estimation_init.m creates
        throw(EstimationError("structure has no member 'values' (get_init_state.m: draw_init_state_from_smoother / draw_init_state_with_rotated_slice need estimate_initial_states_endogenous_prior)"))
    end
    logpost_of(e) = x -> try
        Float64(log_posterior(e, x; bounds=(mlb, mub)))
    catch err
        err isa InterruptException && rethrow()
        -Inf
    end
    logpost = logpost_of(est)
    # slice: fast_likelihood_evaluation_for_rejection (rejection_objective_function.m)
    rejpost_of(e) = (method == SLICE && _est_flag(get(opts, "fast_likelihood_evaluation_for_rejection", false))) ? ((x, thr) -> try
        Float64(rejection_log_posterior(e, x, thr; bounds=(mlb, mub)))
    catch err
        err isa InterruptException && rethrow()
        -Inf
    end) : nothing
    rej_pen = Float64(get(opts, "fast_likelihood_evaluation_for_rejection_penalty", 10.0))
    npar = est.n
    nprev_draws = previous === nothing ? 0 : size(previous.draws, 2)
    if previous !== nothing
        nblocks = size(previous.draws, 1)
        replic == 0 && return previous
    end
    nblocks = Int(nblocks === nothing ? o["mh_nblck"] : nblocks)
    # random sources
    pseeds = previous === nothing ? nothing : get(previous.info, :last_seeds, nothing)
    # mh_initialize_from_previous_mcmc (`init_prev`, from _previous_mcmc_init): record.InitialSeeds = record0.LastSeeds
    init_prev === nothing || (pseeds = init_prev.seeds)
    chain_rng, init_rng = _chain_sources(kind, Int(seed), nblocks; previous_seeds=pseeds, offset=nprev_draws)
    initial_seeds = ChainSeeds[seeds_of(r) for r in chain_rng]
    # jscale (set_prior.m), scale_file, mh_tune_jscale
    js, base = JDynCore.jscale(est, jscale)
    if method in (RWMH, TARB) && haskey(opts, "scale_file")
        sc = _scale_file(est, String(opts["scale_file"]))
        js = fill(sc, npar); base = sc
    end
    # proposal covariance
    xmode = mode isa ModeResult ? Float64.(mode.x) : mode === nothing ? Float64.(est.x0) : Float64.(mode)
    inv_h = cov !== nothing ? Matrix{Float64}(cov) : (mode isa ModeResult && mode.inv_hessian !== nothing ? Matrix{Float64}(mode.inv_hessian) : nothing)
    jcov = jumping_covariance === nothing ? String(get(o, "mcmc_jumping_covariance", "hessian")) : String(jumping_covariance)
    use_mh_cov = _est_flag(get(opts, "use_mh_covariance_matrix", 0))
    # options_.use_mh_covariance_matrix (posterior_sampler_initialization.m): the estimation option sets it, a MATLAB line may. Without it
    # the proposal of the earlier chain is restored whatever the sampler's field says; with it and without the field, RWMH and IMH take
    # the covariance of this run's mode
    use_mh_top = _has_key(spec, "use_mh_covariance_matrix") ? use_mh_cov : get(o, "use_mh_covariance_matrix_line", false)
    function mode_covariance()
        cov !== nothing && return Matrix{Float64}(cov)
        (inv_h === nothing && jcov == "hessian") && throw(EstimationError("check_posterior_sampler_options:: I cannot start the MCMC because the Hessian of the posterior kernel at the mode was not computed or there is no previous MCMC to load"))
        set_mcmc_jumping_covariance(inv_h, npar, jcov, est; replicate_dynare_bugs=replicate_dynare_bugs)
    end
    V = nothing
    prior_start = false
    V1 = nothing; WR = nothing
    at_mode = false                                                # slice, several chains: a mode without a covariance matrix
    modes_list = nothing
    if method == SLICE
        if opts["mode_files"] !== nothing
            modes_list = _load_slice_modes(est, String(opts["mode_files"]))
            opts["rotated"] = 1.0; opts["WR"] = nothing
        elseif modes !== nothing
            modes_list = [Float64.(m) for m in modes]
        elseif opts["mode"] !== nothing && !isempty(opts["mode"])
            modes_list = opts["mode"]
        end
        multimodal = modes_list !== nothing
        if istates !== nothing && multimodal && istates.rotated_draws && replicate_dynare_bugs
            # slice_sampler.m draws the states with rotated_slice_sampler and keeps sampler_options.mode, so the directions are those between the
            # modes and not the states' own: Octave stops (DYNARE_STOPS, `slice-modes-rotated-initial-states`). Here the call for the states gets no modes
            throw(EstimationError("slice: draw_init_state_with_rotated_slice with modes is refused: Dynare 7.2 moves along the differences between the modes there and stops"))
        end
        multimodal && (opts["rotated"] = 1.0)
        at_mode = !as_dynare && mode !== nothing
        flagged = _est_flag(opts["slice_initialize_with_mode"]) && previous === nothing
        given = !as_dynare && previous === nothing                 # a mode or a covariance matrix that the caller passes is used
        with_mode = flagged || (given && mode !== nothing)
        if with_mode && mode === nothing && cov === nothing
            throw(EstimationError("check_posterior_sampler_options:: The option \"slice_initialize_with_mode\" is inconsistent with mode_compute=0 or empty mode_file."))
        end
        if !with_mode && previous === nothing
            prior_start = true
            xmode = prior_mode(est.prior)
            k = isnan.(xmode); xmode[k] = est.prior.p1[k]
            outb = (xmode .< slb) .| (xmode .> sub)
            xmode[outb] = est.prior.p1[outb]
        end
        if previous !== nothing && use_mh_cov
            V = _mh_covariance(previous)[2]
        elseif flagged || (with_mode && (cov !== nothing || inv_h !== nothing || jcov != "hessian"))
            V = mode_covariance()
        elseif given && cov !== nothing && !multimodal
            V = Matrix{Float64}(cov)
        elseif multimodal
            var = est.prior.p2 .^ 2
            var[isinf.(var)] .= 1.0
            V = Matrix(Diagonal(var))
        end
        if _est_flag(opts["rotated"]) && !multimodal
            if rotation !== nothing
                V1 = Matrix{Float64}(rotation[1]); WR = rotation[2] === nothing ? nothing : Float64.(rotation[2])
            elseif V === nothing
                throw(EstimationError("check_posterior_sampler_options:: Rotated slice cannot start: there is no previous MCMC to load (with use_mh_covariance_matrix) or the Hessian at the mode is not computed (use slice_initialize_with_mode)"))
            else
                # Octave's eig of a symmetric matrix is LAPACK dsyev (upper triangle): the eigenvector signs are dsyev's (eigen(Symmetric) uses dsyevr).
                # Octave mode: check_posterior_sampler_options.m's eig(invhess) as Octave runs it (reference dsyev for an exactly symmetric matrix,
                # dgeevx otherwise)
                if octave_exact()
                    wc, Vc = _aim_eig(Matrix{Float64}(V); vectors=true)
                    (all(iszero, imag.(wc)) && all(iszero, imag.(Vc))) ||
                        throw(EstimationError("rotated slice: the covariance matrix has complex eigenvalues"))
                    w, V1 = real.(wc), real.(Vc)
                else
                    w, V1 = LinearAlgebra.LAPACK.syev!('V', 'U', Matrix{Float64}((V .+ V') ./ 2))
                end
                WR = 3 .* sqrt.(w)
            end
        end
        given && cov !== nothing && !_est_flag(opts["rotated"]) && !(with_mode && Int(nblocks) > 1) &&
            @warn "slice: the covariance matrix has no effect on this run. The slice sampler uses it for its directions with sampler_options = \"'rotated',1\", and for the starting points of several chains around a mode"
        (!with_mode && previous === nothing && !multimodal) && (V = nothing)        # (it gave the directions; the chains start at the prior's mode or at draws from it)
    elseif previous !== nothing && use_mh_cov && (use_mh_top || !(method in (RWMH, IMH)))
        V = _mh_covariance(previous)[2]
    elseif previous === nothing || (method in (RWMH, IMH) && use_mh_top)
        V = mode_covariance()
    end
    d = nothing
    if method == IMH && previous !== nothing && mode === nothing && haskey(previous.info, :proposal_center)
        xmode = Float64.(previous.info[:proposal_center])
    end
    if previous !== nothing && method in (RWMH, IMH) && !use_mh_top
        haskey(previous.info, :proposal_chol) || throw(EstimationError("load_mh_file: the stored chains carry no proposal density"))
        d = Matrix{Float64}(previous.info[:proposal_chol])
        js = Float64.(previous.info[:jscale_vector]); base = Float64(previous.info[:jscale])
    elseif V !== nothing
        d = octave_exact() ? ochol(Matrix{Float64}(V)) : Matrix(cholesky(Symmetric(V)).U)       # d = chol(vv)
    end
    # mh_tune_jscale (dynare_estimation_1.m: before the sampler; always with the default normal rwmh proposal and the global streams)
    target = tune_jscale === nothing ? _tune_target(o) : tune_jscale
    if target !== nothing && target !== false
        if method != RWMH
            @warn "mh_tune_jscale is only available with Random Walk Metropolis Hastings!"
        else
            # calibrate_mh_scale_parameter.m goes by options_.posterior_sampler_options.rwmh, which only a MATLAB line changes, not the
            # proposal_distribution of posterior_sampler_options=(...) (registered bug tune-jscale-student)
            any(==("proposal_distribution" => "rand_multivariate_student"), fields) &&
                throw(EstimationError("estimation: mh_tune_jscale with options_.posterior_sampler_options.rwmh.proposal_distribution=" *
                                      "'rand_multivariate_student': Dynare 7.2 stops there (calibrate_mh_scale_parameter.m compares the two names " *
                                      "with ==): nonconformant arguments (op1 is 1x25, op2 is 1x24)"))
            get(opts, "proposal_distribution", "") == "rand_multivariate_student" &&
                @warn "mh_tune_jscale tunes the scale with the Gaussian proposal, as in Dynare 7.2, although the chains use the Student proposal of posterior_sampler_options"
            V0 = mode_covariance()
            tr = tune_rng === nothing ? (kind == :octave ? OctaveRNG(Int(seed)) : Random.Xoshiro(Int(seed) + 17)) : tune_rng
            guess = tune_guess === nothing ? get(o, "mh_tune_guess", nothing) : tune_guess
            tuned = tune_mh_jscale(logpost, V0, xmode, mlb, mub; target=Float64(target), guess=guess, r=tr, _tune_options(o)...)
            js = fill(tuned, npar); base = tuned
            @info "mh_jscale has been set equal to $tuned"
        end
    end
    W1 = method == SLICE ? Float64(opts["initial_step_size"]) .* (sub .- slb) : nothing
    # starting points
    starts = zeros(nblocks, npar); lp0 = zeros(nblocks)
    if previous !== nothing
        starts = Matrix{Float64}(previous.draws[:, end, :]); lp0 = Float64.(previous.log_posterior[:, end])
    elseif x0 !== nothing
        X0 = reshape(Float64.(x0), nblocks, npar)
        for j in 1:nblocks
            starts[j, :] = X0[j, :]; lp0[j] = logpost(X0[j, :])
            isfinite(lp0[j]) || throw(EstimationError("chain $j: the log posterior is not finite at the starting point"))
        end
    elseif nblocks == 1 && init_prev === nothing
        (all(xmode .>= mlb) && all(xmode .<= mub)) ||
            throw(EstimationError("Initialization failed: the $(prior_start ? "prior" : "posterior") mode lies outside the prior bounds"))
        if istates !== nothing
            # posterior_sampler_initialization.m, one chain: draw_init_state_from_smoother(init=true) with Dynare's global stream
            xmode = draw_init_state(istates, true, xmode, NaN, init_stream === nothing ? init_rng : init_stream)[1]
            (all(xmode .>= mlb) && all(xmode .<= mub)) || throw(EstimationError("Initialization failed: the prior mode lies outside the prior bounds"))
        end
        starts[1, :] = xmode; lp0[1] = logpost(xmode)
    else
        factor = init_scale_factor === nothing ? o["mh_init_scale_factor"] : Float64(init_scale_factor)
        # options_.mh_init_scale (deprecated): the scale itself, instead of mh_init_scale_factor*mh_jscale
        fixed = init_scale_factor === nothing ? _init_scale(o) : NaN
        kind == :octave && (NL_ACTIVE_STREAM[] = init_rng)         # the starting points and their likelihood evaluations share Dynare's global stream
        # posterior_sampler_initialization.m: starting points drawn from the prior with OccBin's likelihood switch off
        # options_.occbin.likelihood.brute_force_extra_regime_guess for the evaluations of the starting points (a local copy of options_)
        occ_o = occbin_options(est)
        brute0 = occ_o === nothing ? nothing : occ_o["likelihood.brute_force_extra_regime_guess"]
        (d === nothing && occ_o !== nothing) && (occ_o["likelihood.brute_force_extra_regime_guess"] = false)
        try
        for j in 1:nblocks
            valid = false; init_iter = 0; trial = 1
            while !valid && trial <= 10
                cand = d === nothing && method == SLICE && at_mode ? copy(xmode) : d === nothing ? (kind == :octave ? prior_draw_dynare : prior_draw)(est.prior, mlb, mub, init_rng) :
                       rand_multivariate_normal(init_rng, xmode, isnan(fixed) ? (d .* factor) .* base : d .* fixed)     # d*mh_init_scale_factor*mh_jscale, left to right
                if all(cand .>= mlb) && all(cand .<= mub)
                    # estimated initial states: draw_init_state_from_smoother(init=true) on the candidate, from Dynare's global stream
                    # (case 1 of posterior_sampler_initialization.m reseeds the global stream first: init_rng)
                    istates === nothing || (cand = draw_init_state(istates, true, cand, NaN, init_rng)[1])
                    if init_prev !== nothing           # ix2(j,new_estimated_parameters) = candidate(new_estimated_parameters)
                        full = Float64.(init_prev.ix2[j, :])
                        full[init_prev.new] = cand[init_prev.new]
                        cand = full
                    end
                    lp = logpost(cand)
                    if isfinite(lp)
                        starts[j, :] = cand; lp0[j] = lp; valid = true
                    end
                end
                init_iter += 1
                if !valid && init_iter > 100
                    isnan(fixed) ? (factor *= 0.9) : (fixed = .9 * fixed)
                    trial += 1
                end
            end
            valid || throw(EstimationError("I'm unable to find a starting value for block $j."))
        end
        finally
            brute0 === nothing || (occ_o["likelihood.brute_force_extra_regime_guess"] = brute0)
            NL_ACTIVE_STREAM[] = nothing                       # also when a starting point stops the run: the next model's filter would draw from it
        end
    end
    student = get(opts, "proposal_distribution", "") == "rand_multivariate_student"
    if method == IMH && student && !haskey(opts, "student_degrees_of_freedom")
        throw(EstimationError("independent_metropolis_hastings with rand_multivariate_student: set student_degrees_of_freedom (Dynare 7.2 has no default for this sampler and stops)"))
    end
    dof = get(opts, "student_degrees_of_freedom", nothing)
    chol_prop = d === nothing ? nothing : d * Diagonal(js)
    draws = zeros(nblocks, replic, npar); logpo = zeros(nblocks, replic); acc = zeros(nblocks, replic); neval = zeros(nblocks, replic)
    prior_flags = fill(_est_flag(get(opts, "use_prior_draws", false)), nblocks)
    # `snapshots`: draw counts (of this call) at which the generator states of every chain are kept (the files of Dynare's sampler
    # each hold the states at their end: src/mh_session.jl); a vector for all chains or one vector per chain
    snaps = snapshots === nothing ? nothing : (eltype(snapshots) <: Integer ? [Int.(snapshots) for _ in 1:nblocks] : [Int.(s) for s in snapshots])
    snapshot_states = snaps === nothing ? nothing : [ChainSeeds[] for _ in 1:nblocks]
    # (single assignments: run_chain captures them)
    maximize_with = method == SLICE && _est_flag(opts["maximize"]) ? Int(opts["mode_compute"]) : 0
    maximize_with in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 101) ||
        throw(EstimationError("slice: maximize with mode_compute=$maximize_with is not supported (supported: 1, 2, 3, 4, 5, 7, 8, 9, 10, 101)"))
    istates !== nothing && maximize_with == 5 &&
        throw(EstimationError("slice: maximize with mode_compute=5 (its default) and estimated initial states is not supported: give 'mode_compute',4 among the posterior_sampler_options"))
    maximize_bounds = if maximize_with != 0 && _est_flag(opts["maximize_using_mh_bounds"])
        # check_posterior_sampler_options.m: the search stays near the range of the stored draws
        previous === nothing && throw(EstimationError("check_posterior_sampler_options:: the maximize_using_mh_bounds requires the load_mh_file option."))
        let lo = vec(minimum(previous.draws; dims=(1, 2))), hi = vec(maximum(previous.draws; dims=(1, 2)))
            (max.(min.(lo .* 0.99, lo .- 1e-6), 0.5 .* (lo .+ slb)), min.(max.(hi .* 1.01, hi .+ 1e-6), 0.5 .* (hi .+ sub)))
        end
    else
        (slb, sub)
    end
    stop = Threads.Atomic{Bool}(false)                         # a chain beside this one has failed (`_parallel_chains`)
    function run_chain(j, est, logpost, rejpost, istates)
        # nothing of a chain may be shared with the enclosing function: chains can run in several threads
        local r, x, lp, pdraw, a, ne, Vm, nev, nev2, nfe, center, par, lpp, ratio, qo, qn
        r = chain_rng[j]
        x = copy(starts[j, :]); lp = lp0[j]
        # Dynare's draws (prior_draw.m: gamrnd/betarnd through randg, replayed from a recording) on Octave's stream
        pdraw = () -> (kind == :octave ? prior_draw_dynare : prior_draw)(est.prior, mlb, mub, r)
        for t in 1:replic
            stop[] && return nothing
            a = 1.0; ne = 1.0
            if maximize_with != 0
                x, lp = slice_maximize(est, x, maximize_bounds[1], maximize_bounds[2], (mlb, mub), maximize_with, r)
            elseif method == SLICE
                if _est_flag(opts["rotated"])
                    if modes_list !== nothing
                        Vm = multimodal_directions(x, modes_list, r)
                        x, lp, nev = rotated_slice_iteration(logpost, x, slb, sub, Vm, nothing, r; rejection=rejpost, rejection_penalty=rej_pen, init_states=istates)
                        istates === nothing || ((x, lp) = _rotated_init_draws!(istates, logpost, x, lp, nev, slb, sub, r, rejpost, rej_pen, replicate_dynare_bugs))
                        x, lp, nev2, prior_flags[j] = slice_iteration(logpost, x, slb, sub, W1, r, pdraw, prior_flags[j], lp; init_states=istates,
                                                                      replicate_bugs=replicate_dynare_bugs, rejection=rejpost, rejection_penalty=rej_pen)
                        ne = sum(nev) + sum(nev2)
                    else
                        x, lp, nev = rotated_slice_iteration(logpost, x, slb, sub, V1, WR, r; rejection=rejpost, rejection_penalty=rej_pen, init_states=istates)
                        istates === nothing || ((x, lp) = _rotated_init_draws!(istates, logpost, x, lp, nev, slb, sub, r, rejpost, rej_pen, replicate_dynare_bugs))
                        ne = sum(nev)
                    end
                else
                    x, lp, nev, prior_flags[j] = slice_iteration(logpost, x, slb, sub, W1, r, pdraw, prior_flags[j], lp; init_states=istates,
                                                                 replicate_bugs=replicate_dynare_bugs, rejection=rejpost, rejection_penalty=rej_pen)
                    ne = sum(nev)
                end
                a = 1.0
            elseif method == TARB
                x, lp, a, nfe = tarb_iteration(est, x, lp, slb, sub, mlb, mub, js, opts, r)
                ne = Float64(nfe)
            else
                center = method == RWMH ? x : xmode
                par = student ? rand_multivariate_student(r, center, chol_prop, dof) : rand_multivariate_normal(r, center, chol_prop)
                lpp = (all(par .> slb) && all(par .< sub)) ? logpost(par) : -Inf
                ratio = if method == RWMH
                    lpp - lp
                else
                    qo, qn = student ? (multivariate_student_pdf(x, xmode, chol_prop, dof), multivariate_student_pdf(par, xmode, chol_prop, dof)) :
                                       (multivariate_normal_pdf(x, xmode, chol_prop, npar), multivariate_normal_pdf(par, xmode, chol_prop, npar))
                    lpp - lp + log(qo) - log(qn)
                end
                if lpp > -Inf && log(rand(r)) < ratio
                    x = par; lp = lpp; a = 1.0
                else
                    a = 0.0
                end
            end
            draws[j, t, :] = x; logpo[j, t] = lp; acc[j, t] = a; neval[j, t] = ne
            snapshot_states === nothing || t in snaps[j] || continue
            snapshot_states === nothing || push!(snapshot_states[j], seeds_of(r))
        end
    end
    threads = _chain_threads(est, nblocks, replic; say=true)
    if threads > 1
        states_of(e) = istates === nothing || e === est ? istates : InitStates(e, (mlb, mub), (slb, sub); fast_rejection=istates.fast_rejection, replicate_bugs=istates.replicate_bugs,
                                                                               rotated_draws=istates.rotated_draws)
        _parallel_chains((j, w) -> run_chain(j, w...), est, nblocks, threads, e -> (e, logpost_of(e), rejpost_of(e), states_of(e)), starts[1, :], stop)
    else
        try
            for j in 1:nblocks
                # Dynare's chains draw from the global stream, which a likelihood evaluation also uses (nonlinear_filter_initialization=2 simulates
                # the initial state distribution from it): the evaluations inside the chain use the chain's generator
                kind == :octave && (NL_ACTIVE_STREAM[] = chain_rng[j])
                run_chain(j, est, logpost, rejpost_of(est), istates)
            end
        finally
            NL_ACTIVE_STREAM[] = nothing
        end
    end
    info = Dict{Symbol,Any}(:method => method, :jscale => base, :jscale_vector => Float64.(js), :sampler_options => opts,
                            :feval => vec(sum(neval; dims=2)) ./ max(replic, 1), :new_draws => replic,
                            :initial_logpost => lp0, :kind => kind)
    d === nothing || (info[:proposal_chol] = d)
    method == IMH && (info[:proposal_center] = xmode)
    V1 === nothing || (info[:rotation] = V1)
    WR === nothing || (info[:rotation_widths] = WR)
    info[:last_seeds] = ChainSeeds[seeds_of(r) for r in chain_rng]
    info[:initial_seeds] = initial_seeds
    snapshot_states === nothing || (info[:snapshots] = snapshot_states)
    X0 = starts
    if previous !== nothing
        draws = cat(previous.draws, draws; dims=2)
        logpo = hcat(previous.log_posterior, logpo)
        acc = hcat(Float64.(previous.accepted), acc)
        neval = hcat(previous.neval === nothing ? ones(size(previous.log_posterior)) : previous.neval, neval)
        X0 = previous.x0
        haskey(previous.info, :proposal_chol) && !haskey(info, :proposal_chol) && (info[:proposal_chol] = previous.info[:proposal_chol])
    end
    nnew = replic
    rate = vec(sum(acc[:, end-nnew+1:end]; dims=2)) ./ max(nnew, 1)
    _mc_result(draws, logpo, rate, est.names, X0, drop, acc .> 0; neval=neval, info=info)
end

"options_.mh_tune_jscale.{maxiter, stepsize, rho, c1, c2, c3} (MATLAB lines only: the statement has no such options)."
_tune_options(o) = (; (k => (v = _unwrap1(o["mh_tune_jscale." * String(k)]); k in (:maxiter, :stepsize) ? Int(v) : Float64(v))
                      for k in (:maxiter, :stepsize, :rho, :c1, :c2, :c3) if haskey(o, "mh_tune_jscale." * String(k)))...)

"Tuning target of `mh_tune_jscale` from the estimation options (`nothing`: off)."
function _tune_target(o)
    v = get(o, "mh_tune_jscale", nothing)
    (v === nothing || v === false) && return nothing
    v === true ? 0.33 : Float64(v)
end

function _scale_file(est::Estimation, name::String)
    for b in (isabspath(name) ? [""] : [est.model.mod_dir, pwd()]), ext in ("", ".mat")
        p = isempty(b) ? name * ext : joinpath(b, name * ext)
        if isfile(p)
            d = mat_read(p)
            haskey(d, "Scale") || throw(EstimationError("scale_file $p: no variable Scale"))
            return Float64(only(d["Scale"]))
        end
    end
    throw(EstimationError("initial_estimation_checks:: The specified scale_file does not exist."))
end

function _load_slice_modes(est::Estimation, name::String)
    p = resolve_mat_file(est.model, name)
    d = mat_read(p)
    haskey(d, "xparams") || throw(EstimationError("mode_files $name: no variable xparams"))
    xp = Matrix{Float64}(d["xparams"])
    size(xp, 2) < 2 && throw(EstimationError("check_posterior_sampler_options:: Variable xparams loaded in file <$name> has size [$(size(xp, 1))x$(size(xp, 2))]: it must contain at least two columns, to allow multi-modal sampling."))
    [xp[:, j] for j in 1:size(xp, 2)]
end
