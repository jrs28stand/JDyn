# Estimation settings that JDyn used to refuse (docs/OPTIONS_ESTIMATION.md): the statement's options and the `options_.x = ...` lines, against Dynare 7.2
# under Octave 8.4. test/ref_options/<case> holds the .mod file and its data (from pydyn's tests/data), octave.json the numbers
# (long arrays: every `every`-th element in column order).
using Test, Logging, LinearAlgebra
import JDyn, JSON
const OJC = JDyn.JDynCore
const OREF = joinpath(@__DIR__, "ref_options")
const OCT = JSON.parsefile(joinpath(OREF, "octave.json"); dicttype=Dict{String,Any})

"Run the .mod files `mods` of test/ref_options/<folder> in a fresh folder in Octave mode with Dynare's bugs; the last workspace."
function orun(folder, mods...; edit=String[] => String[], exact=true)
    d = mktempdir()
    for f in readdir(joinpath(OREF, folder); join=true)
        cp(f, joinpath(d, basename(f)))
    end
    local ws
    prev = OJC.set_octave_exact!(exact)
    try
        for mod in mods
            p = joinpath(d, mod * ".mod")
            if edit isa Pair{String,String} || edit isa AbstractVector
                src = read(p, String)
                for (a, b) in (edit isa Pair ? [edit] : edit)
                    @assert occursin(a, src)
                    src = replace(src, a => b)
                end
                write(p, src)
            end
            ws = with_logger(NullLogger()) do
                exact ? JDyn.dynare(p; output="second", random=:octave, mcmc_rng=:octave, replicate_dynare_bugs=true) : JDyn.dynare(p; output="second")
            end
        end
    finally
        OJC.set_octave_exact!(prev)
    end
    ws
end
function ofield(oo, path)
    v = oo
    for part in split(path, '.')
        mt = match(r"^(\w+)\{(\d+)\}$", part)
        v = mt === nothing ? v[String(part)] : v[String(mt.captures[1])].items[parse(Int, mt.captures[2])]
    end
    v isa Number ? [Float64(v)] : Float64.(vec(collect(v)))
end
"The largest difference from Octave's numbers over the fields of `case`, relative to each field's largest value, and the field."
function oworst(oo, case; skip=())
    worst, at = 0.0, ""
    for (path, want) in OCT[case]
        any(s -> startswith(path, s), skip) && continue
        data = want isa AbstractDict ? want["data"] : want isa AbstractVector ? want : [want]
        r = Float64[x === nothing ? NaN : x for x in data]
        j = try ofield(oo, path) catch; return (Inf, path * " (missing)") end
        want isa AbstractDict && haskey(want, "every") && (j = j[1:Int(want["every"]):end])
        length(j) == length(r) || return (Inf, "$path (size)")
        isfinite.(j) == isfinite.(r) || return (Inf, "$path (NaN or Inf)")           # octave.json writes both as null
        k = isfinite.(r)
        any(k) || continue
        d = maximum(abs.(j[k] .- r[k])) / max(maximum(abs.(r[k])), 1e-300)
        d > worst && ((worst, at) = (d, path))
    end
    (worst, at)
end
oerr(f) = try f(); "" catch e; sprint(showerror, e) end

# (case, folder, .mod files, tolerance); 0: every number equal to Octave's
const OCASES = [
    ("n_priormode", "n_priormode", ("n_priormode",), 0.0),       # options_.initialize_estimated_parameters_with_the_prior_mode
    ("n_hmtol", "n_hmtol", ("n_hmtol",), 0.0),                   # options_.marginal_data_density.harmonic_mean.tolerance
    ("n_simpsa", "n_simpsa", ("n_simpsa",), 0.0),                # options_.simpsa.*, options_.cmaes.LogModulo
    ("n_cl2", "n_cl2", ("n_cl2",), 0.0),                         # options_.conditional_likelihood.order = 2
    ("n_noeff", "n_noeff", ("n_noeff",), 0.0),                   # fields without effect, updated_covariance
    ("mc", "mc", ("ma", "mb", "mc"), 0.0),                       # model_comparison
    ("hesspen", "hesspen", ("hesspen",), 0.0),                   # use_penalized_objective_for_hessian: the Hessian's steps leave the prior's support
    ("hessnopen", "hessnopen", ("hessnopen",), 0.0),
    ("initscale", "initscale", ("initscale",), 0.0),             # mh_init_scale
    ("condnr", "condnr", ("condnr",), 0.0),                      # mode_compute=5 with conditional_likelihood (no contributions of the periods)
    ("dsline", "dsline", ("dsline",), 0.0),                      # options_.dataset.first_obs, .nobs after the data command
    ("calline", "calline", ("calline",), 0.0),                   # options_.use_calibration_initialization
    ("resline", "resline", ("resline",), 0.0),                   # options_.endogenous_prior_restrictions.irf
    ("six", "six", ("six",), 0.0),                               # mode_compute=6 from the Hessian of the optimiser before it
    ("sixfile", "sixfile", ("sixfile",), 0.0),                   # ... and from the Hessian of a mode file
    ("part_sisplain", "part_sisplain", ("part_sisplain",), 0.0),
    ("part_sisstrat", "part_sisstrat", ("part_sisstrat",), 0.0), # options_.particle.resampling.method.*
    ("part_sisgen", "part_sisgen", ("part_sisgen",), 0.0),       # options_.particle.resampling.status.*, .threshold
    ("part_cpfcub", "part_cpfcub", ("part_cpfcub",), 0.0),       # options_.particle.proposal_approximation.cubature
    ("q_xdl1", "q_xdl1", ("q_xdl1",), 0.0),                      # forecast with varexo_det and loglinear
    ("q_xdlog", "q_xdlog", ("q_xdlog",), 0.0),
    ("seed_field_mh", "seed_field_mh", ("mh2",), 0.0),           # options_.DynareRandomStreams.seed
    ("seed_field_smc", "seed_field_smc", ("smc",), 0.0),
    ("k4h", "k4h", ("k4h",), 1e-14),                             # kalman_algo=4, correlated measurement errors, heteroskedastic_filter
    ("bandsme", "bandsme", ("bandsme",), 1e-9),                  # posterior bands of filter_covariance and smoothed_state_uncertainty
    ("redux_ldif", "redux", ("ldif",), 1e-11),                   # smoother_redux after a diffuse phase
    ("redux_lme", "redux", ("lme",), 1e-11),                     # ... with correlated measurement errors
    ("dsgevar", "dsgevar", ("v",), 1e-11),                       # dsge_var with prefilter and mode_compute=5
    ("slice_mm2", "slice", ("mm2",), 1e-9), ("slice_mm3", "slice", ("mm3",), 1e-9),      # estimated initial states: modes, ...
    ("slice_mx", "slice", ("mx",), 1e-9),                        # ... maximize
    ("slice_mx0", "slice", ("mx0",), 1e-9), ("slice_mxb", "slice", ("mxb",), 1e-9), ("slice_mx05", "slice", ("mx05",), 1e-9),    # maximize without them
    ("ord2", "ord2", ("ord2",), 1e-9), ("ord3", "ord3", ("ord3",), 1e-9),      # posterior IRFs and moments at orders 2 and 3 with pruning
    ("xdest", "xdest", ("xdest",), 1e-9),                        # forecast after estimation with varexo_det and loglinear
    ("slice_mhb", "slice", ("mhb",), 1e-9)]                      # ... maximize_using_mh_bounds after load_mh_file

@testset "estimation settings against Octave" begin
    @testset "$c" for (c, folder, mods, tol) in OCASES
        w = oworst(redirect_stdout(() -> orun(folder, mods...), devnull).oo_, c)
        w[1] <= tol || println("   ", c, ": ", w)
        @test w[1] <= tol
    end
end

@testset "the options_ line and the statement's option are the same" begin
    hp = redirect_stdout(() -> orun("hesspen", "hesspen"; edit=["estimation(" => "options_.hessian.use_penalized_objective=true;\nestimation(", ",use_penalized_objective_for_hessian" => ""]), devnull)
    @test oworst(hp.oo_, "hesspen")[1] == 0
    is = redirect_stdout(() -> orun("initscale", "initscale"; edit=["estimation(" => "options_.mh_init_scale=0.05;\nestimation(", ",mh_init_scale=0.05" => ""]), devnull)
    @test oworst(is.oo_, "initscale")[1] == 0
    mm = redirect_stdout(() -> orun("slice", "mm2"; edit=["estimation(" => "options_.posterior_sampler_options.slice.mode_files='modes2.mat';\nestimation(",
                                                          ",posterior_sampler_options=('mode_files','modes2.mat')" => ""]), devnull)
    @test oworst(mm.oo_, "slice_mm2")[1] < 1e-9
end

@testset "refused, as Dynare stops there" begin
    base = read(joinpath(OREF, "slice", "base.mod"), String)
    slice(o) = oerr(() -> redirect_stdout(() -> orun("slice", "base"; edit="estimate_initial_states_endogenous_prior);" => "estimate_initial_states_endogenous_prior,posterior_sampler_options=($o));"), devnull))
    @test occursin("mode_compute", slice("'maximize',1"))
    @test occursin("with modes", slice("'mode_files','modes2.mat','draw_init_state_with_rotated_slice',1,'draw_init_state_from_smoother',0"))
    @test occursin("Unable to find file", oerr(() -> redirect_stdout(() -> orun("mc", "mc"), devnull)))
    het = ["smoother_redux," => "smoother_redux, heteroskedastic_filter,", "varobs y pi;" => "heteroskedastic_shocks;\nvar e_u; periods 10:20; scales 3;\nend;\nvarobs y pi;"]
    @test occursin("heteroskedastic_filter", oerr(() -> orun("redux", "lme"; edit=het)))
    bad = ["options_.initialize_estimated_parameters_with_the_prior_mode=1;" => "options_.analytic_Hessian='sandwich';", "mode_compute=4" => "analytic_derivation,mode_compute=4"]
    @test occursin("analytic_Hessian must be one of", oerr(() -> orun("n_priormode", "n_priormode"; edit=bad)))
    @test OJC.classify_option_field("cmaes.Resume")[1] === :refused
    @test OJC.classify_option_field("DynareRandomStreams.algo") !== nothing && OJC.classify_option_field("DynareRandomStreams.algo")[1] === :refused
    @test OJC.classify_option_field("likelihood_base_value")[1] === :refused
    @test OJC.refused_options("estimation", Dict("posterior_sampler_options.posterior_sampling_method.proposal_distribution" => "rand_multivariate_student"))[1][2] |> s -> occursin("Dynare 7.2 stops", s)
end

@testset "seed lines" begin
    seeded(line) = redirect_stdout(() -> orun("seed_field_mh", "mh2"; edit="options_.DynareRandomStreams.seed=17;" => line), devnull)
    @test oworst(seeded("options_.DynareRandomStreams.seed=17; options_.DynareRandomStreams.global_stream=3;").oo_, "seed_field_mh")[1] == 0
    @test oworst(seeded("set_dynare_seed('mt19937ar',17);").oo_, "seed_field_mh")[1] >= 0          # not refused: the function, not the field
    @test occursin("DynareRandomStreams.algo", oerr(() -> seeded("options_.DynareRandomStreams.algo='mrg32k3a';")))
end

@testset "model_comparison from Julia" begin
    r = JDyn.model_comparison([-100.0, -101.0])
    @test r.posterior_model_probability ≈ [1, exp(-1)] ./ (1 + exp(-1))
    r = JDyn.model_comparison([-100.0, -101.0]; priors=[1, 3])
    @test r.prior == [0.25, 0.75] && r.bayes_ratio == r.posterior_odds_ratio
end

@testset "Estimation(m) reads the lines; unknown names are errors" begin
    d = mktempdir(); cp(joinpath(OREF, "n_priormode"), joinpath(d, "x")); p = joinpath(d, "x", "n_priormode.mod")
    m = with_logger(() -> JDyn.load(p), NullLogger())
    @test JDyn.Estimation(m).x0 == JDyn.prior_mode(JDyn.Estimation(m).prior)
    e = oerr(() -> JDyn.Estimation(m; mode_comput=4))
    @test occursin("mode_compute", e) && occursin("did you mean", e)
    @test occursin("no_such", oerr(() -> JDyn.Estimation(m; no_such=1))) && occursin("no_such", oerr(() -> JDyn.Estimation(m; no_such=false)))
    @test occursin("did you mean 'kalman_tol'", oerr(() -> JDyn.estimate(m; kalman_tl=1e-9)))
    @test occursin("did you mean 'filter_step_ahead'", oerr(() -> JDyn.smooth(m; filter_step_ahed=[1])))
    ws = with_logger(() -> redirect_stdout(() -> JDyn.dynare(p), devnull), NullLogger())
    for f in (JDyn.stoch_simul!, JDyn.estimation!, JDyn.calib_smoother!, JDyn.steady!, JDyn.check!, JDyn.osr!, JDyn.forecast!, JDyn.perfect_foresight_setup!,
              JDyn.perfect_foresight_solver!, JDyn.occbin_solver!, JDyn.evaluate_planner_objective!)
        @test occursin(r"unknown option '(occbin\.)?no_such'", oerr(() -> f(ws; no_such=1)))
    end
    @test occursin("did you mean 'periods'", oerr(() -> JDyn.stoch_simul!(ws; periodss=10)))
    @test !haskey(ws.options_, "no_such")
    # prior restrictions act on the objective with estimated initial states too (dsge_likelihood.m: fval = fval - tmp)
    r = with_logger(NullLogger()) do; redirect_stdout(() -> JDyn.estimate(m; mh_replic=60, mh_nblck=1, smoother=true, forecast=3, sub_draws=5), devnull); end
    @test r.smoother isa OJC.PosteriorSmootherStatistics && r.forecast !== nothing
end
