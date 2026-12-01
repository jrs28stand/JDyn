# Cross-port check of the higher-order regime formulation (src/obc_regime_ho.jl) and of the split cubature failure rule against pydyn, run DIRECTLY (not a stored file):
#
#   DYNARE_PREPROCESSOR=... PYDYN_EXAMPLES=... PYTHONPATH=/home/claude/pydyn nice julia --project=. bench/obc_cross_regime_ho.jl [case ...]
#
# For each case JDyn writes the shocks (and, with cubature, its root `R` and points `xi`) as csv files (17 digits), bench/obc_cross_regime_ho_pydyn.py runs pydyn's
# `HigherOrderRegime` / `HigherOrderNews` (lcp) on the same model file with the same inputs, and the two answers are compared: paths, wedges, relevant points and the dropped
# points by class, the running totals of the whole-run rule and, when a run raises a `CubatureFailure`, the period, the scope (period or run), the counts and the partial results
# (JDyn: `e.detail`; pydyn: the exception). With cubature the same root and the same points are used by both (injected), so what is compared is the solver, not the quasi-Monte-Carlo set.
# The cases of December 2026 (split failure rule, integer search off in the regime formulation) are the ones with `rule` in their names. Results are appended to
# bench/results/obc_cross_regime_ho.md with the machine load.
using Test; include(joinpath(@__DIR__, "..", "test", "common.jl"))
using Random
include(joinpath(@__DIR__, "..", "test", "rho_common.jl"))
using DelimitedFiles, Printf, Dates

const PY = joinpath(@__DIR__, "obc_cross_regime_ho_pydyn.py")
const OUT = joinpath(@__DIR__, "results", "obc_cross_regime_ho.md")
load1() = parse(Float64, split(read("/proc/loadavg", String))[1])

# name, model, formulation, order, cubature, level, regions, periods, scale, seed; optional rule options (tol = whole run, ptol = per period, start = run start, minp = floor; defaults 0.005, nothing, 20000, 3)
const DEFAULT_RULE = (tol=0.005, ptol=nothing, start=20000, minp=3)
const CASES = Dict(
    "nkm_c9_rule"       => (model="nkm",        form=:regime, order=2, cub=true,  level=9,  regions="all", T=60,  sc=1.5, seed=4),
    "nkm_c11_rule"      => (model="nkm",        form=:regime, order=2, cub=true,  level=11, regions="all", T=60,  sc=1.5, seed=4),
    "zlb2m_c9_rule"     => (model="zlb2m_1e_2", form=:regime, order=2, cub=true,  level=9,  regions="all", T=60,  sc=1.6, seed=4),
    "zlb2m_c11_rule"    => (model="zlb2m_1e_2", form=:regime, order=2, cub=true,  level=11, regions="all", T=40,  sc=1.6, seed=4),
    "nkm_c11_run_rule"  => (model="nkm",        form=:regime, order=2, cub=true,  level=11, regions="all", T=100, sc=1.5, seed=4, tol=0.0003, start=3000),   # the whole-run limit raises
    "nkm_c11_strict_rule" => (model="nkm",      form=:regime, order=2, cub=true,  level=11, regions="all", T=100, sc=1.5, seed=4, tol=0.0),                  # strict: a period error
    "nkm_c9_period_rule" => (model="nkm",       form=:regime, order=2, cub=true,  level=9,  regions="all", T=100, sc=1.5, seed=4, ptol=0.001, minp=0),       # the per-period limit raises
    "zlb2m_c9_run_rule" => (model="zlb2m_1e_2", form=:regime, order=2, cub=true,  level=9,  regions="all", T=60,  sc=1.6, seed=4, tol=0.0001, start=2000),
    "bf_c9_rule"        => (model="bf",         form=:regime, order=2, cub=true,  level=9,  regions="all", T=200, sc=1.0, seed=4),                           # bf does not run through at the defaults
    "bf_c11_rule"       => (model="bf",         form=:regime, order=2, cub=true,  level=11, regions="all", T=120, sc=1.0, seed=4),
    "bf_c9_relaxed_rule" => (model="bf",        form=:regime, order=2, cub=true,  level=9,  regions="all", T=40,  sc=1.0, seed=4, tol=0.01),
    "zlb2_lcp_c7_rule"  => (model="zlb2",       form=:lcp,    order=2, cub=true,  level=7,  regions="all", T=60,  sc=0.04, seed=9, tol=0.001),             # whole-run raise, LCP formulation
    "zlb2_lcp_c7_run_rule" => (model="zlb2",    form=:lcp,    order=2, cub=true,  level=7,  regions="all", T=60,  sc=0.04, seed=9, tol=0.0018, start=1000),
    "nkm_o2"        => (model="nkm",        form=:regime, order=2, cub=false, level=0,  regions="all", T=150, sc=1.5, seed=4),
    "nkm_o2_c9"     => (model="nkm",        form=:regime, order=2, cub=true,  level=9,  regions="all", T=60,  sc=1.5, seed=4),
    "zlb2m_o2"      => (model="zlb2m_1e_2", form=:regime, order=2, cub=false, level=0,  regions="all", T=150, sc=1.6, seed=4),
    "zlb2m_o2_c9"   => (model="zlb2m_1e_2", form=:regime, order=2, cub=true,  level=9,  regions="all", T=60,  sc=1.6, seed=4),
    "nk_o2_c9"      => (model="nk",         form=:regime, order=2, cub=true,  level=9,  regions="all", T=60,  sc=1.0, seed=4),
    "nkm_lcp_c9"    => (model="nkm",        form=:lcp,    order=2, cub=true,  level=9,  regions="all", T=60,  sc=1.5, seed=4),
    "zlb2_lcp_c7"   => (model="zlb2",       form=:lcp,    order=2, cub=true,  level=7,  regions="all", T=40,  sc=0.06, seed=9))

function shocks_of(c)
    m = rho_model(c.model)
    sd = c.model in ("zlb", "zlb2") ? ones(m.n_exo) : sqrt.(diag(Matrix(m.Sigma_e)))
    randn(MersenneTwister(c.seed), c.T, m.n_exo) .* sd' .* c.sc
end

function run_case(name)
    c = CASES[name]
    m = rho_model(c.model)
    hz = c.model == "nkm" ? 40 : (c.model == "nk" ? 32 : (c.model == "bf" ? 32 : (startswith(c.model, "zlb2m") ? 40 : 20)))
    S = shocks_of(c)
    ob = JDyn.Occbin(m)
    ru = merge(DEFAULT_RULE, NamedTuple(k => getproperty(c, k) for k in (:tol, :ptol, :start, :minp) if hasproperty(c, k)))
    kw = (order=c.order, horizon=hz, check_ahead=hz, cubature=c.cub, qmc_level=c.level, regions=c.regions, cubature_undecided_tolerance=ru.tol,
          cubature_undecided_period_tolerance=ru.ptol, cubature_undecided_run_start=ru.start, cubature_undecided_min_points=ru.minp)
    h = c.form == :regime ? JDyn.obc_ho_regime(ob; kw...) : JDyn.obc_ho(ob; kw..., m_diagnostic=false)
    sim = c.form == :regime ? JDyn.obc_hor_simulate : JDyn.obc_ho_simulate
    try; with_logger(NullLogger()) do; sim(h, S[1:2, :]); end; catch e; e isa JDyn.ObcError || rethrow(); end      # compile
    load_j = load1()
    jerr = nothing
    tj = @elapsed r = with_logger(NullLogger()) do
        try
            sim(h, S)
        catch e
            (e isa JDyn.ObcError && e.detail isa JDyn.CubatureFailure) || rethrow()
            jerr = e
            e.detail.partial
        end
    end
    d = mktempdir()
    inp, out = joinpath(d, "in"), joinpath(d, "out")
    mkpath(inp)
    writedlm(joinpath(inp, "shocks.csv"), S, ',')
    write(joinpath(inp, "cfg.txt"), join(["order=$(c.order)", "horizon=$hz", "check_ahead=$hz", "cubature=$(c.cub)", "qmc_level=$(c.level)", "regions=$(c.regions)",
                                          "formulation=$(c.form)", "failure_tolerance=0.0", "undecided_tolerance=$(ru.tol)",
                                          "period_tolerance=$(ru.ptol === nothing ? "none" : ru.ptol)", "run_start=$(ru.start)", "min_points=$(ru.minp)", "milp_time_limit=none"], "\n") * "\n")
    if c.cub
        writedlm(joinpath(inp, "R.csv"), h.R, ',')
        writedlm(joinpath(inp, "xi.csv"), h.xi, ',')
    end
    env = Dict("PYTHONPATH" => get(ENV, "PYTHONPATH", "/home/claude/pydyn"), "DYNARE_PREPROCESSOR" => get(ENV, "DYNARE_PREPROCESSOR", "/home/claude/ref/pp-standalone/src/dynare-preprocessor"),
               "PYDYN_EXAMPLES" => get(ENV, "PYDYN_EXAMPLES", "/home/claude/ref/dynare-7.2/examples"))
    load_p = load1()
    run(setenv(`nice python3 $PY $(RHO_SRC[c.model]) $inp $out`, merge(Dict(ENV), env)))
    pw = readdlm(joinpath(out, "with_bound.csv"), ',')
    pwe = readdlm(joinpath(out, "wedges.csv"), ',')
    cnt = Int.(readdlm(joinpath(out, "counts.csv"), ','))
    meta = Dict(split(l, "=")[1] => split(l, "=")[2] for l in readlines(joinpath(out, "meta.txt")))
    p = Dict("with_bound" => pw, "wedges" => pwe, "relevant" => cnt[:, 1], "dropped_a" => cnt[:, 3], "dropped_b" => cnt[:, 4], "dropped_c" => cnt[:, 5], "run_relevant" => cnt[:, 6],
             "run_dropped_bc" => cnt[:, 7], "seconds" => parse(Float64, meta["seconds"]))
    perr = isfile(joinpath(out, "error.txt")) ? Dict(split(l, "=")[1] => split(l, "=")[2] for l in readlines(joinpath(out, "error.txt"))) : nothing
    # the decision of the rule: both raise or neither; with a raise: the period, the scope, the counts, the relevant points and the number of completed periods in `partial` agree
    dec_eq = (jerr === nothing) == (perr === nothing)
    if dec_eq && jerr !== nothing
        d = jerr.detail
        dec_eq = jerr.period == parse(Int, perr["period"]) && String(d.scope) == perr["scope"] && d.counts == (a=parse(Int, perr["a"]), b=parse(Int, perr["b"]), c=parse(Int, perr["c"])) &&
                 d.n_relevant == parse(Int, perr["n_relevant"]) && size(d.partial.with_bound, 1) == parse(Int, perr["nperiods"])
    end
    decision = jerr === nothing ? "completes" : "raises $(jerr.detail.scope) at $(jerr.period)"
    same_len = size(r.with_bound) == size(p["with_bound"])
    dw = same_len ? maximum(abs, r.with_bound .- p["with_bound"]) : Inf
    dwe = same_len ? maximum(abs, r.wedges .- p["wedges"]) : Inf
    per = same_len ? vec(maximum(abs.(r.with_bound .- p["with_bound"]); dims=2)) : fill(Inf, size(r.with_bound, 1))
    rel_eq = same_len && vec(r.relevant) == vec(p["relevant"]) && vec(r.run_relevant) == vec(p["run_relevant"]) && vec(r.run_dropped_bc) == vec(p["run_dropped_bc"])
    cls_eq = same_len && all(vec(getfield(r, k)) == vec(Int.(p[String(k)])) for k in (:dropped_a, :dropped_b, :dropped_c))
    row = (name=name, binds=count(w -> maximum(abs, w) > 1e-10, eachrow(r.wedges)), rel=sum(r.relevant), dropped=Tuple(sum(getfield(r, k)) for k in (:dropped_a, :dropped_b, :dropped_c)),
           pdropped=Tuple(sum(Int.(p[String(k)])) for k in (:dropped_a, :dropped_b, :dropped_c)), dw=dw, dwe=dwe, nbad=count(>(1e-8), per), rel_eq=rel_eq, cls_eq=cls_eq, dec_eq=dec_eq, decision=decision,
           tj=tj, tp=p["seconds"], T=c.T, load_j=load_j, load_p=load_p)
    row
end

function main(args)
    names = isempty(args) ? sort(collect(keys(CASES))) : args
    mkpath(dirname(OUT))
    new = !isfile(OUT)
    open(OUT, "a") do io
        new && println(io, "| case | periods with a wedge | relevant pts | dropped a/b/c JDyn | dropped a/b/c pydyn | max abs path diff | max abs wedge diff | periods with diff > 1e-8 | relevant and running totals equal | classes equal | decision JDyn | decision equal (period, scope, counts, partial) | JDyn s | pydyn s | load (1 min) JDyn / pydyn |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for nm in names
            r = run_case(nm)
            line = @sprintf("| %s | %d/%d | %d | %s | %s | %.2e | %.2e | %d | %s | %s | %s | %s | %.3f | %.3f | %.2f / %.2f |", r.name, r.binds, r.T, r.rel, join(r.dropped, "/"), join(r.pdropped, "/"),
                            r.dw, r.dwe, r.nbad, r.rel_eq, r.cls_eq, r.decision, r.dec_eq, r.tj, r.tp, r.load_j, r.load_p)
            println(line); println(io, line); flush(io)
        end
    end
end
main(ARGS)
