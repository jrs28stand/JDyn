# Cost per period of the higher-order solvers, regime formulation vs LCP, at order 2 and with cubature (level 11), on NKM (approximate class, one constraint), the
# two-constraint approximate model zlb2m_1e_2 and bf (multi-equation: the LCP refuses it, regime only). December 2026: the regime formulation BEFORE (`obc_cubature_milp_time_limit = 0.1`,
# the integer search inside cubature) and AFTER (the default, 0: skipped) the change; the LCP formulation keeps 0.1 s. The whole-run limit is set to 0.5 (period limit 0.99) so that
# no run raises: this is a timing, not a test of the rule (bf raises at the defaults, see bench/obc_cross_regime_ho.jl).
#
#   nice julia --project=. bench/obc_cost_regime_ho.jl [model ...]
#
# One warm-up call (compilation) per cell, then the minimum of REPS timed runs of the whole simulation divided by the number of periods; the machine load (1-minute load
# average at the start of the cell) is recorded next to every timing. Appends a markdown table to bench/results/obc_cost_regime_ho.md.
using Test; include(joinpath(@__DIR__, "..", "test", "common.jl"))
using Random
include(joinpath(@__DIR__, "..", "test", "rho_common.jl"))
using Printf

const OUT = joinpath(@__DIR__, "results", "obc_cost_regime_ho.md")
const REPS = 2
load1() = parse(Float64, split(read("/proc/loadavg", String))[1])
const HZ = Dict("nkm" => 40, "zlb2m_1e_2" => 40, "bf" => 32)
const SC = Dict("nkm" => 1.5, "zlb2m_1e_2" => 1.6, "bf" => 1.0)

function cell(model, form, order, level; T, milp=nothing)
    m = rho_model(model)
    sd = sqrt.(diag(Matrix(m.Sigma_e)))
    S = randn(MersenneTwister(4), T, m.n_exo) .* sd' .* SC[model]
    ob = JDyn.Occbin(m)
    hz = HZ[model]
    kw = (order=order, horizon=hz, check_ahead=hz, cubature=level > 0, qmc_level=level, cubature_undecided_tolerance=0.5, cubature_milp_time_limit=milp)     # nothing raises (bf: periods in which most points fail)
    form == :lcp && model == "bf" && return nothing
    h = form == :regime ? JDyn.obc_ho_regime(ob; kw...) : JDyn.obc_ho(ob; kw..., m_diagnostic=false)
    sim = form == :regime ? JDyn.obc_hor_simulate : JDyn.obc_ho_simulate
    run1() = with_logger(NullLogger()) do; sim(h, S); end
    run1()
    ld = load1()
    best, r = Inf, nothing
    for _ in 1:REPS
        t = @elapsed r = run1()
        best = min(best, t)
    end
    (ms=1000 * best / T, load=ld, rel=sum(r.relevant), drop=sum(r.dropped), binds=count(w -> maximum(abs, w) > 1e-10, eachrow(r.wedges)), T=T)
end

function main(args)
    models = isempty(args) ? ["nkm", "zlb2m_1e_2", "bf"] : args
    mkpath(dirname(OUT))
    new = !isfile(OUT)
    open(OUT, "a") do io
        new && println(io, "| model | solver | ms per period (min of $REPS runs) | periods | periods with a wedge | relevant points | dropped | load |\n|---|---|---|---|---|---|---|---|")
        for model in models, (order, level, T) in ((2, 11, model == "bf" ? 20 : 40),), (form, milp, tag) in ((:regime, 0.1, " before (0.1 s integer search)"), (:regime, nothing, " after (skipped)"), (:lcp, nothing, " (0.1 s)"))
            c = try; cell(model, form, order, level; T=T, milp=milp); catch e; (ms=NaN, load=load1(), rel=0, drop=0, binds=0, T=T, err=first(sprint(showerror, e), 160)); end
            c === nothing && (println(io, "| $model | $(form) cubature level $level | refused (not a complementary pair) | $T | | | | |"); continue)
            line = @sprintf("| %s | %s cubature level %d%s | %.3f | %d | %d | %d | %d | %.2f |", model, form, level, tag, c.ms, c.T, c.binds, c.rel, c.drop, c.load) *
                   (hasproperty(c, :err) ? " " * c.err : "")
            println(line); println(io, line); flush(io)
        end
    end
end
main(ARGS)
