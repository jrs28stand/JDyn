# DynareOBC's fast / mean / median IRFs and simulated moments (src/obc_irf.jl): against the real DynareOBC (reference files
# copied from pydyn's reference/dynareobc_octave/irf), where nothing binds, and the options; the port of pydyn's
# tests/test_obc_irf.py.
using Test; include("common.jl")
using Random, Statistics

const IRF_DIR = joinpath(@__DIR__, "obc", "irf")
irf_ref(tag) = matread(joinpath(IRF_DIR, "irf_$tag.mat"))
irf_model(text, name) = mktempdir() do d
    p = joinpath(d, "$name.mod")
    write(p, text)
    with_logger(NullLogger()) do
        JDyn.load(p; output="third")
    end
end
const NKS_TEXT = read(joinpath(IRF_DIR, "nks_occ.mod"), String)
const nks = JDyn.Occbin(irf_model(NKS_TEXT, "nks_occ"))                        # two constraints
const one = JDyn.Occbin(irf_model(read(joinpath(IRF_DIR, "one_occ.mod"), String), "one_occ"))   # one, smoothing on the policy rate
const slack = let t = NKS_TEXT                                                 # both bounds far away: nothing ever binds
    for (a, b) in ("R = 1;" => "R = 0.5;", "s = slb;" => "s = 0.5;", "bind Rn < 1; relax Rn >= 1;" => "bind Rn < 0.5; relax Rn >= 0.5;",
                   "bind sn < slb; relax sn >= slb;" => "bind sn < 0.5; relax sn >= 0.5;")
        @assert occursin(a, t)
        t = replace(t, a => b)
    end
    JDyn.Occbin(irf_model(t, "slack"))
end
const NEWS = (obc_method=:news, obc_horizon=32, obc_check_ahead=32)
dmax(a, b) = maximum(abs, a .- b)
const FIG = Dict{String,Float64}()
note!(k, v) = (FIG[k] = max(get(FIG, k, 0.0), v); v)
ix(ob, nm) = findfirst(==(nm), String.(ob.model.endo_names))
refnames(r) = [strip(String(x)) for x in vec(r["names"])]

# largest differences of (irfs, irfs without the bounds) and of the offsets from DynareOBC, over every variable it has
function irf_diffs(ob, out, ref)
    d, doff, seen = 0.0, 0.0, 0
    for (exo, sign) in keys(out), nm in refnames(ref)
        j, key = ix(ob, nm), "$(nm)_$(exo)"
        (j === nothing || !haskey(ref["irfs"], key)) && continue
        v = out[(exo, sign)]
        d = max(d, dmax(v.piecewise[:, j], vec(ref["irfs"][key])), dmax(v.linear[:, j], vec(ref["irfs_nobound"][key])))
        doff = max(doff, abs(out.offsets[(exo, sign)][j] - first(ref["offsets"][key])))
        seen += 1
    end
    @assert seen >= 5 * length(out.shocks)
    d, doff
end
function irf_like(ob, ref, method, order; kw...)
    extra = if method == "fast"
        (;)
    else
        A = ref["allshocks"]                                                   # (shock, period, replication); squeezed with one shock
        A = ndims(A) == 2 ? reshape(A, 1, size(A)...) : A
        (obc_irf_shocks=permutedims(A, (3, 2, 1)), obc_irf_drop=Int(ref["drop"]))
    end
    JDyn.irf_occbin(ob; periods=24, shocksigns=("pos",), obc_irf=method, obc_irf_shock_scale=ref["shockscale"], obc_order=order,
                    merge(NEWS, extra, NamedTuple(kw))...)
end
function check_irfs(label, ob, out, ref; tol=1e-12)
    d, doff = irf_diffs(ob, out, ref)
    @test note!(label, d) < tol
    @test note!(label * " offsets", doff) < 1e-13
end

@testset "DynareOBC IRFs and moments" begin

@testset "IRFs against DynareOBC ($tag, $form)" for (tag, method, order) in (("o1_fast", "fast", 1), ("o2_fast", "fast", 2),
        ("o2_fast_scale3", "fast", 2), ("o1_slow", "mean", 1), ("o2_slow", "mean", 2), ("o2_median", "median", 2)),
        form in (:lcp, :regime)
    ref = irf_ref(tag)
    out = irf_like(nks, ref, method, order; obc_formulation=form)
    check_irfs("irf $method o$order", nks, out, ref)
    @test maximum(dmax(out[k].piecewise, out[k].linear) for k in keys(out)) > 1e-3          # the bounds matter
    @test size(out[("e", "pos")].piecewise) == (24, nks.n)
end

@testset "order 3 IRFs against DynareOBC ($tag, $form)" for (ob, tag, method) in ((nks, "o3_fast", "fast"), (nks, "o3_slow", "mean"),
        (nks, "o3_median", "median"), (one, "one_o3_fast", "fast"), (one, "one_o3_slow", "mean")), form in (:lcp, :regime)
    ref = irf_ref(tag)
    check_irfs("irf o3 $method", ob, irf_like(ob, ref, method, 3; obc_formulation=form), ref)
    @test irf_diffs(ob, irf_like(ob, ref, method, 2; obc_formulation=form), ref)[1] > 1e-11     # third order matters
end

@testset "linearised IRFs against DynareOBC ($tag, $form)" for (tag, method, order, lin) in (("o2_rss_fast", "fast", 2, :rss),
        ("o2_mean_slow", "mean", 2, :mean), ("o3_rss_slow", "mean", 3, :rss)), form in (:lcp, :regime)
    ref = irf_ref(tag)
    check_irfs("irf $lin $method", nks, irf_like(nks, ref, method, order; obc_formulation=form, obc_linearisation=lin), ref)
end

# DynareOBC's root of the conditional covariance and its Sobol points in the cubature solver
function inject(ref, tag, order; kw...)
    opts = merge(NEWS, (obc_order=order, obc_cubature=true, obc_cubature_regions=1, obc_qmc_level=6, obc_formulation=:lcp), NamedTuple(kw))
    h = JDyn.obc_irf_engine(nks; opts...).h
    Rd = zeros(h.NR, size(ref["Rcc"], 2))
    Rd[vec(h.rows), :] = real.(ref["Rcc"])
    @test dmax(h.R * h.R', Rd * Rd') < 1e-16
    h.R, h.xi = Rd, matread(joinpath(IRF_DIR, "sob_irf_$tag.mat"))["sob"]
    opts, h
end

@testset "cubature IRFs against DynareOBC ($tag)" for (tag, method, order, lin) in (("o1_cub", "fast", 1, :steady_state),
        ("o2_cub", "fast", 2, :steady_state), ("o2_slowcub", "mean", 2, :steady_state), ("o3_cub", "fast", 3, :steady_state),
        ("o3_slowcub", "mean", 3, :steady_state), ("o2_slowcub8", "mean", 2, :steady_state), ("o2_mean_cub", "fast", 2, :mean))
    ref = irf_ref(tag)
    R0 = JDyn.obc_irf_engine(nks; NEWS..., obc_order=order, obc_cubature=true, obc_cubature_regions=1, obc_qmc_level=6,
                             obc_formulation=:lcp, obc_linearisation=lin).h
    own = (R0.R, R0.xi)
    opts, h = inject(ref, tag, order; obc_linearisation=lin)
    try
        check_irfs("irf cubature", nks, irf_like(nks, ref, method, order; Base.structdiff(opts, (obc_order=0,))...), ref)
    finally
        h.R, h.xi = own
    end
end

@testset "cubature simulation against DynareOBC (order $order)" for order in (1, 2, 3)
    ref = irf_ref("o$(order)_cub")
    probe = JDyn.obc_irf_engine(nks; NEWS..., obc_order=order, obc_cubature=true, obc_cubature_regions=1, obc_qmc_level=6,
                                obc_formulation=:lcp).h
    own = (probe.R, probe.xi)
    opts, h = inject(ref, "o$(order)_cub", order)
    S = matread(joinpath(IRF_DIR, "shocks2.mat"))["ShockSequence"]                 # (shock, period)
    idx = [ix(nks, nm) for nm in refnames(ref)[1:7]]
    try
        eng = JDyn.obc_irf_engine(nks; opts...)
        total = JDyn._engine_simulate(eng, reshape(S, size(S, 1), 1, :), JDyn._engine_mean_state(eng, 1))[2]
        sim = total[:, 1, :] .+ nks.ys
        @test note!("cubature simulation", dmax(sim[idx, :], ref["endo"][1:7, :])) < 1e-12
    finally
        h.R, h.xi = own
    end
    @test dmax(ref["endo"][1:7, :], irf_ref("o$(order)_fast")["endo"][1:7, :]) > 5e-6
end

@testset "moments against DynareOBC (order $order, $form)" for order in (1, 2), form in (:lcp, :regime)
    ref, mom = irf_ref("o$(order)_fast"), matread(joinpath(IRF_DIR, "mom_o$(order)_fast.mat"))
    idx = [ix(nks, nm) for nm in refnames(ref)[1:7]]
    S = permutedims(matread(joinpath(IRF_DIR, "shocks2.mat"))["ShockSequence"])
    own = JDyn.obc_simulated_moments(permutedims(ref["endo"][1:7, :]); drop=Int(ref["drop"]))     # DispMoments on DynareOBC's simulation
    @test dmax(own.mean, vec(mom["mean"])) < 5e-15
    @test dmax(own.var, mom["var"]) < 1e-18
    @test all(dmax(a, b) < 1e-13 for (a, b) in zip(own.autocorr, vec(mom["autocorr"])))
    res = JDyn.simulate(nks, S; periods=300, obc_order=order, obc_formulation=form, obc_moments=true, NEWS...)
    @test note!("simulation", dmax(res.piecewise[101:end, idx], permutedims(ref["endo"][1:7, 101:end]))) < 1e-12
    mo = res.moments
    @test note!("moments mean", dmax(mo.mean[idx], vec(mom["mean"]))) < 1e-12
    @test note!("moments var", dmax(mo.var[idx, idx], mom["var"])) < 1e-16
    @test note!("moments autocorr", maximum(dmax(a[idx, idx], b) for (a, b) in zip(mo.autocorr, vec(mom["autocorr"])))) < 1e-10
    R, s = res.piecewise[101:end, ix(nks, "R")], res.piecewise[101:end, ix(nks, "s")]
    @test mo.binding_share ≈ [mean(R .< 1 + 1e-12), mean(s .< 0.999 + 1e-12)]
    @test 0 < mo.binding_share[1] < 1 && mo.nobs == 200
end

@testset "order 3 simulation and moments against DynareOBC" begin
    ref = irf_ref("one_o3_fast")
    S = reshape(vec(matread(joinpath(IRF_DIR, "shocks.mat"))["ShockSequence"]), :, 1)
    res = JDyn.simulate(one, S; periods=300, obc_order=3, obc_moments=true, NEWS...)
    idx = [ix(one, nm) for nm in refnames(ref)[1:5]]
    @test note!("o3 simulation", dmax(res.piecewise[101:end, idx], permutedims(ref["endo"][1:5, 101:end]))) < 1e-12
    @test dmax(res.moments.mean[idx], vec(mean(ref["endo"][1:5, 101:end]; dims=2))) < 1e-12
end

@testset "moment formulae" begin
    y = randexp(Xoshiro(0), 500, 3)
    m = JDyn.obc_simulated_moments(y; drop=10)
    d = y[11:end, :] .- mean(y[11:end, :]; dims=1)
    s2 = vec(mean(d .^ 2; dims=1))
    @test m.std ≈ sqrt.(s2)
    @test m.skewness ≈ vec(mean(d .^ 3; dims=1)) ./ s2 .^ 1.5
    @test m.kurtosis ≈ vec(mean(d .^ 4; dims=1)) ./ s2 .^ 2 .- 3
    @test m.corr ≈ cor(y[11:end, :])
    @test_throws ArgumentError JDyn.obc_simulated_moments(y; drop=496)
end

@testset "nothing binds: order $order moments are those of the unconstrained simulation" for order in (1, 2)
    S = 0.5 .* randn(Xoshiro(5), 250, 2)
    a = JDyn.simulate(slack, S; periods=250, obc_method=:news, obc_order=order, obc_moments=true)
    b = JDyn.simulate(slack, S; periods=250, obc_method=:news, obc_order=order)
    @test a.moments.binding_share == [0.0, 0.0]
    @test dmax(a.piecewise, b.linear) < 1e-13
    @test dmax(a.moments.var, JDyn.obc_simulated_moments(b.linear; drop=100).var) < 1e-18
end

shock_e(ob, nm) = JDyn._obc_sym_root(Matrix(ob.model.Sigma_e) + 1e-14 * I)[:, findfirst(==(nm), String.(ob.model.exo_names))]

@testset "nothing binds: order 1 is the linear IRF ($method)" for method in ("fast", "mean", "median")
    kw = method == "fast" ? (;) : (obc_irf_replications=7, obc_irf_drop=20)
    out = JDyn.irf_occbin(slack; periods=30, obc_irf=method, obc_method=:news, kw...)
    for (nm, sign) in keys(out)
        y = slack.Q * shock_e(slack, nm) * (sign == "pos" ? 1 : -1)
        lin = zeros(30, slack.n)
        for t in 1:30
            lin[t, :] = y
            y = slack.P * y
        end
        @test dmax(out[(nm, sign)].piecewise, lin) < 1e-13
        @test dmax(out[(nm, sign)].linear, lin) < 1e-13
    end
end

# The pruned recursion of orders 2 and 3 for all replications at once, from the raw derivatives (declaration order)
function pruned(h, shocks, order, y20)                                        # shocks (n_exo, R, periods)
    n, ns, sv = h.n, h.ns, h.sv
    nx, R, P = size(shocks)
    k(a, b) = reduce(hcat, [kron(a[:, r], b[:, r]) for r in 1:R])
    x = [zeros(n, R), repeat(y20, 1, R), zeros(n, R)]
    out = zeros(n, R, P)
    for t in 1:P
        x1, x2, x3, u = x[1][sv, :], x[2][sv, :], x[3][sv, :], shocks[:, :, t]
        x2n = h.ghx * x2 .+ 0.5 .* (h.ghxx * k(x1, x1) .+ h.ghuu * k(u, u) .+ 2 .* (h.ghxu * k(x1, u))) .+ h.cst2
        x3n = zero(x[3])
        if order == 3
            o = h.o3
            x3n = h.ghx * x3 .+ h.ghxx * k(x1, x2) .+ h.ghxu * k(x2, u) .+ (o.ghxxx * k(k(x1, x1), x1) .+ o.ghuuu * k(k(u, u), u)) ./ 6 .+
                  0.5 .* (o.ghxxu * k(k(x1, x1), u) .+ o.ghxuu * k(k(x1, u), u) .+ o.ghxss * x1 .+ o.ghuss * u)
        end
        x = [h.ghx * x1 .+ h.ghu * u, x2n, x3n]
        out[:, :, t] = x[1] .+ x[2] .+ x[3]
    end
    out
end

# orders 2 and 3, nothing binding: 'mean' is the average difference of two pruned simulations with the same draws; 'fast' is
# the analytic generalised IRF, checked against the average over antithetic draws
@testset "nothing binds: order $order is the pruned GIRF ($method)" for order in (2, 3), method in ("mean", "fast")
    h = JDyn.obc_irf_engine(slack; obc_method=:news, obc_order=order, obc_horizon=32, obc_check_ahead=32).h
    T, drop, Rn = 12, 40, method == "mean" ? 6 : 10000
    mn = JDyn.ObcEngine(h).mean
    w, V = eigen(Symmetric(Matrix(slack.model.Sigma_e)))
    S = randn(Xoshiro(3), 2, Rn, drop + T)
    method == "fast" && (S = cat(S, -S; dims=2))
    Rn = size(S, 2)
    S = reshape((V .* sqrt.(w)') * V' * reshape(S, 2, :), size(S))
    hit = copy(S)
    hit[:, :, drop+1] .+= shock_e(slack, "e")
    diff = (pruned(h, hit, order, mn) .- pruned(h, S, order, mn))[:, :, drop+1:end]     # (n, R, T)
    kw = method == "fast" ? (;) : (obc_irf_shocks=permutedims(S, (2, 3, 1)), obc_irf_drop=drop)
    irf(o) = JDyn.irf_occbin(slack; periods=T, exo_names=["e"], shocksigns=("pos",), obc_irf=method, obc_order=o, obc_method=:news,
                             kw...)[("e", "pos")].piecewise
    out = irf(order)
    @test dmax(out, irf(order - 1)) > 1e-8                                              # the order matters
    if method == "mean"
        @test note!("never-binding mean o$order", dmax(out, permutedims(dropdims(mean(diff; dims=2); dims=2)))) < 1e-13
    else
        half = Rn ÷ 2
        pair = 0.5 .* (diff[:, 1:half, :] .+ diff[:, half+1:end, :])
        se = permutedims(dropdims(std(pair; dims=2); dims=2)) ./ sqrt(half)
        err = abs.(out .- permutedims(dropdims(mean(pair; dims=2); dims=2)))
        @test all(err .<= 5 .* se .+ 1e-12)
        @test maximum(se) < 0.05 * maximum(abs, out)
    end
end

@testset "cubature: the two formulations ($method)" for method in ("fast", "mean")
    kw = (periods=12, obc_irf=method, obc_method=:news, obc_order=2, obc_cubature=true, obc_qmc_level=7, exo_names=["e"], shocksigns=("pos",))
    method == "mean" && (kw = merge(kw, (obc_irf_replications=3, obc_irf_drop=20)))
    a = JDyn.irf_occbin(nks; obc_formulation=:lcp, kw...)[("e", "pos")].piecewise
    b = JDyn.irf_occbin(nks; obc_formulation=:regime, kw...)[("e", "pos")].piecewise
    @test note!("cubature lcp vs regime", dmax(a, b)) < 2e-4
    j = ix(nks, "R")
    @test dmax(a[:, j], b[:, j]) < 0.05 * maximum(abs, a[:, j])
end

@testset "settings" begin
    kw = (periods=8, obc_irf="mean", obc_method=:news, obc_irf_replications=5, obc_irf_drop=10, exo_names=["u"])
    a = JDyn.irf_occbin(nks; kw...)
    @test Set(keys(a)) == Set([("u", "pos"), ("u", "neg")]) && size(a[("u", "pos")].piecewise) == (8, nks.n)
    @test a[("u", "pos")].piecewise == JDyn.irf_occbin(nks; kw...)[("u", "pos")].piecewise
    @test a[("u", "pos")].piecewise != JDyn.irf_occbin(nks; kw..., obc_irf_seed=1)[("u", "pos")].piecewise
    z = JDyn.irf_occbin(nks; kw..., obc_irf_around_zero=true)
    @test all(iszero, z.offsets[("u", "pos")]) && !all(iszero, a.offsets[("u", "pos")])
    @test z[("u", "pos")].piecewise == a[("u", "pos")].piecewise
    k1 = (periods=8, obc_irf="mean", obc_method=:news, obc_irf_drop=0, exo_names=["u"])
    @test JDyn.irf_occbin(nks; k1..., obc_irf_replications=1)[("u", "pos")].piecewise ==
          JDyn.irf_occbin(nks; k1..., obc_irf_shocks=zeros(1, 8, 2))[("u", "pos")].piecewise       # one replication: no future shocks
    d = JDyn.irf_occbin(nks; periods=6)
    @test size(d[("e", "pos")].piecewise) == (7, nks.n) && d.offsets === nothing
    @test d[("e", "pos")].piecewise == JDyn.irf_occbin(nks; periods=6, obc_irf="occbin")[("e", "pos")].piecewise
    @test length(JDyn.irf_table(a)) == 2 * 2 * 8 * nks.n                  # signs x solutions x periods x variables
end

function refused(f, msg)
    e = try
        f()
        nothing
    catch e
        e
    end
    e !== nothing && occursin(msg, sprint(showerror, e))
end

@testset "refusals" begin
    irf(; kw...) = JDyn.irf_occbin(nks; periods=6, merge((obc_irf="fast", obc_method=:news), NamedTuple(kw))...)
    for (kw, msg) in ((( obc_method=:occbin,), "need obc_method='news'"), ((obc_selection=:longest,), "obc_selection"),
                      ((obc_formulation=:hybrid,), "formulation"), ((curb_retrench=true,), "OccBin's own solver"),
                      ((shocksize=1.0,), "obc_irf_shock_scale"), ((obc_irf_shocks=zeros(2, 3, 2),), "draws no shocks"),
                      ((obc_irf="mean", obc_irf_shocks=zeros(2, 3, 2)), "shape"), ((obc_irf="average",), "obc_irf"),
                      ((obc_irf="mean", obc_irf_replications=0), "obc_irf_replications"))
        @test refused(() -> irf(; kw...), msg)
    end
    @test refused(() -> JDyn.irf_occbin(nks; periods=6, obc_irf_replications=3), "need obc_irf")
    S = zeros(20, 2)
    @test refused(() -> JDyn.simulate(nks, S; periods=40, obc_moments=true), "shocks in every simulated period")
    @test refused(() -> JDyn.simulate(nks, zeros(5, 2); periods=5, obc_moments=true), "too few")
    @test refused(() -> JDyn.simulate(nks, S; periods=20, obc_milp_time_limit=1), "obc_milp_time_limit needs")
    @test refused(() -> JDyn.simulate(nks, S; periods=20, obc_method=:news, obc_milp_time_limit=-1), "obc_milp_time_limit")
    unit = JDyn.Occbin(irf_model(replace(NKS_TEXT, "a = rho * a(-1)" => "a = a(-1)"), "unit"))
    @test refused(() -> JDyn.irf_occbin(unit; periods=6, obc_irf="fast", obc_method=:news, obc_order=2), "stationary")
end

@testset "a mod file stores DynareOBC's IRFs and moments in oo_.occbin" begin
    extra = "occbin_setup;\nshocks(surprise);\nvar e; periods 1; values 2;\nend;\n" *
            "options_.occbin.obc_method = 'news';\noptions_.occbin.obc_irf = 'mean';\noptions_.occbin.obc_irf_replications = 4;\n" *
            "options_.occbin.obc_irf_drop = 10;\noptions_.occbin.obc_irf_periods = 9;\noptions_.occbin.obc_moments = true;\n" *
            "options_.occbin.obc_moments_periods = 150;\noptions_.occbin.obc_moments_drop = 30;\n" *
            "options_.occbin.obc_milp_time_limit = 12;\noccbin_solver;\n"
    run(text) = mktempdir() do d
        write(joinpath(d, "m.mod"), text)
        with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, "m.mod"))
        end
    end
    ws = run(NKS_TEXT * extra)
    occ = ws.oo_.occbin
    ref = JDyn.irf_occbin(nks; periods=9, shocksigns=("pos",), obc_irf="mean", obc_method=:news, obc_irf_replications=4, obc_irf_drop=10)
    j = ix(nks, "R")
    @test dmax(vec(occ.irfs.R_e), ref[("e", "pos")].piecewise[:, j]) < 1e-15
    @test dmax(vec(occ.irfs_without_bounds.R_u), ref[("u", "pos")].linear[:, j]) < 1e-15
    @test occ.irfs_offsets.R_e == ref.offsets[("e", "pos")][j]
    mo = occ.moments
    @test mo.nobs == 120 && size(mo.var) == (nks.n, nks.n) && length(mo.binding_share) == 2 && length(mo.autocorr) == 5
    @test size(occ.simul.piecewise, 2) == nks.n
    @test refused(() -> run(NKS_TEXT * "occbin_setup;\nshocks(surprise);\nvar e; periods 1; values 2;\nend;\n" *
                            "options_.occbin.obc_irf_drop = 10;\noccbin_solver;\n"), "has no effect without")
end

@testset "estimation refuses the simulation options obc_linearisation and obc_pruning" begin
    for (line, val) in (("obc_linearisation", "'rss'"), ("obc_pruning", "'lan_meyer_gohde'"))
        m = irf_model(NKS_TEXT * "options_.occbin.obc_method = 'news';\noptions_.occbin.$line = $val;\n", "est_$line")
        @test refused(() -> JDyn._obc_est_settings(m, Dict{String,Any}()), "simulation options")
        @test JDyn._obc_est_settings(m, Dict{String,Any}(); method=:occbin).method == :occbin
    end
end

end

println("figures: ", join(["$k = $(round(v; sigdigits=2))" for (k, v) in sort(collect(FIG))], "; "))
