# Look-ahead of the particle filter for models with a bound (JDynCore/src/obc_ahead.jl, option obc_pf_look_ahead, docs/OBC_PARTICLE.md): the port of
# pydyn's tests/test_obc_ahead.py, plus equality with pydyn given its random draws (obc/filters/make_ahead_refs.py).
include(joinpath(@__DIR__, "obc", "filters", "common_filters.jl"))
using Statistics

pf(tr, rows, Y, R; kw...) = JDyn.obc_particle_filter(tr, Y, R, ones(1, 1); obs_rows=rows, kw...)
const AHREF = matread(joinpath(FDIR, "pf_ahead.mat"))
const MANY2 = load_copy(joinpath(FDIR, "many_k2.mod"))
_mat(x) = x isa AbstractMatrix ? Matrix{Float64}(x) : reshape(_vec(x), :, 1)
_cube(x, T) = reshape(Float64.(x), size(x, 1), size(x, 2), T)

"The transition of pydyn's linear test model (`MANY2` or `many_model(K)`) and its observed rows."
function many_transition(m, order; kw...)
    ob = JDyn.Occbin(m)
    f, _ = JDyn._resolve_formulation(ob, :auto)
    h = f == :regime ? JDyn.obc_ho_regime(ob; order=order) : JDyn.obc_ho(ob; order=order, m_diagnostic=false)
    tr = JDyn.NewsTransition(h; kw...)
    tr, JDyn.sf_obs_rows(tr, [m.ie[v] for v in m.varobs])
end

"(transition, data, H, Sigma_e, observed rows) of a case of make_ahead_refs.py."
function ahead_case(tag, r)
    order = Int(r["order"])
    Y, R = _mat(r["Y"]), _mat(r["R"])
    if startswith(tag, "many")
        tr, rows = many_transition(MANY2, order; obc_burnin=Int(r["obc_burnin"]), initial_scale=Float64(r["scale"]))
        Q = Matrix{Float64}(I, tr.h.nx, tr.h.nx)
    elseif startswith(tag, "nk_")
        tr, rows = nk_transition(order; form=Symbol(split(tag, "_")[3]))
        Q = ones(1, 1)
    else
        e, th = nkm_est(24; obc_filter="particle", obc_method="news", obc_order=order, obc_formulation=String(split(tag, "_")[3]))
        tr, _, _, Q, _ = JDyn._sim_problem(e, th)
        rows = JDyn.sf_obs_rows(tr, e.obs_decl)
    end
    order == 2 && (tr.burnin = Int(r["nburn"]))
    tr, Y, R, Q, rows
end

function ahead_draws(d, T)
    b, eta, chi = d["burnin"], d["eta"], d["chi"]
    N = size(chi, 1)
    b = reshape(Float64.(b), :, N, length(b) ÷ (N * size(b, 1)))
    eta = reshape(Float64.(eta), :, N, T)
    u0, u1 = _vec(d["u0"]), _vec(d["u1"])
    JDyn.InjectedDraws(N=N, initial=reshape(Float64.(d["initial"]), :, N), burnin=Dict(t - 1 => b[:, :, t] for t in axes(b, 3)),
                       pf=Dict(t - 1 => (u0[t], eta[:, :, t], Float64.(chi[:, t]), u1[t]) for t in 1:T))
end
windows_of(x) = isempty(x) ? Tuple{Int,Int}[] : (m = reshape(Float64.(x), :, 2); [(Int(m[i, 1]) + 1, Int(m[i, 2]) + 1) for i in axes(m, 1)])
gap_of(a, b) = maximum(((isfinite(x) && isfinite(y)) ? abs(x - y) : (isequal(x, y) || x === y ? 0.0 : Inf)) for (x, y) in zip(vec(a), vec(b)); init=0.0)

@testset "look-ahead: psi and the filter equal pydyn's given the same draws" begin
    worst = Dict("psi" => 0.0, "likelihood" => 0.0, "states" => 0.0, "ess" => 0.0)
    for tag in sort!(collect(keys(AHREF)))
        r = AHREF[tag]
        tr, Y, R, Q, rows = ahead_case(tag, r)
        T = size(Y, 2)
        psi = r["psi"]
        a = JDyn._ahead(tr, Y, R, rows)
        @test (a === nothing) == (Int(psi["n"]) == 0)
        if a !== nothing
            @test a.gap == Int(psi["gap"]) && a.windows == windows_of(psi["windows"])
            @test Set("t$t" for t in 0:T if a.at[t+1] !== nothing) == Set(keys(psi["at"]))
            for (k, v) in psi["at"]
                q = a.at[parse(Int, k[2:end])+1]
                C, V, y = reshape(_vec(v["C"]), size(q.C)), reshape(_vec(v["V"]), size(q.V)), _vec(v["y"])
                d = max(maximum(abs, q.C .- C) / max(1, maximum(abs, C)), maximum(abs, q.V .- V) / maximum(abs, V), maximum(abs, q.y .- y) / max(1, maximum(abs, y)),
                        abs(q.blind - v["blind"]), abs(q.flat - v["flat"]), abs(q.logdet - v["const"]))
                worst["psi"] = max(worst["psi"], d)
                @test d < 1e-9
            end
        end
        run_ = r["run"]
        d = same_start(ahead_draws(run_["draws"], T), tr)
        for (name, kw) in ("on" => (;), "off" => (look_ahead=false,), "pre" => (presample=3,), "fast" => (periods=false,))
            q = run_[name]
            s = JDyn.obc_particle_filter(tr, Y, R, Q; particles=d.N, obs_rows=rows, draws=d, guided_start=true, kw...)
            dl = max(abs(-s.LIK - q["loglik"]), gap_of(-s.lik, _vec(q["lik"])), gap_of(s.binding_share, _vec(q["share"])))
            total = permutedims(JDyn.sf_total(tr, permutedims(s.filtered)))
            ds = gap_of(total, q["total"])
            de = max(gap_of(s.ess, _vec(q["ess"])), gap_of(s.shock_size, _vec(q["shock"])), gap_of(s.unguided, _vec(q["unguided"])))
            worst["likelihood"] = max(worst["likelihood"], dl); worst["states"] = max(worst["states"], ds); worst["ess"] = max(worst["ess"], de)
            ok = dl < 1e-7 && ds < 1e-7 && de < 1e-6
            ok || println("  ", tag, " ", name, ": ", (dl, ds, de), " LIK ", -s.LIK, " pydyn ", q["loglik"])
            @test ok
            @test s.lumped == windows_of(q["lumped"])
        end
    end
    println("  largest differences from pydyn: ", worst)
end

# ------------------------------------------------------------------------------------------------ the linear model, where the answer is known
"pydyn's test model: 2 K + 1 states near a unit root and K + 2 observed series; the bound is out of reach."
function many_model(K)
    names(p) = join(("$p$i" for i in 1:K), " ")
    all_ = split("pi y r rn " * names("x") * " " * names("w") * " " * names("o"))
    text = """
var $(join(all_, " ")); varexo $(names("e")) $(names("v")) er; parameters rho; rho = 0.8;
model;
y = y(+1) - (r - pi(+1)) + 0.1*x1; pi = 0.99*pi(+1) + 0.1*y + 0.02*x$(min(K, 2)); rn = rho*r(-1) + 0.2*(1.5*pi+0.5*y) + 0.1*er;
[name='rule', relax='zlb'] r = rn;
[name='rule', bind='zlb'] r = -1000000.0;
$(join("x$i = 0.985*x$i(-1) + e$i; w$i = 0.99*w$i(-1) + 0.5*v$i; o$i = x$i + 0.3*x$(i%K+1) + 0.5*w$i + 0.2*pi;\n" for i in 1:K))end;
occbin_constraints; name 'zlb'; bind rn<-1000000.0; relax rn>-1000000.0; end;
steady_state_model; $(join("$v=0; " for v in all_))end;
shocks; $(join("var $v; stderr 1; " for v in split(names("e") * " " * names("v") * " er")))end;
varobs r y $(names("o")); estimated_params; rho, beta_pdf, 0.8, 0.04; end;
"""
    f = joinpath(mktempdir(), "many.mod")
    write(f, text)
    with_logger(() -> JDyn.load(f), NullLogger())
end
const MANY10 = many_model(10)

"(transition, observed rows, data, H) with data simulated from the model."
function many_problem(m, T, order=1; seed=4, c=0.0, kw...)
    tr, rows = many_transition(m, order; kw...)
    rng = Xoshiro(seed)
    X, Y = zeros(JDyn.sf_dim(tr), 1), zeros(length(rows), T)
    for t in 1:200+T
        X = JDyn.sf_step(tr, X, randn(rng, tr.h.nx, 1))[1]
        t > 200 && (Y[:, t-200] = X[rows, 1])
    end
    v = [0.01 * sum(abs2, y .- mean(y)) / T + 1e-4 for y in eachrow(Y)]
    R = [i == j ? v[i] : c * sqrt(v[i] * v[j]) for i in eachindex(v), j in eachindex(v)]
    tr, rows, Y .+ cholesky(Symmetric(R)).L * randn(rng, size(Y)...), R
end
cut(Y, parts...) = (Z = copy(Y); foreach(p -> Z[p...] .= NaN, parts); Z)
many_filter(tr, rows, Y, R; kw...) = JDyn.obc_particle_filter(tr, Y, R, Matrix{Float64}(I, tr.h.nx, tr.h.nx); obs_rows=rows, guided_start=true, check=false, kw...)

"log p(y_t | y_1..t-1) of the linear model (Kalman filter)."
function kalman_periods(tr, rows, Y, R; scale=1.0)
    h = tr.h
    r = rows .- (tr.blocks - 1) * h.n
    F, G, Z, Zu = h.ghxs, h.ghus, h.ghx[r, :], h.ghu[r, :]
    P, a = scale^2 .* (F * tr.P0s * F' .+ G * G'), zeros(h.ns)
    map(1:size(Y, 2)) do t
        o = findall(isfinite, Y[:, t])
        ll = 0.0
        if isempty(o)
            a, P = F * a, F * P * F' .+ G * G'
        else
            S, v = Symmetric(Z[o, :] * P * Z[o, :]' .+ Zu[o, :] * Zu[o, :]' .+ R[o, o]), Y[o, t] .- Z[o, :] * a
            C = F * P * Z[o, :]' .+ G * Zu[o, :]'
            ll = -0.5 * (dot(v, S \ v) + logdet(2pi * S))
            a, P = F * a .+ C * (S \ v), F * P * F' .+ G * G' .- C * (S \ C')
        end
        P = (P .+ P') ./ 2
        ll
    end
end

@testset "look-ahead: psi is the conditional density of the late values" begin
    # against the joint normal law of all later data given the states of period t0, with correlated measurement errors
    tr, rows, Y, R = many_problem(MANY2, 9; c=0.4)
    Y = cut(Y, (:, 1:2), (3, 1:5), (4, 5:7), (1, 7:7))
    a = JDyn._ahead(tr, Y, R, rows; eps=0.0)
    @test a.gap == 2 && a.windows == [(1, 8)] && [t for t in 0:9 if a.at[t+1] !== nothing] == 0:7
    h, T = tr.h, size(Y, 2)
    r = rows .- (tr.blocks - 1) * h.n
    Z, Zu, F, G = h.ghx[r, :], h.ghu[r, :], h.ghxs, h.ghus
    X = JDyn.sf_initial(tr, JDyn.FilterDraws(3, :random, false, 0))
    pend = Dict(0 => [3], 1 => [3], 2 => [3], 3 => [3], 4 => [3], 5 => [3, 4], 6 => [4], 7 => [1, 4])
    k = h.nx
    for (t0, want) in pend, n in 1:3
        at = [(i, t) for t in t0+1:T for i in axes(Y, 1) if isfinite(Y[i, t])]
        A, m = zeros(length(at), k * (T - t0)), zeros(length(at))
        for (q, (i, t)) in enumerate(at)
            lag = Z[i:i, :]
            for j in t:-1:t0+1
                A[q, (j-t0-1)*k+1:(j-t0)*k] = j == t ? Zu[i, :] : vec(lag * G)
                j < t && (lag = lag * F)
            end
            m[q] = (lag*(X[a.rows, n].-a.mean))[1]
        end
        S = A * A' .+ [s == t ? R[i, j] : 0.0 for (i, t) in at, (j, s) in at]
        y = [Y[i, t] for (i, t) in at] .- m
        arrive = Dict(j => minimum(s for (b, s) in at if b == j) for j in want)
        late = [q for (q, (j, s)) in enumerate(at) if j in want && arrive[j] == s]
        other = [q for (q, (j, s)) in enumerate(at) if !(j in want) && s <= maximum(values(arrive))]
        lp(ix) = isempty(ix) ? 0.0 : -0.5 * (dot(y[ix], Symmetric(S[ix, ix]) \ y[ix]) + logdet(2pi * Symmetric(S[ix, ix])))
        @test JDyn._ahead_logpsi(a, t0, X)[n] ≈ lp(vcat(late, other)) - lp(other) rtol = 1e-7 atol = 1e-7
    end
end

@testset "look-ahead: nothing pending, nothing changes (bit for bit)" begin
    tr, rows, Y, R = many_problem(MANY2, 8)
    for Z in (Y, cut(Y, (:, 1:2)), cut(Y, (2, 6:8)), cut(Y, (:, 4:5))), pre in (0, 3)
        @test JDyn._ahead(tr, Z, R, rows) === nothing
        a, b = [many_filter(tr, rows, Z, R; particles=60, seed=1, presample=pre, look_ahead=v) for v in (true, false)]
        @test a.LIK === b.LIK && all(getfield(a, f) == getfield(b, f) for f in (:lik, :filtered, :ess, :shock_size, :binding_share))
    end
end

@testset "look-ahead: periods without data add nothing" begin
    tr, rows, Y, R = many_problem(MANY2, 12)
    for i in (3:4, 3:8)
        Z = cut(Y, (3, i), (:, 5:7))
        a = JDyn._ahead(tr, Z, R, rows)
        @test a.windows == [(3, max(8, last(i) + 1))]
        r = many_filter(tr, rows, Z, R; particles=200)
        @test all(==(0), r.lik[5:7]) && all(isfinite, r.lik)
    end
end

@testset "look-ahead: 8 of 12 series begin in period 11, order $order" for order in (1, 2)
    tr, rows, Y, R = many_problem(MANY10, 14, order)
    Y = cut(Y, (3:10, 1:10))
    exact = kalman_periods(tr, rows, Y, R)
    new, old = [[many_filter(tr, rows, Y, R; particles=400, seed=s, look_ahead=v) for s in 0:3] for v in (true, false)]
    err = reduce(hcat, [-r.lik .- exact for r in new])
    println("  errors with: ", round.(vec(sum(err; dims=1)); digits=2), ", without: ", round.([-r.LIK - sum(exact) for r in old]; digits=1))
    @test maximum(abs, sum(err; dims=1)) < 3 && mean(-r.LIK for r in old) - sum(exact) < -6
    @test sqrt(maximum(mean(abs2, err; dims=2))) < 1.5                          # every period's term, not only their sum
end

@testset "look-ahead: presample, terms by period, one run or two" begin
    tr, rows, Y, R = many_problem(MANY2, 12)
    Y = cut(Y, (2:3, 1:6), (4, 8:9))
    exact = kalman_periods(tr, rows, Y, R)
    @test JDyn._ahead(tr, Y, R, rows).windows == [(1, 7), (8, 10)]
    for pre in (0, 3, 6, 7, 8, 10)
        full, fast = [[many_filter(tr, rows, Y, R; particles=400, seed=s, presample=pre, periods=v) for s in 0:2] for v in (true, false)]
        for (a, b) in zip(full, fast)
            @test a.LIK ≈ sum(a.lik[pre+1:end]) atol = 1e-10
            @test a.LIK ≈ b.LIK atol = 1e-9
        end
        @test abs(mean(-a.LIK for a in full) - sum(exact[pre+1:end])) < 1
    end
    r = many_filter(tr, rows, Y, R; particles=100, periods=false, check=true)
    @test all(isnan, r.lik[1:7]) && all(isfinite, r.lik[11:end]) && isfinite(r.LIK) && r.lumped == [(1, 7), (8, 10)]
end

const PATTERNS = ("late" => [(2:3, 1:4)], "gap" => [(2:4, 4:6)], "empty first" => [(:, 1:2), (3:4, 1:5)], "often" => [(3, [1, 2, 4, 5, 7, 8]), (1, 5:6), (:, 4:4)])
unbiased(x) = (r = exp.(x); abs(mean(r) - 1) < 4 * std(r) / sqrt(length(r)))

@testset "look-ahead: unbiased without the bound, order $order $(isempty(kw) ? "" : string(kw))" for (order, kw) in ((1, (;)), (2, (;)), (1, (initial_scale=0.4,)))
    tr, rows, Y, R = many_problem(MANY2, 9, order; c=0.3, kw...)
    for (name, parts) in PATTERNS
        Z = cut(Y, parts...)
        L = sum(kalman_periods(tr, rows, Z, R; scale=get(kw, :initial_scale, 1.0)))
        x = [-many_filter(tr, rows, Z, R; particles=30, seed=s, periods=false).LIK - L for s in 0:199]
        @test unbiased(x) && std(exp.(x)) < 1.5
    end
end

@testset "look-ahead: with a burn-in" begin                     # the start ignores the data, psi still weights it
    tr, rows, Y, R = many_problem(MANY2, 9; obc_burnin=2)
    Y = cut(Y, (2:3, 1:4))
    L = sum(kalman_periods(tr, rows, Y, R))
    new, old = [[-many_filter(tr, rows, Y, R; particles=60, seed=s, look_ahead=v).LIK - L for s in 0:199] for v in (true, false)]
    @test unbiased(new) && mean(new) > mean(old)
end

@testset "look-ahead: unbiased at the bound, order $order $form" for (order, form) in ((1, :lcp), (2, :lcp), (2, :regime))
    tr, rows = nk_transition(order; form=form)
    Y, R, B = simulate_transition(tr, rows, 7, 400, 0.01)
    at = [t for t in 6:380 if all(B[t-1:t+2])]
    Y = Y[:, at[length(at)÷2]:end][:, 1:10]
    for parts in ([(1, 1:4)], [(2, 1:4)], [(2, 4:6)], [(:, 1:1), (2, 1:5)])
        Z = cut(Y, parts...)
        L = exact_nk(tr, rows, Z, R)
        x = [-pf(tr, rows, Z, R; particles=40, seed=s, guided_start=true, periods=false, check=false).LIK - L for s in 0:199]
        @test unbiased(x) && std(exp.(x)) < 0.5
    end
end

@testset "look-ahead: threads give the same numbers" begin
    tr, rows, Y, R = many_problem(MANY2, 9)
    a, b = [many_filter(tr, rows, cut(Y, (2:3, 1:4)), R; particles=400, threads=n) for n in (1, 4)]
    @test a.LIK === b.LIK && a.lik == b.lik && a.filtered == b.filtered
end

@testset "obc_pf_look_ahead in the estimation" begin
    D = copy(NKMDATA[1:40, :])
    D[1:12, 1] .= NaN
    base = (data=D, obc_filter="particle", obc_method="news", obc_order=1, obc_pf_particles=200)
    a, th = nkm_est(40; base...)
    b, _ = nkm_est(40; base..., obc_pf_look_ahead=false)
    @test JDyn.obc_settings(a).sim.pf.look_ahead && !JDyn.obc_settings(b).sim.pf.look_ahead
    ra, rb = JDyn.occbin_filter(a, th), JDyn.occbin_filter(b, th)
    @test JDyn.log_likelihood(a, th) ≈ -ra.LIK atol = 1e-9
    @test all(isnan, JDyn.obc_filter_result(a).lik[1:13]) && all(isfinite, ra.lik) && all(isfinite, ra.filtered)
    @test JDyn.log_likelihood(b, th) == -rb.LIK != -ra.LIK && abs(ra.LIK - rb.LIK) < 3
    @test sum(JDyn.log_likelihood_contributions(a, th)) ≈ -ra.LIK atol = 1e-9
    c, _ = nkm_est(40; base..., obc_pf_filters=2)
    @test JDyn.log_likelihood(c, th) ≈ -JDyn.occbin_filter(c, th).LIK atol = 1e-9
    @test occursin("look_ahead", errmsg(() -> nkm_est(40; base..., obc_pf_look_ahead="perhaps")))
    lines = "options_.occbin.obc_filter = 'particle';\noptions_.occbin.obc_method = 'news';\noptions_.occbin.obc_pf_look_ahead = false;\noptions_.occbin.obc_pf_filters = 2;\n"
    n, _ = nkm_est(40; data=D, model=with_native(lines))
    @test !JDyn.obc_settings(n).sim.pf.look_ahead && JDyn.obc_settings(n).sim.pf.filters == 2
    @test occursin("obc_pf_look_ahead", errmsg(() -> nkm_est(40; data=D, obc_pf_look_ahead=true, obc_filter="inversion")))
end

@testset "obc_pf_look_ahead through dynare()" begin
    d = mktempdir()
    D = copy(NKMDATA[1:40, :])
    D[1:12, 1] .= NaN
    open(joinpath(d, "late.csv"), "w") do io
        println(io, "yg,inom,pi")
        foreach(r -> println(io, join(r, ",")), eachrow(D))
    end
    src = read(NKM_FILE, String)
    src = src[1:first(findfirst("occbin_setup(likelihood", src))-1]
    src = replace(src, "        varphip,," => join("        stderr $v, $x,,,inv_gamma_pdf,$x,$x;\n" for (v, x) in (("yg", 0.001), ("inom", 0.0003), ("pi", 0.0005))) * "        varphip,,")
    function run_(line)
        write(joinpath(d, "l.mod"), src * "options_.occbin.obc_filter = 'particle';\noptions_.occbin.obc_method = 'news';\noptions_.occbin.obc_pf_particles = 100;\n" * line *
                                    "estimation(datafile='late.csv', mode_compute=0, nobs=40, first_obs=1, mh_replic=0, plot_priors=0, nograph);\n")
        ws = with_logger(() -> cd(() -> JDyn.dynare("l.mod"), d), NullLogger())
        e = ws.state[:est_last].est
        e, JDyn.log_likelihood(e, e.x0)
    end
    (a, la), (b, lb), (c, lc) = run_(""), run_("options_.occbin.obc_pf_look_ahead = false;\n"), run_("options_.occbin.obc_pf_filters = 2;\n")
    @test JDyn.obc_settings(a).sim.pf.look_ahead && !JDyn.obc_settings(b).sim.pf.look_ahead && JDyn.obc_settings(c).sim.pf.filters == 2
    @test all(isfinite, (la, lb, lc)) && allunique((la, lb, lc))
    @test JDyn.obc_filter_result(a).lumped == [(1, 13)] && isempty(JDyn.obc_filter_result(b).lumped) && length(JDyn.obc_filter_result(c).filters) == 2
    @test occursin("obc_pf_look_ahead", errmsg(() -> run_("options_.occbin.obc_pf_look_ahead = 'perhaps';\n")))
end
