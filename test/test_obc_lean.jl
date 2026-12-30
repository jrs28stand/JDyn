# The simulation filters on the numbers they need only (JDynCore/src/obc_lean.jl) against the general code of obc_enkf.jl, and the parts of the particle filter that are
# kept by regime: random models like those of pydyn's tests/test_enkf_kernel.py, and the benchmark model of bench/filters.
using JDyn, Test, LinearAlgebra, Logging, Random, DelimitedFiles
const LJ = JDyn.JDynCore

"A small New Keynesian model with a bound (every variable in units of 1 / `unit`: coefficients of that size), `extra` further states with fixed coefficients (each one observed), and at will a second bound."
function lean_model(; extra=2, two=false, curved=false, bind="rn <= -0.004", relax="rn > -0.004", seed=1, unit=1.0)
    g = Xoshiro(seed)
    u(a, b) = round(a + (b - a) * rand(g); digits=3)
    x = join(("x$i" for i in 0:extra-1), " ")
    names = "y p r rn $x" * (two ? " z zn" : "")
    q = curved ? " + 0.3*y*x0 - 0.4*p^2" : ""
    s = "var $names; varexo ey ep er " * join(("e$i" for i in 0:extra-1), " ") * "; parameters k fp; k = 0.1; fp = 1.5;\nmodel;\n" *
        "y = 0.6*y(+1) + 0.35*y(-1) - (r - p(+1)) + ey$q;\np = 0.7*p(+1) + 0.25*p(-1) + k*y + ep$q;\nrn = 0.7*rn(-1) + 0.3*(fp*p + 0.125*y) + er;\n" *
        "[name='a', relax='ELB'] r = rn;\n[name='a', bind='ELB'] r = -0.004;\n"
    for i in 0:extra-1
        s *= "x$i = $(u(.1, .95))*x$i(-1) + $(u(-.5, .5))*y + $(u(-.3, .3))*r + $(u(-.3, .3) * (i > 0))*x$(max(i - 1, 0))(-1) + e$i" * (curved && isodd(i) ? " + 0.2*x$i^2" : "") * ";\n"
    end
    two && (s *= "zn = 0.5*zn(-1) + 0.4*x0 - 0.2*y;\n[name='b', relax='CAP'] z = zn;\n[name='b', bind='CAP'] z = 0.03;\n")
    if unit != 1
        i = findfirst("model;", s)[end]
        s = s[1:i] * replace(s[i+1:end], Regex("\\b(" * replace(names, " " => "|") * ")\\b(\\([+-]1\\))?") => v -> "($v*$unit)")
    end
    s *= "end;\noccbin_constraints; name 'ELB'; bind $bind; " * (isempty(relax) ? "" : "relax $relax;") * "\n" * (two ? "name 'CAP'; bind zn > 0.03; relax zn <= 0.03;\n" : "")
    s *= "end;\nsteady_state_model;\n" * join("$n = 0;\n" for n in split(names)) * "end;\nshocks; var ey; stderr 0.02; var ep; stderr 0.006; var er; stderr 0.003;" *
         join(" var e$i; stderr 0.01;" for i in 0:extra-1) * " end;\nvarobs y p r $x;\n"
    s *= "shocks; " * join("var $v; stderr $(0.01 / unit); " for v in split("y p r $x")) * "end;\nestimated_params; k, normal_pdf, 0.1, 0.02; fp, normal_pdf, 1.5, 0.1; end;\n"
    d = mktempdir()
    write(joinpath(d, "m.mod"), s)
    with_logger(() -> JDyn.load(joinpath(d, "m.mod")), NullLogger())
end
function lean_data(n, T=36)
    g = Xoshiro(101)
    Y = zeros(T + 1, n)
    for t in 2:T+1; Y[t, :] = 0.8 .* Y[t-1, :] .+ [0.025; 0.008; 0.008; fill(0.015, n - 3)] .* randn(g, n); end
    Y = Y[2:end, :]
    Y[T÷3+1:2T÷3, 1] .-= 0.05
    Y[T÷3+1:2T÷3, 3] .= -0.004 .+ 1e-5 .* randn(g, 2T ÷ 3 - T ÷ 3)
    Y[:, 3] = max.(Y[:, 3], -0.004)
    Y[rand(g, T, n) .< 0.1] .= NaN
    Y[T÷2, :] .= NaN
    Y
end
function lean_est(m, Y; kw...)
    with_logger(NullLogger()) do
        JDyn.Estimation(m; data=Y, nobs=size(Y, 1), first_obs=1, mode_compute=0, mh_replic=0, obc_method="news", kw...)
    end
end
"`f()` with the lean code and with the general one."
function both(f)
    a = f()
    LJ._SF_LEAN[] = false
    b = try; f(); finally; LJ._SF_LEAN[] = true; end
    a, b
end

const TH = [0.1, 1.5]
@testset "ensemble filter: lean and general, $(kw)" for kw in ((obc_formulation="lcp",), (obc_formulation="regime",), (obc_order=2, curved=true, obc_formulation="lcp"),
        (obc_order=2, curved=true, obc_formulation="regime", extra=4), (two=true, obc_formulation="regime"), (two=true, curved=true, obc_order=2, obc_formulation="regime"),
        (extra=8, obc_formulation="regime"), (extra=8, obc_enkf_orthogonal=false), (relax="", obc_formulation="regime"),
        (bind="2*rn + 0.004 <= rn", relax="rn/2 > -0.002", obc_formulation="regime"), (bind="abs(rn - 1) >= 1.004", relax="rn > -0.004", obc_formulation="regime"))
    spec = NamedTuple(k => v for (k, v) in pairs(kw) if k in (:extra, :two, :curved, :bind, :relax))
    opts = NamedTuple(k => v for (k, v) in pairs(kw) if !haskey(spec, k))
    m = lean_model(; spec...)
    e = lean_est(m, lean_data(length(m.varobs)); obc_filter="enkf", obc_enkf_members=150, opts...)
    for th in (TH, TH .* [1.3, 0.9], TH .* [0.5, 1.1])
        a, b = both(() -> JDyn.occbin_filter(e, th))
        @test maximum(abs, a.lik .- b.lik) < 1e-9 * max(1, maximum(abs, b.lik))
        @test maximum(abs, a.binding_share .- b.binding_share) < 1e-12 && maximum(b.binding_share) > 0.3
        @test a.failed_periods == b.failed_periods && a.near_singular == b.near_singular && isapprox(a.min_eig, b.min_eig; rtol=1e-6)
        @test getfield(a, :predicted) === nothing                                      # the means are found when they are read
        @test maximum(abs, a.predicted .- b.predicted) < 1e-9 && maximum(abs, a.filtered .- b.filtered) < 1e-9
    end
end

@testset "a condition that is not affine, and values at a tie, are tested as written" begin
    for (bind, relax, affine) in (("abs(rn - 1) >= 1.004", "rn > -0.004", false), ("rn <= -0.004", "rn > -0.004", true), ("rn^2 > 1", "rn^2 <= 1", false), ("exp(rn) < 0.996", "", false))
        m = lean_model(; bind=bind, relax=relax)
        rg = LJ.RegimeOBC(LJ.Occbin(m))
        c = LJ._affine_conditions(rg)
        @test (c !== nothing) == affine
        affine && @test length(c.f0) == 1 && c.fb == [1] && c.fr == [1] && c.sb == [1.0] && c.sr == [-1.0]
    end
    x = [-1e-20, 1.0, -1.0, NaN]; S = zeros(UInt64, 1)
    @test LJ._lean_signs!(S, 0, x, 0, 3, 1e-12) && S[1] == 0b101
    @test !LJ._lean_signs!(S, 0, x, 1, 2, 1e-12) && LJ._lean_signs!(S, 0, x, 2, 2, 1e-12)
end

@testset "projection from the normal equations" begin
    g = Xoshiro(2)
    centre(A) = A .- sum(A; dims=1) ./ size(A, 1)
    for (what, A) in ("plain" => randn(g, 200, 6), "a combination" => (B = randn(g, 200, 5); hcat(B, B * ones(5))), "zero rows" => hcat(randn(g, 200, 3), zeros(200, 2)),
                      "sizes" => randn(g, 200, 4) .* [1.0 1e-5 1e3 1.0], "weak direction" => (B = randn(g, 200, 4); hcat(B, B[:, 1] .+ 3e-3 .* randn(g, 200))),
                      "near the damping" => (B = randn(g, 200, 4); hcat(B, B[:, 1] .+ 3e-4 .* randn(g, 200))))
        Z = centre(randn(g, 200, 3))
        A = centre(A)
        V = LJ._sf_basis(permutedims(A))
        W = copy(Z)
        for _ in 1:2; W .-= V' * (V * W); end
        X = copy(Z)
        LJ._sf_project!(copy(A), X)
        @test maximum(abs, X .- W) < 1e-10
    end
end

@testset "the draws as one linear map" begin
    g = Xoshiro(5)
    centre(A) = A .- sum(A; dims=1) ./ size(A, 1)
    N, k = 200, 3
    for (what, A, there) in (("plain", randn(g, N, 6), true), ("a combination", (B = randn(g, N, 5); hcat(B, B * ones(5))), true), ("zero rows", hcat(randn(g, N, 3), zeros(N, 2)), true),
                             ("sizes", randn(g, N, 4) .* [1.0 1e-5 1e3 1.0], true), ("weak direction", (B = randn(g, N, 4); hcat(B, B[:, 1] .+ 3e-3 .* randn(g, N))), false))
        A, Z = centre(A), centre(randn(g, N, k))
        C = LJ._sf_combination(hcat(A, Z), size(A, 2))
        @test (C !== nothing) == there
        there || continue
        X = copy(Z)
        LJ._sf_project!(copy(A), X)
        w, E = eigen(Symmetric(X' * X ./ (N - 1)))
        U = hcat(A, Z) * C
        @test maximum(abs, U .- X * ((E ./ sqrt.(w)') * E')) < 1e-10
        @test maximum(abs, U' * U ./ (N - 1) - I) < 1e-12 && maximum(abs, (A ./ max.(sqrt.(sum(abs2, A; dims=1)), 1e-300))' * U) < 1e-10
    end
end

@testset "active set: the tolerance is relative to the largest gap" begin
    m = lean_model(; extra=2)
    ob = LJ.Occbin(m)
    h = LJ.obc_ho(ob; order=1, horizon=40, m_diagnostic=false)
    M, T, N = h.sys.M, h.nT, h.NR
    g = Xoshiro(9)
    Q = zeros(N, 200)                                                                  # gaps after random states and shocks, the bound binding in most of them
    for j in 1:200
        y1 = h.ghx * (0.04 .* randn(g, h.ns)) .+ h.ghu * (sqrt.(diag(h.Sigma)) .* 2 .* randn(g, h.nx))
        Q[:, j] = h.qc .+ h.Q1 * y1
    end
    Q[:, 1:2:end] .-= 0.3 .* maximum(abs, Q; dims=1)[:, 1:2:end]
    Q ./= minimum(maximum(abs, Q[1:T, :]; dims=1))                                      # (below a largest gap of 1 the tolerance stays absolute)
    solve_(q, tol=1e-10) = LJ.solve_active_set(M, q[1:T]; tol=tol)
    base = [solve_(Q[:, j]) for j in 1:200]
    @test count(r -> r[2] == :ok && any(>(0), r[1]), base) > 60
    st = h.cub
    w = LJ._LeanWork()
    for f in (1.0, 1e2, 1e4, 1e7)                                                      # the same problems in other units
        P = f .* Q
        Y, ok = zeros(T, 200), Vector{Bool}(undef, 200)
        LJ._cub_group!(st, M, st.Mscale, view(P, 1:T, :), T, 1e-10, Y, ok)
        same = true
        for j in 1:200
            y, s, _ = solve_(P[:, j])
            one_ = LJ._cub_point!(st, M, st.Mscale, P[:, j], T, 1e-10)
            same &= (s == :ok) == (base[j][2] == :ok) == ok[j] == one_
            s == :ok || continue
            same &= maximum(abs, y ./ f .- base[j][1]) < 1e-9 && maximum(abs, Y[:, j] .- y) < 1e-9 * f && maximum(abs, st.y .- y) < 1e-9 * f
            code = LJ._lean_lcp!(w, h, P[:, j]); e = w.e                                 # the bitwise search checks the rows beyond the horizon too
            beyond = minimum(P[T+1:N, j] .+ h.Mb * y; init=0.0) >= -1e-10 * maximum(abs, P[:, j])
            same &= code == 0 || (x = zeros(T); e === nothing || (x[e.ix] = w.x[1:length(e.ix)]); maximum(abs, x .- y) < 1e-7 * f)
            same &= !beyond || code == 1
        end
        @test same
        f == 1e7 && @test count(j -> solve_(P[:, j], 1e-10 / LJ._lcp_scale(P[1:T, j]))[2] == :ok, 1:200) < count(ok)      # what the absolute tolerance leaves open
    end
    @test LJ._lcp_scale([0.5, -0.2]) == 1 && LJ._lcp_scale([3.0, -7.0]) == 7 && LJ._lcp_scale([NaN, Inf]) == 1
end

@testset "particle filter: lean and general, $(kw)" for kw in ((obc_formulation="lcp",), (obc_formulation="regime",), (obc_order=2, curved=true, obc_formulation="lcp"),
        (obc_order=2, curved=true, obc_formulation="regime", extra=4), (extra=6, obc_formulation="regime"), (relax="", obc_formulation="regime"), (extra=2, obc_pf_filters=2),
        (bind="2*rn + 0.004 <= rn", relax="rn/2 > -0.002", obc_formulation="regime"), (bind="abs(rn - 1) >= 1.004", relax="rn > -0.004", obc_formulation="regime"))
    spec = NamedTuple(k => v for (k, v) in pairs(kw) if k in (:extra, :two, :curved, :bind, :relax))
    opts = NamedTuple(k => v for (k, v) in pairs(kw) if !haskey(spec, k))
    m = lean_model(; spec...)
    Y = lean_data(length(m.varobs))
    Y[1:6, 4] .= NaN; Y[20:24, 2] .= NaN                                                # look-ahead: a series that begins late, and a gap
    e = lean_est(m, Y; obc_filter="particle", obc_pf_particles=120, opts...)
    for th in (TH, TH .* [1.3, 0.9]), stretch in (false, true)
        a, b = both(() -> (l = stretch ? JDyn.occbin_filter(e, th) : (JDyn.log_likelihood(e, th); JDyn.obc_filter_result(e)); l))
        @test isapprox(a.LIK, b.LIK; atol=1e-7)
        for f in (:lik, :ess, :binding_share, :unguided, :shock_size)
            x, y = getfield(a, f), getfield(b, f)
            @test isnan.(x) == isnan.(y) && maximum(abs, replace(x .- y, NaN => 0.0)) < 1e-6 * max(1, maximum(abs, replace(y, NaN => 0.0)))
        end
        @test a.failed_periods == b.failed_periods && a.lumped == b.lumped
        haskey(spec, :bind) && startswith(spec.bind, "abs") || @test getfield(a, :later) !== nothing && getfield(b, :later) === nothing
        @test isequal(isnan.(a.filtered), isnan.(b.filtered)) && maximum(abs, replace(a.filtered .- b.filtered, NaN => 0.0)) < 1e-12        # found by the general code
    end
end

@testset "particle filter: threads of their own number their regimes, and forgotten factors" begin
    m = lean_model(; extra=4, curved=true)
    Y = lean_data(length(m.varobs)); Y[1:6, 4] .= NaN
    for order in (1, 2)
        e = lean_est(m, Y; obc_filter="particle", obc_pf_particles=400, obc_order=order, obc_formulation="regime")
        a = JDyn.log_likelihood(e, TH)
        tr = LJ._sim_problem(e, TH)
        f(nt) = (rows = LJ.sf_obs_rows(tr[1], e.obs_decl); c = LJ.obc_particle_filter(tr[1], tr[2], tr[3], tr[4]; particles=400, obs_rows=rows, threads=nt, means=false); c.LIK)
        base = f(1)
        @test isfinite(base)
        Threads.nthreads() > 1 && @test f(Threads.nthreads()) == base
        w = LJ._LEAN_LIMIT[]
        try
            LJ._LEAN_LIMIT[] = 20_000                                                   # forgets its factors all the time
            @test isapprox(f(1), base; atol=1e-9)
        finally
            LJ._LEAN_LIMIT[] = w
        end
    end
end

@testset "smoother: lean and general, $(kw)" for kw in ((obc_formulation="lcp",), (obc_formulation="regime",), (obc_order=2, curved=true, obc_formulation="regime"), (extra=6,),
        (obc_order=2, curved=true, obc_formulation="lcp"))
    spec = NamedTuple(k => v for (k, v) in pairs(kw) if k in (:extra, :curved))
    opts = NamedTuple(k => v for (k, v) in pairs(kw) if !haskey(spec, k))
    m = lean_model(; spec...)
    e = lean_est(m, lean_data(length(m.varobs)); obc_filter="enkf", obc_enkf_members=150, opts...)
    a, b = both(() -> JDyn.enkf_smoother_result(e, TH))
    for f in (:smoothed, :shocks, :smoothed_std, :shocks_std, :smoothed0, :piecewise)
        @test isapprox(getfield(a, f), getfield(b, f); atol=1e-6)
    end
    @test isapprox(a.updated, b.updated; atol=1e-10) && isapprox(a.filtered, b.filtered; atol=1e-10) && isapprox(a.filter.LIK, b.filter.LIK; atol=1e-9)
    sa, sb = a.filter.store, b.filter.store
    @test keys(sa) == keys(sb) && all(k -> maximum(t -> maximum(abs, sa[k][t] .- sb[k][t]), eachindex(sb[k])) < 1e-9, keys(sb))
    Xa, Ua, X0a = JDyn.enkf_smoother(a.filter); Xb, Ub, X0b = JDyn.enkf_smoother(b.filter)
    @test maximum(t -> maximum(abs, Xa[t] .- Xb[t]), eachindex(Xa)) < 1e-5 && maximum(t -> maximum(abs, Ua[t] .- Ub[t]), eachindex(Ua)) < 1e-5 && maximum(abs, X0a .- X0b) < 1e-5
end

@testset "the fast paths do not depend on the units of the variables (coefficients of 760,000)" begin
    u, Y = 7.6e5, lean_data(5)
    jac = -count(!isnan, Y) * log(u)
    for order in (1, 2), form in ("lcp", "regime")
        a, b = (lean_model(; curved=true, unit=x, bind="rn <= $(-0.004 / x)", relax="rn > $(-0.004 / x)") for x in (1.0, u))
        for (kw, tol) in (((obc_filter="enkf", obc_enkf_members=150), 1e-7), ((obc_filter="particle", obc_pf_particles=100), 1e-7))
            ea, eb = lean_est(a, Y; obc_order=order, obc_formulation=form, kw...), lean_est(b, Y ./ u; obc_order=order, obc_formulation=form, kw...)
            @test isapprox(JDyn.log_likelihood(ea, TH), JDyn.log_likelihood(eb, TH) + jac; atol=tol)
            @test getfield(JDyn.obc_filter_result(eb), :later) !== nothing                        # not the general code
        end
    end
    m = lean_model(; unit=u, bind="rn <= $(-0.004 / u)", relax="rn > $(-0.004 / u)")
    ob = LJ.Occbin(m)
    @test all(x -> x.reduced, LJ._occ_fast(ob).reg) && LJ._ivf_lean(LJ.news_filter_solver(ob; formulation=:regime)) !== nothing
end

@testset "one rule for the model and the effects of past news" begin
    # variables: a state, one that follows it, a measurement error (no state matters: exact zeros in the one, rounding in the other), a constant
    ghx, P = [0.9; 2.0; 0.0; 0.0;;], [0.9 0 0 0; 2.0 0 0 0; 1e-15 0 0 0; 1e-18 0 0 0]
    Gy, Go, sd = [0.5 0.0 1.0 0.0], [0.5 0.0 1.0 0.0], [1.0, 2.0, 0.1, 1e-17]
    ok(g, p, a, b, s) = LJ._one_rule(g, p, [1], a, b, [1:1], s)
    @test ok(ghx, P, Gy, Go, sd)
    bump(A, i, x) = (B = copy(A); B[i] += x; B)
    @test !ok(ghx, bump(P, 1, 1e-6), Gy, Go, sd) && !ok(ghx, bump(P, 3, 1e-9), Gy, Go, sd) && !ok(ghx, P, Gy, bump(Go, 1, 1e-6), sd)
    c = [1e-3, 7.6e5, 1e4, 1.0]                                                        # other units: the same answers
    v(g, p, a, b) = ok(c .* g ./ c[1], c .* p ./ c', a ./ c', b ./ c', c .* sd)
    @test v(ghx, P, Gy, Go) && !v(ghx, bump(P, 1, 1e-6), Gy, Go) && !v(ghx, bump(P, 3, 1e-9), Gy, Go) && !v(ghx, P, Gy, bump(Go, 1, 1e-6))
    # a model with measurement errors at order 2
    dir = joinpath(@__DIR__, "..", "bench", "filters"); d = mktempdir(); cp(joinpath(dir, "sw_fin_me.mod"), joinpath(d, "m.mod"))
    m = with_logger(() -> JDyn.load(joinpath(d, "m.mod")), NullLogger())
    e = lean_est(m, readdlm(joinpath(dir, "sw_fin_data.txt"))[1:20, :]; obc_filter="enkf", obc_formulation="regime", obc_order=2, obc_enkf_members=100)
    @test isfinite(JDyn.log_likelihood(e, [1.488, 0.0593, 0.05]))
    @test getfield(JDyn.obc_filter_result(e), :later) !== nothing
end

@testset "members without a solution" begin
    dir = joinpath(@__DIR__, "..", "bench", "filters")
    D = readdlm(joinpath(dir, "sw_fin_data.txt"))[1:40, :]
    d = mktempdir(); cp(joinpath(dir, "sw_fin_me.mod"), joinpath(d, "m.mod"))
    m = with_logger(() -> JDyn.load(joinpath(d, "m.mod")), NullLogger())
    th = [1.488, 0.0593, 0.05]
    e = lean_est(m, D; obc_filter="enkf", obc_formulation="regime", obc_enkf_members=200)
    a, b = both(() -> JDyn.occbin_filter(e, th))
    @test isapprox(a.LIK, b.LIK; atol=1e-9) && a.failed_periods == b.failed_periods && !isempty(a.failed_periods)
    @test !(getfield(a, :last_error) isa String)                                       # its linear programme has not been run yet
    @test a.last_error == b.last_error && occursin("obc_method = news", a.last_error)
    s = lean_est(m, D; obc_filter="enkf", obc_formulation="regime", obc_enkf_members=200, obc_enkf_max_failures=0.0)
    x, y = both(() -> (l = JDyn.log_likelihood(s, th); (l, s.last_info)))
    @test x == y && x[1] == -Inf && occursin("solver failed for more than 0 of 200 members", x[2])
    p = lean_est(m, D; obc_filter="particle", obc_formulation="regime", obc_pf_particles=150)
    a, b = both(() -> JDyn.log_likelihood(p, th))
    @test isapprox(a, b; atol=1e-8)
end
