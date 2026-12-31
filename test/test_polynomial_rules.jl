# Decision rules of order 3 and higher in Julia (polynomial_rules.jl): against the sums written out, against Dynare's compiled routines where they are here,
# and runs of models in which no compiled library can be found.
isdefined(@__MODULE__, :REF) || include("common.jl")
using Random
const PR = JDyn.JDynCore

pr_sym(rng, n, d, k) = (A = randn(rng, k, ntuple(_ -> n, d)...); S = zero(A); ps = d == 1 ? [[1]] : d == 2 ? [[1, 2], [2, 1]] : [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]];
    for p in ps; S .+= permutedims(A, vcat(1, 1 .+ p)); end; S ./ length(ps))
pr_kron(v...) = reduce(kron, v)

@testset "products of the arguments and how often they stand in the sum" begin
    rng = Random.Xoshiro(3)
    for (N, K) in ((1, 4), (3, 3), (4, 5))
        s = PR._Monomials(N, K); y = randn(rng, N)
        z = PR._monomials!(zeros(s.len), s, y); w = PR._multiplicities(s)
        want, times, c = Float64[], Float64[], 0
        for d in 1:K
            t = sort!(unique(sort!(collect(I)) for I in vec([Tuple(i) for i in CartesianIndices(ntuple(_ -> N, d))])))
            append!(want, [prod(y[collect(i)]) for i in t])
            append!(times, [factorial(d) / prod(factorial(count(==(a), i)) for a in 1:N) for i in t])
            r = s.first[d]:s.first[d]+length(t)-1
            @test abs(sum(w[r] .* z[r]) - sum(y)^d) <= 1e-13 * sum(abs, w[r] .* z[r])
        end
        @test z ≈ want && w == times
    end
end

@testset "one step at order 3 against the sums written out" begin
    rng = Random.Xoshiro(4); m, n, q, N = 5, 3, 2, 300
    f2(A) = reshape(permutedims(A, (1, 3, 2)), m, :); f3(A) = reshape(permutedims(A, (1, 4, 3, 2)), m, :)
    xx, uu, xxx, uuu = pr_sym(rng, n, 2, m), pr_sym(rng, q, 2, m), pr_sym(rng, n, 3, m), pr_sym(rng, q, 3, m)
    sx, su = pr_sym(rng, n, 2, m), pr_sym(rng, q, 2, m)
    xxu = [sx[i, a, b] * (1 + k) for i in 1:m, a in 1:n, b in 1:n, k in 1:q]; xuu = [su[i, a, b] * (2 - k) for i in 1:m, k in 1:n, a in 1:q, b in 1:q]
    g = (ghx=randn(rng, m, n), ghu=randn(rng, m, q), ghxx=f2(xx), ghuu=f2(uu), ghxu=randn(rng, m, n * q), ghs2=randn(rng, m), ghxxx=f3(xxx), ghuuu=f3(uuu),
         ghxxu=f3(xxu), ghxuu=f3(xuu), ghxss=randn(rng, m, n), ghuss=randn(rng, m, q), steadystate=randn(rng, m))
    G = PR._order3_coefficients(g)
    Y, E = randn(rng, n, N), randn(rng, q, N)
    out = PR._order3_step!(zeros(m, N), G, g, Y, E)
    for j in (1, 256, 257, N)
        y, e = Y[:, j], E[:, j]
        @test out[:, j] ≈ g.steadystate + g.ghs2 / 2 + g.ghx * y + g.ghu * e + g.ghxx * kron(y, y) / 2 + g.ghuu * kron(e, e) / 2 + g.ghxu * kron(y, e) + g.ghxxx * pr_kron(y, y, y) / 6 +
            g.ghuuu * pr_kron(e, e, e) / 6 + g.ghxxu * pr_kron(y, y, e) / 2 + g.ghxuu * pr_kron(y, e, e) / 2 + g.ghxss * y / 2 + g.ghuss * e / 2 rtol = 1e-12
    end
    P = randn(rng, 3n, N); pr = zeros(3m, N)
    out = PR._order3_step_pruned!(zeros(m, N), pr, G, g, P, E)
    for j in (1, 256, 257, N)
        a, b, c, e = P[1:n, j], P[n+1:2n, j], P[2n+1:3n, j], E[:, j]
        l1 = g.ghx * a + g.ghu * e
        l2 = g.ghs2 / 2 + g.ghx * b + g.ghxx * kron(a, a) / 2 + g.ghuu * kron(e, e) / 2 + g.ghxu * kron(a, e)
        l3 = g.ghx * c + g.ghxx * kron(a, b) + g.ghxu * kron(b, e) + g.ghxxx * pr_kron(a, a, a) / 6 + g.ghuuu * pr_kron(e, e, e) / 6 + g.ghxxu * pr_kron(a, a, e) / 2 +
             g.ghxuu * pr_kron(a, e, e) / 2 + g.ghxss * a / 2 + g.ghuss * e / 2
        @test pr[:, j] ≈ vcat(l1, l2, l3) .+ repeat(g.steadystate, 3) rtol = 1e-12
        @test out[:, j] ≈ l1 + l2 + l3 + g.steadystate rtol = 1e-12
    end
    if PR.mex_available()
        r = PR.mex_call("local_state_space_iteration_3", 2, P, E, g.ghx, g.ghu, g.ghxx, g.ghuu, g.ghxu, reshape(g.ghs2, :, 1), g.ghxxx, g.ghuuu, g.ghxxu, g.ghxuu, g.ghxss, g.ghuss,
                        reshape(g.steadystate, :, 1), 1.0, true)
        @test r[1] ≈ out rtol = 1e-12
        @test r[2] ≈ pr rtol = 1e-12
    end
end

const PR_MOD = """
var c k a; varexo e u; parameters al be de rh; al=0.33; be=0.99; de=0.025; rh=0.9;
model; c^(-2)=be*c(+1)^(-2)*(al*exp(a(+1))*k^(al-1)+1-de); k=exp(a)*k(-1)^al-c+(1-de)*k(-1)+u; a=rh*a(-1)+e; end;
steady_state_model; a=0; k=((1/be-1+de)/al)^(1/(al-1)); c=k^al-de*k; end; steady;
shocks; var e; stderr 0.02; var u; stderr 0.05; end;
"""
"Runs `f` with a JDyn that finds none of the compiled libraries."
function pr_without_libraries(f)
    PR._NO_COMPILED[] = true
    try f() finally PR._NO_COMPILED[] = false end
end
pr_run(text; files=(), kw...) = mktempdir() do d
    write(joinpath(d, "m.mod"), text); foreach(((n, t),) -> write(joinpath(d, n), t), files)
    with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "m.mod"); plots=false, kw...), devnull), NullLogger())
end

@testset "simulation at orders 3 and 4 against k_order_simul" begin
    PR.mex_available() && PR.korder_available() && for order in (3, 4), pruning in (false, true)
        w = pr_run(PR_MOD * "stoch_simul(order=$order,irf=0,noprint$(pruning ? ",pruning" : ""));")
        dr = w.oo_.dr; m = w.model; c = PR.dr_ordering(m.lead_lag_incidence)[3]
        D = pruning ? dr["pruning"] : dr
        g = Dict{String,Any}("g_$i" => Matrix{Float64}(D["g_$i"]) for i in (pruning ? 1 : 0):order)
        ys = vec(Matrix{Float64}(reshape(dr["ys"], :, 1)))[Int.(vec(dr["order_var"]))]
        sh = [0.02, 0.05] .* randn(Random.Xoshiro(order), 2, 400)
        a = (order, Int(c.nstatic), Int(c.npred), Int(c.nboth), Int(c.nfwrd), 2, ys .* 1.01, sh, ys, g, pruning)
        x = PR._k_order_simul(a...)
        JDyn.set_octave_exact!(true)
        y = try PR._k_order_simul(a...) finally JDyn.set_octave_exact!(false) end
        @test size(x) == size(y) && maximum(abs, x .- y) < 1e-11
    end
end

@testset "order 3 without any compiled library: simulation, filters" begin
    sim = PR_MOD * "stoch_simul(order=3,irf=5,periods=300,noprint);"
    a = pr_run(sim); b = pr_without_libraries(() -> pr_run(sim))
    @test a.oo_.endo_simul == b.oo_.endo_simul && all(isfinite, b.oo_.endo_simul)
    c = vec(a.oo_.endo_simul[1, 1:60])
    data = "c\n" * join(c .+ 0.002 .* randn(Random.Xoshiro(1), 60), "\n") * "\n"
    est(f, pruning) = PR_MOD * "shocks; var c; stderr 0.002; end;\nvarobs c;\nestimated_params; rh, 0.9, normal_pdf, 0.9, 0.02; end;\n" *
        "estimation(order=3,datafile='d.csv',mh_replic=0,mode_compute=0,filter_algorithm=$f,number_of_particles=300,nograph,cova_compute=0$(pruning ? ",pruning" : ""));"
    for (f, p) in (("sis", false), ("sis", true), ("nlkf", false), ("gf", false))
        lp() = (w = pr_run(est(f, p); files=("d.csv" => data,)); e = w.state[:est_last].est; with_logger(() -> JDyn.log_posterior(e, e.x0), NullLogger()))
        x = pr_without_libraries(lp)
        @test isfinite(x) && x == lp()
    end
end
