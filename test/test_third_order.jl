# The solution of orders 2 and 3 by matrix products (default mode, src/third_order.jl) against Dynare's k-order library and dyn_second_order_solver.m, after pydyn's tests/test_third_order.py.
using Test; include("common.jl")
using Logging, Random
const TO = JDyn.JDynCore
# the capital of the last period in every equation of Euler type, two shocks that are correlated, a variable for each of Dynare's groups (static, predetermined, mixed, forward)
to_text(k) = """
@#define K = $k
var
@#for i in 1:K
 y@{i} c@{i} k@{i} z@{i} g@{i} r@{i}
@#endfor
;
varexo e u;
parameters al be de rho rhog sig phi;
al = 0.33; be = 0.99; de = 0.025; rho = 0.95; rhog = 0.8; sig = 2; phi = 0.4;
model;
@#for i in 1:K
  c@{i}^(-sig) = be*c@{i}(+1)^(-sig)*r@{i}(+1);
  r@{i} = al*exp(z@{i})*k@{i}(-1)^(al-1) + 1 - de;
  y@{i} = exp(z@{i})*k@{i}(-1)^al;
  k@{i} = y@{i} - c@{i} - 0.2*steady_state(y@{i})*exp(g@{i}) + (1-de)*k@{i}(-1) - phi/2*(k@{i}/k@{i}(-1)-1)^2*k@{i}(-1);
  z@{i} = rho/@{i}*z@{i}(-1) + 0.01*g@{1}(-1) + e + 0.3*u;
  g@{i} = rhog*g@{i}(-1) + u/@{i};
@#endfor
end;
steady_state_model;
@#for i in 1:K
  z@{i} = 0; g@{i} = 0; r@{i} = 1/be; k@{i} = ((1/be-1+de)/al)^(1/(al-1)); y@{i} = k@{i}^al; c@{i} = 0.8*y@{i} - de*k@{i};
@#endfor
end;
shocks; var e; stderr 0.01; var u; stderr 0.02; var e, u = 0.00005; end;
"""
function to_model(k; output="third")
    d = mktempdir(); write(joinpath(d, "m.mod"), to_text(k))
    with_logger(() -> JDyn.load(joinpath(d, "m.mod"); output=output), NullLogger())
end
function to_library(f)
    empty!(TO._KORDER_CACHE); TO._PRODUCTS[] = false
    try f() finally TO._PRODUCTS[] = true; empty!(TO._KORDER_CACHE) end
end
to_close(a, b, tol) = size(a) == size(b) && maximum(abs, a .- b; init=0.0) <= tol * max(maximum(abs, b; init=0.0), 1e-300)

if TO.korder_available()
    m = to_model(1)
    @testset "the library's solution, order $order, pruning $pruning" for order in (2, 3), pruning in (false, true)
        new = JDyn.k_order(m; order=order, pruning=pruning)
        old = to_library(() -> JDyn.k_order(m; order=order, pruning=pruning))
        @test Set(keys(new)) == Set(keys(old))
        for (k, v) in old
            v isa Array{Float64} ? (@test to_close(new[k], v, 1e-10)) : (@test new[k] == v)
        end
    end
    @testset "a larger model, 12 states" begin
        m4 = to_model(4)
        for order in (2, 3)
            new, old = JDyn.k_order(m4; order=order, pruning=true), to_library(() -> JDyn.k_order(m4; order=order, pruning=true))
            @test all(k -> !(old[k] isa Array{Float64}) || to_close(new[k], old[k], 1e-9), keys(old))
        end
        # order 2 without k_order_solver: Dynare's steps (dyn_second_order_solver.m) below 12 states and in Octave mode
        sol = JDyn.first_order(m4)
        a, b, c = TO.second_order_dynare(m4, sol), TO.second_order_dynare(m4, sol; route=:dynare), TO.second_order_dynare(m4, sol; route=:products)
        @test Set(keys(a)) == Set(keys(b)) && a["ghxx"] == c["ghxx"] != b["ghxx"]
        @test all(k -> to_close(a[k], b[k], 1e-10), ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "fuu"))
        @test to_close(a["_risk"][1], b["_risk"][1], 1e-12) && to_close(a["_risk"][2] * vec(m4.Sigma_e), b["_risk"][2] * vec(m4.Sigma_e), 1e-10)
        s1 = JDyn.first_order(m)
        @test TO.second_order_dynare(m, s1)["ghxx"] == TO.second_order_dynare(m, s1; route=:dynare)["ghxx"]
    end
    @testset "exact symmetry and exact multiples (Dynare's test files compare with isequal)" begin
        r = JDyn.k_order(m; order=3); ns, nu, n = size(r["ghx"], 2), size(r["ghu"], 2), size(r["ghx"], 1)
        X = reshape(r["ghxxx"], n, ns, ns, ns)
        @test X == permutedims(X, (1, 4, 2, 3)) == permutedims(X, (1, 3, 2, 4))
        @test r["g_0"] == reshape(r["ghs2"], :, 1) ./ 2 && r["g_1"] == hcat(r["ghx"], r["ghu"]) .+ hcat(r["ghxss"], r["ghuss"]) ./ 2
        at = [(a, b, c) for a in 1:ns+nu for b in a:ns+nu for c in b:ns+nu]
        @test all(j -> (t = at[j]; t[3] > ns || r["g_3"][:, j] == (1 / 6) .* r["ghxxx"][:, ((t[1]-1)*ns+t[2]-1)*ns+t[3]]), eachindex(at))
    end
    @testset "errors are the library's" begin
        p = copy(m.params); p[m.ip["rho"]] = 1.2                       # an explosive exogenous process
        ys, p = JDyn.steady_state(m; params=p)
        msg(f) = try f(); "" catch e; e isa TO.KOrderError ? e.msg : rethrow() end
        new = msg(() -> JDyn.k_order(m; order=3, ys=ys, params=p))
        @test new != "" && new == to_library(() -> msg(() -> JDyn.k_order(m; order=3, ys=ys, params=p)))
    end
end

@testset "contraction with $K indices" for K in (2, 3)
    rng = MersenneTwister(0); n, nz = 4, 6
    full, rows, cols, vals = zeros(n, ntuple(_ -> nz, K)...), Int[], Vector{Int}[], Float64[]
    perms = K == 2 ? ((1, 2), (2, 1)) : ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))
    for r in (1, 2, 4), c in unique(sort(rand(rng, 1:nz, K)) for _ in 1:5)         # equation 3 has none
        v = randn(rng); push!(rows, r); push!(cols, c); push!(vals, v)
        for p in perms; full[r, c[collect(p)]...] = v; end
    end
    z = [randn(rng, w, nz) .* (rand(rng, w, nz) .< 0.7) for w in (2, 3, 1)[1:K]]
    C = permutedims(reduce(hcat, cols))
    got = TO._Contraction(Val(K), rows, C, n)(vals, z...)
    want = K == 2 ? [sum(full[r, a, b] * z[1][i, a] * z[2][j, b] for a in 1:nz, b in 1:nz) for j in 1:3, i in 1:2, r in 1:n] :
           [sum(full[r, a, b, c] * z[1][i, a] * z[2][j, b] * z[3][k, c] for a in 1:nz, b in 1:nz, c in 1:nz) for k in 1:1, j in 1:3, i in 1:2, r in 1:n]
    @test size(got) == size(want) && maximum(abs, got .- want) < 1e-13
    @test TO._Contraction(Val(K), [rows; rows[1]], [C; C[1:1, end:-1:1]], n) === nothing               # an entry twice
    empty_ = TO._Contraction(Val(K), Int[], zeros(Int, 0, K), n)
    @test size(empty_(Float64[], z...)) == size(want)
end
