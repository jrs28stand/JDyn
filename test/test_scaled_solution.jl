# The first-order rules of badly scaled models (`_scale_system!`, perturbation.jl; default mode): equations and variables in other units give the same rules, and the error against
# high-precision arithmetic is of the size of rounding.
using Test, LinearAlgebra, Random
isdefined(@__MODULE__, :REF) || include("common.jl")
const SCC = JDyn.JDynCore

"Solution of A + B X + C X^2 = 0 with stable X, by cyclic reduction with 200 bits."
function exact_rule(A, B, C)
    setprecision(BigFloat, 200) do
        A0, A1, A2 = big.(A), big.(B), big.(C); Ah, a0 = copy(A1), copy(A0)
        for _ in 1:60
            F = lu(A1); X0, X2 = F \ A0, F \ A2
            A1, Ah = A1 - A0 * X2 - A2 * X0, Ah - A2 * X0
            A0, A2 = -A0 * X0, -A2 * X2
            min(maximum(abs, A0), maximum(abs, A2)) < 1e-45 && break
        end
        -(Ah \ a0)
    end
end

@testset "first-order rules do not depend on units" begin
    file = joinpath(mktempdir(), "rbc.mod")
    write(file, """
    var c k y z r i; varexo e u; parameters al be de rh; al=0.33; be=0.99; de=0.025; rh=0.95;
    model; 1/c=be/c(+1)*(1+r(+1)-de); r=al*exp(z)*k(-1)^(al-1); y=exp(z)*k(-1)^al; i=y-c+u; k=(1-de)*k(-1)+i; z=rh*z(-1)+e; end;
    steady_state_model; z=0; r=1/be-1+de; k=(r/al)^(1/(al-1)); y=k^al; i=de*k; c=y-i; end;
    shocks; var e; stderr 0.01; var u; stderr 0.01; end;
    stoch_simul(order=1, irf=0, noprint);
    """)
    m = with_logger(() -> JDyn.load(file), NullLogger())
    ys, ps = JDyn.steady_state(m)
    n = m.n_endo
    J = SCC.dynamic_jac(m, vcat(ys, ys, ys), SCC.exo_steady(m), ps, ys)
    A, B, C, D = J[:, 1:n], J[:, n+1:2n], J[:, 2n+1:3n], J[:, 3n+1:end]
    G, H, eig, ex = SCC.solve_linear_re(A, B, C, D)
    X = Float64.(exact_rule(A, B, C))
    @test maximum(abs, G - X) < 1e-12 * maximum(abs, X)
    @test SCC._scale_system!(hcat(A, B, C, D), collect(1:n), collect(1:n), collect(1:n)) === nothing                  # an ordinary model: not touched
    rng = Random.Xoshiro(1)
    for _ in 1:10
        r, s = Diagonal(10.0 .^ rand(rng, -6:6, n)), Diagonal(10.0 .^ rand(rng, -6:6, n))
        G2, H2, eig2, ex2 = SCC.solve_linear_re(r * A * s, r * B * s, r * C * s, r * D)
        back, H2 = s * G2 * inv(s), s * H2
        @test maximum(abs.(back - X) ./ max.(abs.(X), 1e-3 * maximum(abs, X))) < 1e-10
        @test maximum(abs.(H2 - H) ./ max.(abs.(H), 1e-3 * maximum(abs, H))) < 1e-10
        f(e) = sort(abs.(filter(x -> abs(x) < 1e3, e)))
        @test length(f(eig2)) == length(f(eig)) && maximum(abs, f(eig2) - f(eig)) < 1e-9
        @test size(ex2.gx) == size(ex.gx) && size(ex2.hx) == size(ex.hx) && ex2.sdim == ex.sdim
    end
end
