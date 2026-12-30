# What the code does differently on a model with more than a hundred variables (30 December 2026): the Lyapunov equation with complex eigenvalues, the basis of the lean ensemble
# filter from cross products, OccBin's rules by LAPACK, their exactness where the equations differ in size, and the arrays that one likelihood hands to the next.
using Test; include("common.jl")
using Random, LinearAlgebra
const LC = JDyn.JDynCore
bench_ob() = (d = mktempdir(); cp(joinpath(@__DIR__, "..", "bench", "filters", "sw_fin_me.mod"), joinpath(d, "m.mod")); LC.Occbin(JDyn.load(joinpath(d, "m.mod"))))

@testset "Lyapunov equation, complex pairs" begin
    rng = MersenneTwister(1)
    for n in (2, 3, 5, 12, 40, 90), rep in 1:3
        A = randn(rng, n, n); A .*= 0.98 / maximum(abs, eigvals(A)); Q = randn(rng, n, n); Q = Q * Q'
        x, u = LC.lyapunov_symm(A, Q)
        @test size(u, 2) == 0 || isempty(u)
        @test maximum(abs, x - A * x * A' - Q) < 1e-12 * n * maximum(abs, x)
        n <= 12 && @test x ≈ reshape((I - kron(A, A)) \ vec(Q), n, n) rtol = 1e-10
    end
    # pairs close to two equal real eigenvalues, near zero, and near the unit circle
    for (re, im_) in ((0.5, 1e-1), (0.5, 1e-4), (0.5, 1e-7), (0.5, 1e-9), (1e-9, 1e-9), (0.0, 0.7), (0.0, 0.999), (0.9, 0.42)), skew in (1.0, 50.0)
        S = zeros(4, 4); S[1:2, 1:2] = [re im_*skew; -im_/skew re]; S[3:4, 3:4] = [0.3 0.2; -0.2 0.3]; S[1:2, 3:4] = [0.1 0.4; -0.3 0.2]
        O = Matrix(qr(randn(rng, 4, 4)).Q); A = O * S * O'; Q = Matrix(1.0I, 4, 4)
        x, _ = LC.lyapunov_symm(A, Q)
        @test x ≈ reshape((I - kron(big.(A), big.(A))) \ vec(big.(Q)), 4, 4) rtol = 1e-9
    end
end

@testset "basis from cross products" begin
    rng = MersenneTwister(2)
    for least in (1e-2, 1e-4, 1e-6)
        U = Matrix(qr(randn(rng, 120, 12)).Q); s = [10.0^(log10(least) * (j - 1) / 11) for j in 1:12]
        B = U * Diagonal(s) * Matrix(qr(randn(rng, 12, 12)).Q)'; B ./= sqrt.(sum(abs2, B; dims=1))
        V, W = LC._sf_basis(permutedims(B)), LC._sf_basis_by_row(B, B'B)
        @test size(V, 1) == size(W, 2)
        # directions of relative variance 1e-12 are known to 1e-4 from the cross products, and the damping has already taken their weight to 1e-10
        @test norm(V' * V - W * W') < (least < 1e-5 ? 1e-7 : 1e-9)
    end
end

@testset "rules by LAPACK, and the size of the equations" begin
    old = LC._FAST_BLAS[]
    ob = bench_ob()
    try
        for spread in (false, true)
            rules = map((10^6, 1)) do least
                LC._FAST_BLAS[] = least
                delete!(ob.extra, :fast); f = LC._occ_fast(ob)
                r = [exp2(isodd(i) ? 0 : 18) for i in 1:f.n]           # half of the equations in other units
                spread && for c in eachindex(f.reg); m = f.reg[c]; f.reg[c] = LC._FastMats(r .* m.B, r .* m.Af, r .* m.X0, f.sc, f.oc, f.need); end
                id = 0
                out = Matrix{Float64}[]
                for _ in 1:12; id = LC._fast_child(f, id, 1); push!(out, copy(LC._fast_rule(f, id))); end
                f, out
            end
            f = rules[1][1]
            A0, B, Af, X, C0 = map(m -> big.(m), LC.regime_matrices(ob, (true,)))
            P, C = big.(ob.P), zeros(BigFloat, f.n)
            for t in 1:12
                M = lu(B + Af * P); C = -(M \ (C0 + Af * C)); R = -(M \ X); P = -(M \ A0)
                E = Float64.(hcat(P[:, f.sc], R, C)); size_ = maximum(abs, E; dims=2)
                for (_, out) in rules; @test maximum(abs.(out[t] - E) ./ max.(size_, 1e-12)) < 1e-10; end
            end
        end
    finally
        LC._FAST_BLAS[] = old; delete!(ob.extra, :fast)
    end
end

@testset "arrays handed on" begin
    ob = bench_ob()
    tree() = (f = LC._occ_fast(ob); id = 0; for _ in 1:12; id = LC._fast_child(f, id, 1); end; (copy(f.W), copy(f.L), copy(f.E), copy(LC._fast_rule(f, id))))
    a = tree()
    f = LC._occ_fast(ob)
    LC._fast_release!(ob)
    @test !haskey(ob.extra, :fast) && isempty(f.W)
    n = length(LC._FAST_SPARE)
    @test n >= 1
    foreach(v -> fill!(v, NaN), LC._FAST_SPARE[end])                  # whatever an earlier likelihood left there
    b = tree()
    @test length(LC._FAST_SPARE) == n - 1
    @test all(map(isequal, a, b))
    LC._fast_release!(ob); LC._fast_release!(ob)                      # the second time there is nothing to give
    @test length(LC._FAST_SPARE) == n
end

@testset "the large test model" begin
    include(joinpath(@__DIR__, "..", "bench", "filters", "make_big.jl"))
    d = mktempdir(); Base.invokelatest(make_big, d)
    m = JDyn.load(joinpath(d, "sw_big.mod"))
    @test m.n_endo == 126 && m.n_exo == 40
    f = LC._occ_fast(LC.Occbin(m))
    @test f.ns == 61 && f.ns >= LC._FAST_BLAS[] && all(r -> r.reduced, f.reg)
end
