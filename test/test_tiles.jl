# The kernels of the default mode for small matrices (src/tiles.jl) and the reordering of the generalised Schur form (src/qz_reorder.jl) against
# LAPACK and Julia's products.
using Test; include("common.jl")
using Random
const JC = JDyn.JDynCore

@testset "products in registers" begin
    rng = Xoshiro(1)
    for m in (1, 3, 8, 9, 16, 17, 27, 40), k in (1, 5, 20), n in (1, 4, 6, 27)
        A, B, S = randn(rng, m, k), randn(rng, k, n), randn(rng, m, n)
        for (s, t) in ((1.0, false), (-1.0, true))
            C = JC._padded(S)
            JC._tmul!(C, JC._padded(A), t ? JC._padded(permutedims(B)) : JC._padded(B), m, k, n, s, t, false)
            @test C[1:m, 1:n] ≈ S + s * A * B rtol = 1e-13
        end
        Q = randn(rng, m, m); Q = Q + Q'
        C = JC._padded(Q); PA = JC._padded(A)
        JC._tmul!(C, PA, PA, m, k, m, -1.0, true, true)
        JC._mirror!(C, m)
        @test C[1:m, 1:m] ≈ Q - A * A' rtol = 1e-13
        y = zeros(JC._pad8(m)); x = randn(rng, k)
        @test JC._tmulv!(y, PA, x, k)[1:m] ≈ A * x rtol = 1e-12
    end
    @test_throws DimensionMismatch JC._tmul!(JC._padded(3, 3), JC._padded(3, 9), JC._padded(8, 3), 3, 9, 3, 1.0, false, false)
end

@testset "Cholesky factor, inverse and determinant" begin
    rng = Xoshiro(2)
    for n in (1, 2, 5, 7, 8, 9, 17)
        X = randn(rng, n, n + 2); F0 = X * X'
        F, L, iF, U, E = (JC._padded(n, n) for _ in 1:5)
        F[1:n, 1:n] = F0
        for j in 1:n; E[j, j] = 1.0; end
        ld, ok = JC._forecast_error_inverse!(iF, U, L, F, E, 1e-12, n)
        @test ok
        @test ld ≈ logdet(F0) atol = 1e-9
        @test iF[1:n, 1:n] ≈ inv(F0) rtol = 1e-8
        @test U[1:n, 1:n] ≈ permutedims(inv(cholesky(Symmetric(F0)).L)) rtol = 1e-8
        @test !JC._forecast_error_inverse!(iF, U, L, F, E, 2.0, n)[2]                 # conditioning test
        F[n, n] = -1.0
        @test !JC._forecast_error_inverse!(iF, U, L, F, E, 1e-12, n)[2]               # not positive definite
    end
end

@testset "ordered QZ against LAPACK's dgges" begin
    rng = Xoshiro(3)
    handed = pairs = 0; worst = 0.0
    for q in 1:1500
        n = rand(rng, 1:36)
        E, D = randn(rng, n, n) .* exp.(randn(rng, n)), randn(rng, n, n)
        rand(rng) < 0.5 && (D[rand(rng, 1:n), :] .= 0)                                # infinite eigenvalues, as every model with static equations
        crit = 1 + 1e-6
        a, b = JC._ordered_qz(E, D, crit, true), JC._ordered_qz(E, D, crit, false)
        S, T, Z, al, be, k = a
        @test k == b[6]
        pairs += count(!=(0), imag.(al)) > 0
        @test norm(Z' * Z - I) < 1e-12
        @test all(abs(al[i]) < crit * abs(be[i]) for i in 1:k) && !any(abs(al[i]) < crit * abs(be[i]) for i in k+1:n)
        @test all(iszero, T[i, j] for j in 1:n for i in j+1:n) && all(iszero, S[i, j] for j in 1:n for i in j+2:n)
        if 0 < k < n
            P, P0 = Z[:, 1:k], b[3][:, 1:k]
            worst = max(worst, opnorm(P - P0 * (P0' * P)) * min(1, 1e-3 / minimum(abs, [abs(x / y) for (x, y) in zip(al[k+1:n], be[k+1:n])] .- maximum(abs.(al[1:k] ./ be[1:k])))))
        end
        F = schur(E, D)
        S2, T2, Z2 = copy(F.S), copy(F.T), copy(F.Z)
        handed += JC._reorder_qz!(S2, T2, Z2, crit, real.(F.α), imag.(F.α), real.(F.β)) < 0
    end
    @test pairs > 500
    @test handed < 15
    @test worst < 1e-10
    @info "ordered QZ: $handed of 1500 handed back to LAPACK, largest scaled distance of the stable subspaces $worst"
end
