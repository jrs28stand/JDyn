# The default-mode Kalman filter (JDynCore/src/kalman.jl, `_kalman_filter_work`) against the textbook recursion in 256-bit arithmetic: the likelihood of
# every period, with and without missing observations, for a stationary model and for one with a unit root, where an asymmetry of the covariance grows.
using JDyn, Test, Random, LinearAlgebra

function textbook(Y, P, T, QQ, H, z, idx)
    big_(A) = BigFloat.(A)
    P, T, QQ, H, a = big_(P), big_(T), big_(QQ), big_(H), zeros(BigFloat, size(T, 1))
    lik = zeros(BigFloat, size(Y, 2))
    for t in axes(Y, 2)
        o = idx === nothing ? collect(axes(Y, 1)) : idx[t]
        if !isempty(o)
            zo = z[o]; F = P[zo, zo] + H[o, o]; v = big_(Y[o, t]) - a[zo]; iFv = F \ v
            lik[t] = (log(det(F)) + dot(v, iFv) + length(o) * log(2 * big(pi))) / 2
            K = P[:, zo]
            a += K * iFv; P -= K * (F \ K')
        end
        a = T * a; P = T * P * T' + (ndims(QQ) == 3 ? QQ[:, :, t+1] : QQ); P = (P + P') / 2
    end
    lik
end

@testset "default-mode Kalman filter against 256-bit arithmetic" begin
    rng = Xoshiro(3)
    for (n, ns, p, periods) in ((3, 3, 1, 150), (7, 5, 2, 200), (27, 20, 7, 160)), root in (0.95, 1.0), missing_ in (false, true)
        T = zeros(n, n); T[:, 1:ns] = randn(rng, n, ns); T ./= maximum(abs, eigvals(T)) / 0.9
        T[1, :] .= 0; T[1, 1] = root                                            # the first state on its own: a unit root when root = 1
        R = randn(rng, n, p + 1); QQ = R * R'; H = Matrix(0.1I, p, p)
        z = sort(randperm(rng, n)[1:p]); 1 in z || (z[1] = 1)
        P = root < 1 ? JDyn.lyapunov_symm(T, QQ)[1] : Matrix(10.0I, n, n); P = (P + P') / 2
        x = zeros(n); Y = zeros(p, periods)                                     # data drawn from the model
        for t in 1:periods; x = T * x + R * randn(rng, p + 1); Y[:, t] = x[z] + sqrt(0.1) * randn(rng, p); end
        idx = missing_ ? [t <= 20 ? sort(randperm(rng, p)[1:rand(rng, 0:p)]) : collect(1:p) for t in 1:periods] : nothing
        L, l = JDyn.kalman_filter(Y, zeros(n), P, T, QQ, H, z; data_index=idx, no_more_missing=missing_ ? 21 : 1, riccati_tol=0.0)      # no switch to the steady-state gain
        ref = Float64.(textbook(Y, P, T, QQ, H, z, idx))
        @test maximum(abs, l - ref) < 1e-9 * maximum(abs, ref)
        @test L ≈ sum(ref) rtol = 1e-11
        # the univariate filter: the same likelihood, observation by observation
        Z = zeros(p, n); for i in 1:p; Z[i, z[i]] = 1.0; end
        kw = missing_ ? (data_index=idx, no_more_missing=21) : NamedTuple()
        Lu, lu, terms = JDyn.univariate_kalman_filter(Y, zeros(n), P, T, QQ, diag(H), Z; riccati_tol=0.0, kw...)
        @test maximum(abs, lu - ref) < 1e-9 * maximum(abs, ref)
        @test Lu ≈ sum(ref) rtol = 1e-11
        @test size(terms) == (periods, p) && vec(sum(terms; dims=2)) ≈ lu
        # the constant gain once the covariance matrix has converged, and one covariance matrix of the shocks per period
        root < 1 && @test JDyn.univariate_kalman_filter(Y, zeros(n), P, T, QQ, diag(H), Z; riccati_tol=1e-9, kw...)[1] ≈ sum(ref) rtol = 1e-7
        QQt = cat((QQ .* (1 + 0.3sin(t)) for t in 1:periods+1)...; dims=3)
        kt = missing_ ? (data_index=idx, no_more_missing=21) : NamedTuple()
        @test JDyn.univariate_kalman_filter(Y, zeros(n), P, T, QQt, diag(H), Z; kt...)[1] ≈ sum(Float64.(textbook(Y, P, T, QQt, H, z, idx))) rtol = 1e-10
        # rows of Z that combine states: the observations in other coordinates (a unit triangular change, no measurement error)
        if !missing_ && root < 1
            U = Matrix(UnitUpperTriangular(randn(rng, p, p)))
            Y0 = Y .- 0.0
            A = JDyn.univariate_kalman_filter(Y0, zeros(n), P + 0.1I, T, QQ, zeros(p), Z; riccati_tol=0.0)[1]
            @test JDyn.univariate_kalman_filter(U * Y0, zeros(n), P + 0.1I, T, QQ, zeros(p), U * Z; riccati_tol=0.0)[1] ≈ A rtol = 1e-8
        end
    end
end
