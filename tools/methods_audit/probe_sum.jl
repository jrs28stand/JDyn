# Methods audit probe (no JDyn loaded): Julia's sum(x; dims=d), which the MATLAB interpreter's sum/mean/var/std use, against Octave's
# sequential left-to-right accumulation (liboctave's mx-inlines op_red_sum). Run: julia tools/methods_audit/probe_sum.jl
using Random
seqsum(v) = (s = 0.0; for x in v; s += x; end; s)
rng = MersenneTwister(1)
for n in (8, 16, 17, 100, 1000, 10000)
    nd = 0
    for trial in 1:200
        A = randn(rng, n, 3) .* exp.(randn(rng, n, 3))
        a = vec(sum(A; dims=1))
        b = [seqsum(A[:, j]) for j in 1:3]
        nd += count(a .!= b)
    end
    nd2 = 0
    for trial in 1:200
        A = randn(rng, 3, n) .* exp.(randn(rng, 3, n))
        a = vec(sum(A; dims=2))
        b = [seqsum(A[i, :]) for i in 1:3]
        nd2 += count(a .!= b)
    end
    println("n = ", lpad(n, 5), ": columns (dims=1) differ in ", lpad(nd, 3), " of 600; rows (dims=2) differ in ", lpad(nd2, 3), " of 600")
end
