# korder-fortran-memory-leak: Dynare's Fortran MEX routines, as deps/korder/build_mex.sh compiles them (with free_tensors.patch), leave no
# memory behind. Each is called many times on random inputs after a warm-up; unpatched, the growth is 20 to 150 MB per routine.
# A library built before the patch fails here: rebuild it with deps/korder/build_mex.sh.
using JDyn, Test, Random
const JC = JDyn.JDynCore

mm_rss() = (for l in eachline("/proc/self/status"); startswith(l, "VmRSS") && return parse(Int, split(l)[2]) / 1024; end; 0.0)   # MB

"MB by which the resident set grows over `n` calls of `f`, after a warm-up."
function mm_growth(f, n)
    for _ in 1:n; f(); end
    GC.gc(); a = mm_rss()
    for _ in 1:n; f(); end
    GC.gc(); mm_rss() - a
end

@testset "Dynare's Fortran MEX routines free what they allocate" begin
    if !(Sys.islinux() && JC.mex_available())
        @test_skip false
    else
        rng = MersenneTwister(1)
        R(d...) = 0.01 .* randn(rng, d...)
        n, q, m, s = 12, 4, 20, 10
        args = (R(m, n), R(m, q), R(m, n^2), R(m, q^2), R(m, n * q), R(m, 1), R(m, n^3), R(m, q^3), R(m, n^2 * q), R(m, n * q^2), R(m, n), R(m, q), R(m, 1))
        e, y, y3 = R(q, s), R(n, s), R(3n, s)
        @test mm_growth(() -> JC.mex_call("local_state_space_iteration_3", 1, y, e, args..., 2.0, false), 300) < 10          # unpatched: 58
        @test mm_growth(() -> JC.mex_call("local_state_space_iteration_3", 2, y3, e, args..., 1.0, true), 300) < 10          # unpatched: 58

        counts = (2.0, 5.0, 1.0, 2.0, 3.0)                    # nstatic, npred, nboth, nfwrd, exo_nbr
        endo, nys, nvar = 10, 6, 9
        fold = Dict{String,Any}("g_$d" => R(endo, binomial(nvar + d - 1, d)) for d in 0:3)
        unf = Dict{String,Any}("g_$d" => R(endo, nvar^d) for d in 0:3)
        M = Dict{String,Any}(zip(("nstatic", "npred", "nboth", "nfwrd", "exo_nbr"), counts))
        dr = Dict{String,Any}("order_var" => collect(1.0:endo), "ys" => R(endo), "restrict_var_list" => collect(1.0:endo))
        opt = Dict{String,Any}("order" => 3.0, "threads" => Dict{String,Any}("local_state_space_iteration_k" => 1.0))
        yk, ek = R(nys, 20), R(3, 20)
        @test mm_growth(() -> JC.mex_call("local_state_space_iteration_k", 1, yk, ek, dr, M, opt, unf), 300) < 10            # unpatched: 37
        ys = R(endo); y0 = ys .+ R(endo); sh = R(3, 30)
        pr = Dict{String,Any}("pruning" => Dict{String,Any}("g_$d" => R(endo, (nvar + 1)^d) for d in 1:3))
        @test mm_growth(() -> JC.mex_call("k_order_simul", 1, 3.0, counts..., y0, sh, ys, fold, false), 300) < 8              # unpatched: 22
        @test mm_growth(() -> JC.mex_call("k_order_simul", 1, 3.0, counts..., y0, sh, ys, pr, true), 300) < 8
        @test mm_growth(() -> JC.mex_call("k_order_mean", 2, 3.0, counts..., 1.0, 5.0, y0, sh, ys, fold), 300) < 10          # unpatched: 27
        @test mm_growth(() -> JC.mex_call("folded_to_unfolded_dr", 1, fold, M, Dict{String,Any}("order" => 3.0)), 600) < 10
    end
end
