# Generated model functions run without compiling them (src/tape.jl): the same bits as the compiled functions, the same errors.
using Test; include("common.jl")
using Random
const JT = JDyn.JDynCore

same(a, b) = all(i -> a[i] === b[i] || (isnan(a[i]) && isnan(b[i])), eachindex(a, b))
"Tape and compiled function at `n` points; returns the number of functions compared."
function compare(m, rng, n)
    f, N, count = m.fns, m.n_endo, 0
    ys = [v == 0 || !isfinite(v) ? 0.3 : v for v in zeros(N)]
    nd = m.fns.dyn_tmp; ns = m.fns.sta_tmp
    pairs = Any[(f.dyn_resid_tt, f.dyn_resid, sum(nd), JT._neq(m), 3N, true), (f.dyn_g1_tt, f.dyn_g1, sum(nd), length(f.g1_rows), 3N, true),
                (f.sta_resid_tt, f.sta_resid, sum(ns), JT._neq(m), N, false), (f.sta_g1_tt, f.sta_g1, sum(ns), length(f.sg1_rows), N, false)]
    f.dyn_g2 === nothing || push!(pairs, (f.dyn_g2_tt, f.dyn_g2, sum(nd), size(f.g2_idx, 1), 3N, true))
    f.dyn_g3 === nothing || push!(pairs, (f.dyn_g3_tt, f.dyn_g3, sum(nd), size(f.g3_idx, 1), 3N, true))
    for (tt, g, nt, no, ny, dyn) in pairs
        tt isa JT.ModelFunction || continue
        (tt.tape === nothing || g.tape === nothing) && continue
        ctt, cg = JT._native!(tt), JT._native!(g)
        count += 1
        for k in 1:n
            y = k == 1 ? ones(ny) : k == 2 ? zeros(ny) : 0.2 .+ 1.5 .* rand(rng, ny); k == 3 && (y[1] = -0.4)
            x = k < 3 ? zeros(m.n_exo + JT.n_exo_det(m)) : 0.1 .* randn(rng, m.n_exo + JT.n_exo_det(m))
            p = [isfinite(v) ? v : 0.5 for v in m.params]
            ss = 0.5 .+ rand(rng, N)
            run(a, b) = (T = zeros(max(nt, 1)); o = zeros(no); e = nothing;
                         try; dyn ? (Base.invokelatest(a, T, y, x, p, ss); Base.invokelatest(b, T, o, y, x, p, ss)) : (Base.invokelatest(a, T, y, x, p); Base.invokelatest(b, T, o, y, x, p));
                         catch err; e = typeof(err); end; (T, o, e))
            n1, n2 = tt.native, g.native
            tt.native = nothing; g.native = nothing; tt.calls = 0; g.calls = 0
            A = run(tt, g)
            tt.native, g.native = n1, n2
            B = run(ctt, cg)
            A[3] === B[3] && same(A[1], B[1]) && same(A[2], B[2]) || (println(m.name, " ", g.name, " point ", k, " ", A[3], " ", B[3]); return -1)
        end
    end
    count
end

@testset "the same bits as the compiled functions" begin
    rng = MersenneTwister(3)
    src = joinpath(DYNARE_SRC, "tests")
    files = ["estimation/fs2000.mod", "decision_rules/first_order/walsh.mod", "ep/hybrid/rs.mod", "stochastic_simulations/pruning/fs2000k3_p.mod", "decision_rules/third_order/FV2011.mod",
             "deterministic_simulations/rbc_det1.mod", "occbin/filter/NKM_0_std_shocks.mod", "discretionary_policy/dennis_1.mod", "steady_state/fs2000_ssfile.mod", "identification/as2007/as2007_QT_equal_autocorr.mod"]
    for f in files
        isfile(joinpath(src, f)) || continue
        m = try
            load_copy(joinpath(src, f))
        catch e                                      # MATLAB lines that only `dynare()` runs
            e isa JDyn.ModelError || rethrow()
            println(f, ": ", first(sprint(showerror, e), 100)); continue
        end
        n = compare(m, rng, 6)
        println(f, ": ", n, " functions, ", sum(t -> t isa JT.ModelFunction && t.tape !== nothing ? length(t.tape.ops) : 0, (m.fns.dyn_resid, m.fns.dyn_g1, m.fns.dyn_g1_tt)), " operations in the first-order ones")
        @test n >= 4
    end
end

@testset "constants, errors, lengths, the switch to compiled code" begin
    mod = Module(:TapeTest); Core.eval(mod, JT.MODEL_ARITH_DEFS); Core.eval(mod, JT.RUNTIME_DEFS)
    fns = Dict{Symbol,JT.ModelFunction}()
    text = """
    function FTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @inbounds begin
    T[1] = 1/3*y[1]^(-2)+7/2-3*2
    T[2] = (-(y[2]*(1-params[1])))
    T[3] = normcdf(1,2,y[1])+max(0,y[2])
    end
        return nothing
    end
    function F!(T::Vector{<: Real}, residual::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
        @assert length(T) >= 3
        @assert length(residual) == 3
    @inbounds begin
        residual[1] = T[1]+T[2]+T[3]*(y[1]+y[2]-T[1]-(y[1]-(y[2]-3)));
        residual[2] = log(y[1])*get_power_deriv(y[1],params[1],2)-0;
        residual[3] = y[2];
    end
        return nothing
    end
    function G!(T::Vector{<: Real}, residual::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @inbounds begin
        residual[1] = (y[1] > 1)*y[2];
    end
        return nothing
    end
    """
    @test JT._model_functions!(fns, identity, mod, text, "t.jl")
    fns[:F!].tape === nothing && error("no tape")
    @test fns[:G!].tape === nothing && fns[:FTT!].tape !== nothing
    T, r, p = zeros(3), zeros(3), [0.3]
    run!(y) = (Base.invokelatest(fns[:FTT!], T, y, Float64[], p); Base.invokelatest(fns[:F!], T, r, y, Float64[], p); (copy(T), copy(r)))
    a = run!([1.7, 0.4]); @test fns[:F!].native === nothing
    @test_throws DomainError run!([-1.7, 0.4])
    @test_throws AssertionError Base.invokelatest(fns[:F!], T, zeros(2), [1.7, 0.4], Float64[], p)          # as the compiled function
    JT._native!(fns[:F!]); JT._native!(fns[:FTT!])
    @test run!([1.7, 0.4]) == a
    Base.invokelatest(fns[:G!], T, r, [2.0, 0.4], Float64[], p); @test r[1] == 0.4
    fresh = Dict{Symbol,JT.ModelFunction}(); JT._model_functions!(fresh, identity, mod, text, "t.jl")
    old = JT.TAPE_CALLS[]; JT.TAPE_CALLS[] = 3
    try
        for _ in 1:3; Base.invokelatest(fresh[:FTT!], T, [1.0, 2.0], Float64[], p); end
        @test fresh[:FTT!].native === nothing
        Base.invokelatest(fresh[:FTT!], T, [1.0, 2.0], Float64[], p)
        @test fresh[:FTT!].native !== nothing
    finally
        JT.TAPE_CALLS[] = old
    end
end

@testset "block functions on the register machine" begin
    # statements as block_compile.jl translates them; the same bits as the compiled function, in both kinds of chunk
    r(s, i) = Expr(:ref, s, i)
    G(n) = GlobalRef(JT, n)
    ex1 = Any[:(T[1] = $(Expr(:call, G(:_pow), r(:y, 2), r(:params, 1)))), :(y[3] = $(Expr(:call, G(:_mexp), :(T[1] * x[1] - 2.0)))),
              :(residual[1] = y[3] - (-(steady_state[1])) / 3.0), :(residual[2] = 1.5)]
    ex2 = Any[:(T[2] = $(Expr(:call, G(:_bf_get_power_deriv), r(:y, 2), r(:params, 1), 1))), :(g1_v[1] = T[2] * T[1]), :(g1_v[2] = $(Expr(:call, G(:_mlog), r(:y, 2))))]
    run(calls) = begin
        old = JT.TAPE_CALLS[]; JT.TAPE_CALLS[] = calls
        try
            y, T, res, g = [0.3, 1.7, 0.0], zeros(2), fill(NaN, 2), fill(NaN, 2)
            for (g1, b) in ((false, ex1), (true, ex2))
                c = JT._BlockChunk(g1, b, true)
                @test c.tape !== nothing && c.g1out == g1
                JT._run_chunk!(c, y, [0.11], [0.37], [2.2], T, res, g)
                @test (c.native === nothing) == (calls > 0)
            end
            vcat(y, T, res, g)
        finally
            JT.TAPE_CALLS[] = old
        end
    end
    @test run(100) == run(0)
    c = JT._BlockChunk(false, Any[:(residual[1] = $(Expr(:call, G(:_pow), r(:y, 1), 0.5)))], true)
    @test_throws JT.Unsupported JT._run_chunk!(c, [-1.0], Float64[], Float64[], Float64[], Float64[], [0.0], Float64[])         # complex: refused as in compiled code
    @test JT._BlockChunk(false, Any[:(residual[1] = 1.0), :(g1_v[1] = 2.0)], true).tape === nothing                                # both outputs: compiled
end
