# Round m2: AIM first-order solver (AIM_first_order_solver.m + SP*.m), order 2 through dyn_second_order_solver.m with Dynare's own
# gensylv / sparse_hessian_times_B_kronecker_C / A_times_B_kronecker_C, and the order-3 simulation route (audit row 82).
# References in test/ref_m2 are Octave 8.4 output of Dynare 7.2 itself (bit patterns compared in Octave mode; the mode is restored in finally).
include("common.jl")
const Jm = JDyn.JDynCore
const REF_M2 = joinpath(@__DIR__, "ref_m2")
quietm(f) = with_logger(f, NullLogger())

function read_ref_txt(f)
    L = readlines(f); i = 1; D = Dict{String,Matrix{Float64}}()
    while i <= length(L)
        nm, r, c = split(L[i]); r = parse(Int, r); c = parse(Int, c)
        M = zeros(r, c)
        for j in 1:c; M[:, j] = parse.(Float64, split(L[i+j])); end
        D[nm] = M; i += c + 1
    end
    D
end
bits(x) = reinterpret(UInt64, vec(Float64.(x)))
run_mod(src; name=basename(src)) = begin
    d = mktempdir(); cp(src, joinpath(d, name)); extra = joinpath(dirname(src))
    for f in readdir(extra); (endswith(f, ".m") || endswith(f, ".inc")) && cp(joinpath(extra, f), joinpath(d, f); force=true); end
    # Dynare's AIM files compare with the QZ file's results (`load(['<base>' filesep 'Output' ...])`; a load of a missing file
    # stops, as in Octave): run the QZ file first in the same folder, as Dynare's test list does
    pre = replace(name, "_AIM.mod" => ".mod")
    if pre != name && isfile(joinpath(extra, pre))
        cp(joinpath(extra, pre), joinpath(d, pre); force=true)
        cd(d) do; quietm(() -> JDyn.dynare(joinpath(d, pre))); end
    end
    cd(d) do; quietm(() -> JDyn.dynare(joinpath(d, name))); end
end
run_text(text; name="m2t.mod") = begin
    d = mktempdir(); write(joinpath(d, name), text)
    cd(d) do; quietm(() -> JDyn.dynare(joinpath(d, name))); end
end
with_octave(f) = (prev = JDyn.set_octave_exact!(true); try f() finally JDyn.set_octave_exact!(prev) end)

@testset "m2" begin
    @testset "SPAmalg: 54 Octave-run cases, codes and b bit for bit" begin
        with_octave() do
            open(joinpath(REF_M2, "aim_cases.bin")) do io
                nc = Int(read(io, Int64)); seen = Dict{Int,Int}()
                for c in 1:nc
                    n = Int(read(io, Int64)); code = Int(read(io, Int64))
                    g = Matrix{Float64}(undef, n, 3n); read!(io, g)
                    b = Matrix{Float64}(undef, n, n); read!(io, b)
                    seen[code] = get(seen, code, 0) + 1
                    r = try Jm.aim_spamalg(g, n, 1e-10, 1 + 1e-6) catch; (nothing, -99) end
                    @test r[2] == code
                    code == 1 && @test bits(r[1]) == bits(b)
                end
                @test seen[1] == 24 && seen[-99] == 4        # the codes covered: 1, 3, 4, 5, 61, 62 and Octave's own error
            end
        end
    end

    aimdir = joinpath(DYNARE_SRC, "tests", "AIM")
    if isdir(aimdir)
        @testset "AIM models: ghx, ghu, eigval bit for bit (Octave mode), no gx/Gy/state_var" begin
            for nm in ("fs2000_b1L1L_AIM", "ls2003_2L2L_AIM")
                R = read_ref_txt(joinpath(REF_M2, "oct_$nm.txt"))
                r = with_octave(() -> run_mod(joinpath(aimdir, nm * ".mod")))
                dr = r.oo_.dr
                @test bits(dr.ghx) == bits(R["ghx"])
                @test bits(dr.ghu) == bits(R["ghu"])
                @test !haskey(dr, "gx") && !haskey(dr, "Gy") && !haskey(dr, "state_var")
            end
        end
        @testset "AIM and QZ agree on the same model" begin
            a = run_mod(joinpath(aimdir, "fs2000_b1L1L_AIM.mod")).oo_.dr
            q = run_mod(joinpath(aimdir, "fs2000_b1L1L.mod")).oo_.dr
            @test maximum(abs.(a.ghx .- q.ghx)) < 1e-9
            @test maximum(abs.(a.ghu .- q.ghu)) < 1e-9
        end
    end

    @testset "AIM errors and the aim-code-to-info bug" begin
        base(opts) = """
var x y; varexo e;
model; y(+1) = 0.9*y + x; x = 0.5*x(-1) + e; end;
initval; x=0; y=0; e=0; end; steady;
shocks; var e; stderr 1; end;
$(opts)
"""
        # y(+1) = 0.9 y + x has too many forward roots: aimcode 3..5; Dynare's call convertAimCodeToInfo(aimCode) reads an undefined name
        e0 = try run_text(base("stoch_simul(order=1, aim_solver, irf=0, nomoments, noprint, nograph);")); nothing catch e; e end
        @test e0 === nothing || !occursin("aimCode", sprint(showerror, e0))       # without replicate_dynare_bugs: Dynare's intended info code
        @test_throws Exception run_text(base("options_.replicate_dynare_bugs = true;\nstoch_simul(order=1, aim_solver, irf=0, nomoments, noprint, nograph);"))
        e = try run_text(base("options_.replicate_dynare_bugs = true;\nstoch_simul(order=1, aim_solver, irf=0, nomoments, noprint, nograph);")); nothing catch e; e end
        @test e !== nothing && occursin("aimCode", sprint(showerror, e))
        @test occursin("aim-code-to-info", JDyn.dynare_bugs_markdown())
        mod2 = """
var c k; varexo e; parameters a;
a = 0.9;
model; c + k = a*k(-1) + e; c^(-1) = 0.95*c(+1)^(-1)*(1+0.3*k^(-0.7)); end;
initval; k=0.2; c=1; e=0; end; steady; shocks; var e; stderr 0.01; end;
"""
        e2 = try run_text(mod2 * "stoch_simul(order=2, aim_solver, irf=0, nomoments, noprint, nograph);"); nothing catch e; e end
        @test e2 !== nothing && occursin("aim_solver", sprint(showerror, e2)) && occursin("order >= 2", sprint(showerror, e2))
        e3 = try run_text(mod2 * "stoch_simul(order=1, aim_solver, k_order_solver, irf=0, nomoments, noprint, nograph);"); nothing catch e; e end
        @test e3 !== nothing && occursin("k_order_solver", sprint(showerror, e3))
    end

    @testset "order 2: dyn_second_order_solver.m port, ds1 against Octave bit for bit" begin
        src = joinpath(DYNARE_SRC, "tests", "decision_rules", "second_order", "ds1.mod")
        if isfile(src)
            R = read_ref_txt(joinpath(REF_M2, "oct_ds1.txt"))
            dr = with_octave(() -> run_mod(src)).oo_.dr
            for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "fuu")
                @test bits(reshape(getproperty(dr, Symbol(k)), size(R[k])...)) == bits(R[k])
            end
        end
    end

    @testset "the compiled sylv/kronecker MEX: residual and sparse product" begin
        @test Jm.mex_available()
        n, m = 5, 3
        A = randn(n, n) + 3I; Bm = 0.3 * randn(n, n); C = 0.5 * Matrix(I, m, m) + 0.1 * randn(m, m); D = randn(n, m^2)
        X = Jm.mex_call("gensylv", 1, 2, A, Bm, C, D)[1]
        @test maximum(abs.(A * X + Bm * X * kron(C, C) - D)) < 1e-12
        # Dynare's test_gensylv convention: A X + B X (C kron C) = D, nothing else to check; the same call again is deterministic
        @test bits(X) == bits(Jm.mex_call("gensylv", 1, 2, A, Bm, C, D)[1])
        using SparseArrays
        H = sprandn(4, 36, 0.2); Bk = randn(6, 3); Ck = randn(6, 3)
        P = Jm.mex_call("sparse_hessian_times_B_kronecker_C", 1, H, Bk, Ck, 1)[1]
        @test P ≈ Matrix(H) * kron(Bk, Ck) rtol = 1e-12
    end

    @testset "order 2 consumers: simulation, IRFs, moments, pruning get the same structure" begin
        mod2 = """
var c k; varexo e;
parameters a;
a = 0.36;
model; c + k = exp(e)*k(-1)^a + 0.9*k(-1); c^(-1) = 0.95*c(+1)^(-1)*(a*k^(a-1)+0.9); end;
initval; k=1; c=1; e=0; end; steady;
shocks; var e; stderr 0.01; end;
"""
        r = run_text(mod2 * "stoch_simul(order=2, periods=200, irf=10, nograph, noprint);")
        dr = r.oo_.dr
        for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2")
            @test haskey(dr, k)
        end
        @test size(dr.ghxx, 2) == size(dr.ghx, 2)^2
        @test size(dr.ghuu, 2) == 1
        @test all(isfinite, r.oo_.endo_simul)
        @test all(isfinite, r.oo_.irfs["c_e"])
        @test all(isfinite, r.oo_.mean)
        rp = run_text(mod2 * "stoch_simul(order=2, pruning, periods=200, irf=0, nograph, noprint);")
        @test all(isfinite, rp.oo_.endo_simul)
        # the same model through the k-order library gives the same rules (to rounding): the two paths agree
        rk = run_text(mod2 * "stoch_simul(order=2, k_order_solver, irf=0, nograph, noprint);")
        @test maximum(abs.(rk.oo_.dr.ghxx .- dr.ghxx)) < 1e-9
        @test maximum(abs.(rk.oo_.dr.ghs2 .- dr.ghs2)) < 1e-9
    end

    @testset "P7 (audit row 82): unpruned order-3 simulation is Dynare's k_order_simul; the Julia formula fallback is an error" begin
        dr = Dict{String,Any}("ys" => [1.0, 1.0], "order_var" => [1, 2], "state_var" => [2], "order" => 3, "ghx" => zeros(2, 1), "ghu" => zeros(2, 1))
        @test_throws ArgumentError JDyn.simulate(dr, zeros(5, 1); order=3, pruning=false)
        @test_throws ArgumentError JDyn.simulate(dr, zeros(5, 1); order=4, pruning=false)
    end

end
