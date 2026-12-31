# Round m3 ("numerics", methods-audit fixes): glibc elementary functions, Octave's quantile, fzero.m, norminv, \ and /, numgrad5, FFTW,
# prior draws, dmsolve, lik_init 4/5, gmhmaxlik. References in test/ref_m3 are Octave 8.4 output (generators next to them).
# Progress log: docs/M3_PROGRESS.md.
include("common.jl")
const Jm = JDyn.JDynCore
using LinearAlgebra: I
using Statistics: mean
using Random
const REF_M3 = joinpath(@__DIR__, "ref_m3")
quietm(f) = with_logger(f, NullLogger())
bitsm(x) = reinterpret(UInt64, Float64(x))
with_octave(f) = (prev = JDyn.set_octave_exact!(true); try f() finally JDyn.set_octave_exact!(prev) end)

@testset "m3" begin
    @testset "1: glibc elementary functions (interpreter and compiled code), nthroot, normpdf" begin
        # elem.txt: name a b result, written by ref_m3/gen_elem.m (Octave 8.4)
        rows = [split(l) for l in eachline(joinpath(REF_M3, "elem.txt"))]
        byname = Dict{String,Vector{Tuple{Float64,Float64,Float64}}}()
        for r in rows
            push!(get!(byname, r[1], Tuple{Float64,Float64,Float64}[]), (parse(Float64, r[2]), parse(Float64, r[3]), parse(Float64, r[4])))
        end
        for (nm, v) in byname
            startswith(nm, "nthroot") || continue
            n = Int(v[1][2]); x = [t[1] for t in v]
            want = [t[3] for t in v]
            ws = Jm.mrun("y = nthroot(x, n);"; variables=Dict{String,Any}("x" => reshape(x, :, 1), "n" => Float64(n)))
            got = vec(Float64.(Jm.farr(ws["y"])))
            @test bitsm.(got) == bitsm.(want)
        end
        for (nm, sg) in (("normpdf1", nothing), ("normpdf3", 1.7))
            v = byname[nm]; x = [t[1] for t in v]; want = [t[3] for t in v]
            ws = sg === nothing ? Jm.mrun("y = normpdf(x);"; variables=Dict{String,Any}("x" => reshape(x, :, 1))) :
                 Jm.mrun("y = normpdf(x, 0.3, 1.7);"; variables=Dict{String,Any}("x" => reshape(x, :, 1)))
            @test bitsm.(vec(Float64.(Jm.farr(ws["y"])))) == bitsm.(want)
            # compiled-code normpdf (the model module's RUNTIME_DEFS) in the same operation order
            md = Module(:M3T); Core.eval(md, Jm.MODEL_ARITH_DEFS); Core.eval(md, Jm.RUNTIME_DEFS)
            got = sg === nothing ? [Base.invokelatest(md.normpdf, xi) for xi in x] : [Base.invokelatest(md.normpdf, 0.3, 1.7, xi) for xi in x]
            @test bitsm.(got) == bitsm.(want)
        end
        v = byname["normcdf1"]; md = Module(:M3T2); Core.eval(md, Jm.MODEL_ARITH_DEFS); Core.eval(md, Jm.RUNTIME_DEFS)
        @test all(bitsm(Base.invokelatest(md.normcdf, t[1])) == bitsm(t[3]) for t in v)

        # every elementary function: the interpreter, the model module (compiled residuals) and the steady_state_model module, bit for bit
        fnrows = [split(l) for l in eachline(joinpath(REF_M3, "elem_fn.txt"))]
        mdl = Module(:M3T3); Core.eval(mdl, Jm.MODEL_ARITH_DEFS); Core.eval(mdl, Jm.RUNTIME_DEFS)
        ssm = Jm.steady_state_module()
        for fname in unique(r[1] for r in fnrows)
            R = [r for r in fnrows if r[1] == fname]
            x = [parse(Float64, r[2]) for r in R]; want = [parse(Float64, r[4]) for r in R]
            ws = Jm.mrun("y = $fname(x);"; variables=Dict{String,Any}("x" => reshape(x, :, 1)))
            @test bitsm.(vec(Float64.(Jm.farr(ws["y"])))) == bitsm.(want)
            fm = fname == "gammaln" ? "lgamma" : fname
            if fname != "gamma" && fname != "gammaln"
                @test bitsm.([Base.invokelatest(getfield(mdl, Symbol(fm)), xi) for xi in x]) == bitsm.(want)
            end
            @test bitsm.([Base.invokelatest(getfield(ssm, Symbol(fm)), xi) for xi in x]) == bitsm.(want)
        end
        # a result that is complex in MATLAB stays a DomainError in compiled code and a refusal in the interpreter
        @test_throws DomainError Jm._masin(2.0)
        @test_throws DomainError Jm._macosh(0.5)
        @test_throws DomainError Jm._mlog1p(-2.0)
        @test isnan(Jm._msin(Inf))
    end

    @testset "2: quantile as Octave's quantile.m (method 5), bit for bit" begin
        L = readlines(joinpath(REF_M3, "quant.txt")); k = 1; nchecked = 0
        pf(l) = [parse(Float64, t) for t in split(l)]
        while k <= length(L)
            x = pf(L[k+1]); ps = pf(L[k+2]); want = pf(L[k+3]); k += 4
            for (p, w) in zip(ps, want)
                got = Jm.quantile_r5(x, p)
                @test (isnan(w) && isnan(got)) || bitsm(got) == bitsm(w)
                nchecked += 1
            end
        end
        @test nchecked == 12 * 12
    end

    @testset "4: the interpreter's norminv is the statistics package's (erfcinv), bit for bit" begin
        for l in eachline(joinpath(REF_M3, "norminv.txt"))
            p, mu, sg, w = parse.(Float64, split(l))
            ws = Jm.mrun("y = norminv(p, mu, sg);"; variables=Dict{String,Any}("p" => p, "mu" => mu, "sg" => sg))
            got = Float64(ws["y"])
            @test (isnan(w) && isnan(got)) || bitsm(got) == bitsm(w)
        end
        ws = Jm.mrun("y = norminv([0.1 0.9]);")
        @test Float64.(vec(Jm.farr(ws["y"]))) ≈ [-1.2815515655446004, 1.2815515655446004] atol = 1e-15
    end

    @testset "5: the interpreter's \\ and / are Octave's dense dispatch (triangular, Cholesky, LU, dgelsd), bit for bit" begin
        L = readlines(joinpath(REF_M3, "div.txt")); k = 1; ncase = 0
        function rd()
            h = split(L[k]); nr = parse(Int, h[2]); nc = parse(Int, h[3])
            v = parse.(Float64, split(L[k+1])); k += 2
            reshape(v, nr, nc)
        end
        with_logger(NullLogger()) do
            while k <= length(L)
                A = rd(); B = rd(); X = rd(); C = rd(); Y = rd()
                ws = Jm.mrun("X = A \\ B; Y = C / A;"; variables=Dict{String,Any}("A" => A, "B" => B, "C" => C))
                @test bitsm.(vec(Float64.(Jm.farr(ws["X"])))) == bitsm.(vec(X))
                @test bitsm.(vec(Float64.(Jm.farr(ws["Y"])))) == bitsm.(vec(Y))
                ncase += 1
            end
        end
        @test ncase == 19
        # Octave's warning for a singular matrix is printed (once per run), not swallowed
        empty!(Jm._SING_WARNED)
        @test_logs (:warn, r"matrix singular to machine precision, rcond = 1.54198e-18") Jm.mrun("x = [1 2 3;4 5 6;7 8 9] \\ [1;2;3]; y = [1 2 3;4 5 6;7 8 9] \\ [1;2;3];")
    end

    @testset "3: fzero is Octave's fzero.m (interpreter builtin and prior code), bit for bit" begin
        fs = ["@(x) x.^3 - 2*x - 5", "@cos", "@(x) exp(x) - 3", "@(x) x.^(1/3) - 1e-3", "@(x) (x-1).^3", "@(x) tanh(x-0.3)", "@(x) sin(x) + 0.5", "@(x) x - 2", "@(x) log(x) - 1.2"]
        x0s = ["2", "[0 3]", "1", "[0 1]", "0", "5", "0.5", "-3", "3", "[1 5]", "0.0004", "100"]
        opts = ["struct()", "optimset('TolX', 1e-9)", "optimset('TolX', 0, 'MaxIter', 7)"]
        nok = nerr = nskip = 0
        with_logger(NullLogger()) do
            for l in eachline(joinpath(REF_M3, "fzero.txt"))
                t = split(l); i, j, o = parse(Int, t[1]), parse(Int, t[2]), parse(Int, t[3])
                code = "f = $(fs[i]); [x, fv, info, out] = fzero(f, $(x0s[j]), $(opts[o])); bx = out.bracketx; by = out.brackety; it = out.iterations; nf = out.funcCount;"
                if t[4] == "ERR"
                    e = try; Jm.mrun(code); nothing; catch ex; ex; end
                    e isa Jm.Unsupported && (nskip += 1; continue)          # complex values (log of a negative number): refused
                    @test e isa Jm.MatlabError && occursin("not a valid initial bracketing", e.msg)
                    nerr += 1; continue
                end
                ws = try; Jm.mrun(code); catch ex; ex; end
                if ws isa Jm.Unsupported            # the function went complex (log of a negative number): refused, as documented
                    nskip += 1; continue
                end
                v = parse.(Float64, t[4:end])
                got = [Float64(ws["x"]), Float64(ws["fv"]), Float64(ws["info"]), Float64(ws["it"]), Float64(ws["nf"]), Float64.(vec(Jm.farr(ws["bx"])))..., Float64.(vec(Jm.farr(ws["by"])))...]
                @test bitsm.(got) == bitsm.(v)
                nok += 1
            end
        end
        @test nok > 250 && nerr + nskip >= 39
        # the prior code's Weibull hyper-parameters use the same function
        x, fv, info, out = Jm._octave_fzero_full(x -> x^3 - 2x - 5, [2.0])
        @test info == 1 && out.algorithm == "bisection, interpolation"
        @test_throws Jm.PriorError Jm._octave_fzero_full(x -> x^2 + 1, [2.0])
    end

    @testset "10: csminwel NumgradAlgorithm 2, 3, 5, 13, 15 (numgrad2/3/5/3_/5_.m) against Octave's csminwel1, bit for bit" begin
        P(x, y) = Jm._mpow(Float64(x), Float64(y))
        function obj(x)
            (x[3] > 2.5 || x[1] < -2) && return (NaN, 1, 7.5)
            (100 * P(x[2] - P(x[1], 2), 2) + P(1 - x[1], 2) + 10 * P(x[3] - P(x[2], 2), 2) + P(x[4] - 0.2, 4) + 0.5 * P(abs(x[3] - 1.3), 1.5), 0, 0.0)
        end
        L = readlines(joinpath(REF_M3, "numgrad.txt")); k = 1; seen = Int[]
        with_octave() do
            while k <= length(L)
                h = split(L[k]); method = parse(Int, h[2])
                fh, itct, fcount, rc = parse(Float64, h[3]), parse(Int, h[4]), parse(Int, h[5]), parse(Int, h[6])
                xh = parse.(Float64, split(L[k+1])); gh = parse.(Float64, split(L[k+2])); k += 3
                r = quietm(() -> Jm.csminwel(obj, [0.3, -0.4, 1.1, 0.7]; H0=1e-4 * Matrix(1.0I, 4, 4), crit=1e-7, nit=60, method=method, epsilon=1e-5, replicate_dynare_bugs=true))
                @test bitsm(r[1]) == bitsm(fh)
                @test bitsm.(r[2]) == bitsm.(xh)
                @test r[5] == itct && r[6] == fcount && r[7] == rc
                push!(seen, method)
            end
        end
        @test seen == [2, 3, 5, 13, 15]
        @test_throws Jm.EstimationError Jm.csminwel(obj, [0.3, -0.4, 1.1, 0.7]; method=7)
    end

    @testset "12: analytic_derivation with a steady-state function that changes parameters is refused (Dynare: analytic_derivation_mode = -2)" begin
        d = mktempdir(); AD = joinpath(@__DIR__, "data", "analytic")
        for f in readdir(AD); (endswith(f, ".mod") || endswith(f, ".m")) && cp(joinpath(AD, f), joinpath(d, f)); end
        m = quietm(() -> JDyn.load(joinpath(d, "ad_fs2000.mod")))
        est = quietm(() -> Jm.Estimation(m; analytic_derivation=true))
        ys0 = Jm.steady_state(m)[1]
        m.options["steady"] = Dict{String,Any}("steadystate.nocheck" => true)       # the stand-in function returns the unperturbed steady state
        m.steady_state_fn = (mm, p, x) -> (ys0, copy(p))                      # a function that leaves the parameters alone
        @test Jm._ad_check_options(est) === nothing
        delete!(m.cache, :ad_ss_params_checked)
        m.steady_state_fn = (mm, p, x) -> (q = copy(p); q[1] += 1e-3; (ys0, q))    # ... and one that changes alp
        e = try; Jm._ad_check_options(est); nothing; catch ex; ex; end
        @test e isa Jm.AnalyticDerivationError && occursin("analytic_derivation_mode = -2", e.msg) && occursin("alp", e.msg)
        # (round eis, 16 Dec: the once-per-run warning on complex intermediate values was dropped, as pydyn has none: Dynare's checkpoints
        # evaluate the complex values instead, test/test_complex.jl)
    end

    @testset "6: the inverse FFT of the filtered theoretical moments is FFTW's (Octave's ifft): same algorithm family, last-bit differences of the bundled build" begin
        # FFTW.jl bundles its own build of FFTW (FFTW_jll), Octave calls the system's libfftw3: the two pick different codelets for some sizes and
        # differ by rounding (measured: at most 2 eps of the largest element, in 3 to 100 % of the elements); the bound below is 4 eps
        L = readlines(joinpath(REF_M3, "fft.txt")); k = 1; ncase = 0; worst = 0.0
        while k <= length(L)
            h = split(L[k]); ng, nc = parse(Int, h[2]), parse(Int, h[3])
            v = parse.(Float64, split(L[k+1])); w = parse.(Float64, split(L[k+2])); k += 3
            X = reshape(complex.(v[1:ng*nc], v[ng*nc+1:end]), ng, nc)
            got = real.(Jm.FFTW.plan_bfft(X, 1; flags=Jm.FFTW.ESTIMATE) * X) ./ ng .* (2 * pi)
            worst = max(worst, maximum(abs.(vec(got) .- w)) / maximum(abs.(w)) / eps())
            ncase += 1
        end
        @test ncase == 6
        @test worst <= 4
    end

    @testset "9: lik_init 4 (Riccati steady state) and 5 (unit roots only) give Octave's log likelihood (Dynare 7.2 dsge_likelihood on fs2000)" begin
        # references: Dynare 7.2 in Octave 8.4 (kalman/lik_init fs2000 and fs2000_ns models, dsge_likelihood called after options_.lik_init = k)
        d = mktempdir()
        for f in ("lik_fs2000.mod", "lik_fs2000_ns.mod", "fsdat_simul.m"); cp(joinpath(REF_M3, f), joinpath(d, f)); end
        octv = Dict(("fs", 1) => 373.27762176545144, ("fs", 2) => 379.21302198393778, ("fs", 3) => 373.27762176545144, ("fs", 4) => 373.27761946723916,
                    ("fs", 5) => 373.27762176545144, ("ns", 2) => 396.9817185562739, ("ns", 3) => 390.65222115712862, ("ns", 5) => 390.62737573797801)
        Jm._ARED_WARNED[] = false
        with_octave() do
            for (tag, f, ks, dif) in (("fs", "lik_fs2000.mod", 1:5, false), ("ns", "lik_fs2000_ns.mod", (2, 3, 5), true))
                m = quietm(() -> JDyn.load(joinpath(d, f)))
                m.options["steady"] = Dict{String,Any}("steadystate.nocheck" => true)
                m.matlab_options["replicate_dynare_bugs"] = true      # lik-init-5-pstar-nunit: Octave's reference is Dynare's own initial matrix
                for k in ks
                    est = quietm(() -> Jm.Estimation(m; datafile=joinpath(d, "fsdat_simul"), diffuse_filter=dif, mode_compute=0))
                    est.options["lik_init"] = k
                    r = Jm._dsge_likelihood(est, est.x0; bounds=(fill(-Inf, est.n), fill(Inf, est.n)))
                    @test r[2] == 0
                    @test bitsm(r[1]) == bitsm(octv[(tag, k)])
                end
            end
        end
        @test !Jm._ARED_WARNED[]                  # Octave mode runs SLICOT's SB02OD, as Dynare's MEX file: no other solver to announce
        # the smoother (DsgeSmoother.m): smoothed capital at periods 1 and 100 of Dynare's run with estimation(..., smoother, lik_init=k)
        with_octave() do
            m = quietm(() -> JDyn.load(joinpath(d, "lik_fs2000.mod")))
            for (k, v1, v100) in ((1, 9.117247244931848, 9.1214090400158465), (4, 9.117246552834203, 9.1214090302365758), (5, 9.117247244931848, 9.1214090400158465))
                est = quietm(() -> Jm.Estimation(m; datafile=joinpath(d, "fsdat_simul"), mode_compute=0, lik_init=k))
                r = quietm(() -> Jm.smooth(m; estimation=est, theta=est.x0, datafile=joinpath(d, "fsdat_simul"), lik_init=k))
                @test bitsm(r.SmoothedVariables["k"][1]) == bitsm(v1)
                @test bitsm(r.SmoothedVariables["k"][100]) == bitsm(v100)
            end
        end
        # an unknown initialisation is Dynare's error
        m = quietm(() -> JDyn.load(joinpath(d, "lik_fs2000.mod")))
        @test_throws Jm.EstimationError quietm(() -> Jm.Estimation(m; datafile=joinpath(d, "fsdat_simul"), lik_init=6))
        # lik_init=5 with an initial matrix that is not np x np is refused (Octave: nonconformant arguments)
        T = [1.0 0.0 0.0; 0.0 0.5 0.0; 0.0 0.0 0.2]; Rm = Matrix(1.0I, 3, 3); Qm = Matrix(0.1I, 3, 3)
        lyap = (Tt, Rt, Qt) -> Jm.lyapunov_solver(Tt, Rt, Qt, Rt * Qt * Rt'; qz_criterium=1 - 1e-6, oct=false)
        @test Jm._lik_init5_pstar(T, Rm, Qm, 1e6, lyap; replicate_dynare_bugs=true) isa Matrix
        T2 = [0.5 0.0 0.0; 0.0 0.2 0.0; 0.0 0.0 1.0]
        @test_throws Jm.EstimationError Jm._lik_init5_pstar(T2, Rm, Qm, 1e6, lyap; smoother=false, replicate_dynare_bugs=true)   # the unit root is the last state: the 1x1 matrix only grows to 2x2
    end

    @testset "8: the robust linear solve's A\\b is Octave's sparse dispatch with dmsolve for singular matrices; the Krylov steps are announced" begin
        # reference: Octave 8.4, sparse singular square A and b, x = A\b (test/ref_m3/gen_sing.m)
        hexv(sv) = [reinterpret(Float64, parse(UInt64, sv[k:k+15]; base=16)) for k in 1:16:length(sv)]
        L = readlines(joinpath(REF_M3, "sing.txt")); k = 1; ncase = 0
        if Jm.osparse_available()
            while k <= length(L)
                h = split(L[k]); n = parse(Int, h[3])
                I = parse.(Int, split(L[k+1])); J = parse.(Int, split(L[k+2]))
                A = Jm.sparse(I, J, hexv(strip(L[k+3])), n, n); b = hexv(strip(L[k+4])); x = hexv(strip(L[k+5])); k += 6
                got = Jm._pf_backslash(A, b)
                @test bitsm.(got) == bitsm.(x)
                ncase += 1
            end
            @test ncase == 4
        end
        # the Krylov steps of the robust solve are announced once per run (own loops, category 2)
        Jm._PF_ROBUST_WARNED[] = false
        A = Jm.sparse([1.0 2.0 0.0; 2.0 4.0 0.0; 0.0 0.0 1.0]); b = [1.0, 3.0, 1.0]       # inconsistent: the direct solve leaves a residual
        @test_logs (:warn, r"BiCGStab and GMRES steps use JDyn's own loops") match_mode=:any Jm._pf_lin_solve_robust(A, b, Dict{String,Any}("simul.allow_nonfinite_values" => false, "dynatol.f" => 1e-5))
        @test_logs Jm._pf_lin_solve_robust(A, b, Dict{String,Any}("simul.allow_nonfinite_values" => false, "dynatol.f" => 1e-5))
    end

    @testset "11: mode_compute=6 (gmhmaxlik.m) is Octave's, run for run; TaRB block optimisers and osr opt_algo 2 and 101 run" begin
        hexv(sv) = [reinterpret(Float64, parse(UInt64, sv[k:k+15]; base=16)) for k in 1:16:length(sv)]
        A = [2.0 0.3 0.1; 0.3 1.5 0.2; 0.1 0.2 1.0]; mu = [0.4, -0.2, 0.7]
        function fun(x)
            d = x - mu; q = 0.0
            for i in 1:3, j in 1:3; q = q + d[i] * A[i, j] * d[j]; end
            d2 = d .* d
            0.5 * q + 0.05 * ((d2[1] * d2[1] + d2[2] * d2[2]) + d2[3] * d2[3])
        end
        bounds = [-3.0 3.0; -3.0 1.0; -3.0 3.0]
        gopts = Dict{String,Any}("iterations" => 2, "number" => 400, "nclimb" => 500, "nscale" => 1200, "target" => 1 / 3, "silent" => true)
        cases = ((nothing, [0.5, Inf, 0.2], Dict{String,Any}()), (Jm.oinv(Matrix(A)), [0.5, 0.3, 0.2], Dict{String,Any}()),
                 (nothing, [0.5, 0.3, 0.2], Dict{String,Any}("InitialCovarianceMatrix" => "identity", "AcceptanceRateTarget" => 0.25)))
        L = readlines(joinpath(REF_M3, "gmh.txt"))
        with_octave() do
            for (k, (H0, pstd, oo)) in enumerate(cases)
                ref = hexv(strip(L[2k]))
                rng = Jm.OctaveRNG(7 + k)
                pm, hm, sc, mv, fc = Jm.gmhmaxlik(fun, zeros(3), H0, 0.8, bounds, pstd, gopts, oo, rng; replicate_dynare_bugs=true)
                got = vcat(pm, vec(hm), sc, mv, Float64(fc))
                @test bitsm.(got) == bitsm.(ref)
            end
        end
        @test_throws Jm.EstimationError Jm.gmhmaxlik(fun, zeros(3), nothing, 0.8, bounds, [1.0, 1.0, 1.0], gopts, Dict{String,Any}("InitialCovarianceMatrix" => "previous"), Jm.OctaveRNG(1))
        @test_throws Jm.EstimationError Jm.gmhmaxlik(fun, zeros(3), nothing, 0.8, bounds, [1.0, 1.0, 1.0], gopts, Dict{String,Any}("AcceptanceRateTarget" => 2.0), Jm.OctaveRNG(1))
        # the TaRB block optimisers: each finds the minimum of a smooth bowl on the block's bounds; the ones that do not exist are refused
        bowl(v) = (v[1] - 0.3)^2 + 2 * (v[2] + 0.1)^2 + 0.5 * v[1] * v[2]
        xstar = (let H = [2.0 0.5; 0.5 4.0]; H \ [0.6, -0.4] end)
        for md in (1, 3, 7, 8, 9, 101)
            xo = quietm(() -> Jm._tarb_block_optimiser(md, bowl, [1.0, 1.0], [-3.0, -3.0], [3.0, 3.0], Dict{String,Any}(), Random.Xoshiro(2)))
            @test maximum(abs.(xo .- xstar)) < 1e-2
        end
        @test_throws Jm.EstimationError Jm._tarb_block_optimiser(5, bowl, [1.0, 1.0], [-3.0, -3.0], [3.0, 3.0], Dict{String,Any}(), Random.Xoshiro(2))
        # osr with simulated annealing and solvopt reaches the csminwel optimum of Dynare's own OSR objective test
        osrdir = joinpath(get(ENV, "DYNARE_SRC", "/root/ref/dynare-7.2"), "tests", "optimal_policy", "OSR")
        if isdir(osrdir)
            fobj = Dict{Int,Float64}()
            for k in (4, 101, 2)
                d = mktempdir()
                full = read(joinpath(osrdir, "osr_obj_corr_algo_4.mod"), String)
                cut = findfirst("osr(opt_algo=4,silent_optimizer,order=1);", full)
                txt = replace(replace(full[1:last(cut)], "opt_algo=4," => "opt_algo=$k,"), "options_.osr.tolf=1e-20;" => "")           # the file's own checks follow the call: not run
                write(joinpath(d, "o.mod"), txt)
                # csminwel in Octave mode: with other rounding it may stop early (0.4936 or 0.4550 instead of 0.4425 in 2 of 12 runs whose starts differ by 1e-14 to 1e-10,
                # whatever the Lyapunov solver; left as Dynare has it)
                old = Jm.octave_exact()
                k == 4 && Jm.set_octave_exact!(true)
                ws = try quietm(() -> JDyn.dynare(joinpath(d, "o.mod"))) finally Jm.set_octave_exact!(old) end
                fobj[k] = only(ws.oo_.osr.objective_function)
            end
            @test fobj[101] ≈ fobj[4] rtol = 1e-3
            @test fobj[2] ≈ fobj[4] rtol = 1e-2
        end
    end

    @testset "7: unseeded gamma/beta/inverse gamma/Weibull draws come from Distributions.jl's samplers, announced once" begin
        # shape codes: 1 beta (p6, p7 = a, b on [p3, p4]), 2 gamma (p6 shape, p7 scale, shifted by p3), 4 inverse gamma 1 (s, nu), 6 inverse gamma 2, 8 Weibull (shape p6, scale p7)
        n = 5
        pr = Jm.Prior([1, 2, 4, 6, 8], zeros(n), zeros(n), [0.1, 0.5, 0.0, 0.0, 0.0], [0.9, Inf, Inf, Inf, Inf], [4.0, 3.0, 0.5, 2.0, 2.5], [2.0, 0.4, 6.0, 8.0, 1.5], string.(1:n))
        lb, ub = Jm.prior_bounds(pr, 0.0)
        Jm._UNSEEDED_DRAWS_WARNED[] = false
        rng = Random.Xoshiro(11)
        first = @test_logs (:warn, r"Distributions.jl's samplers") Jm.prior_draw(pr, lb, ub, rng)
        @test all(lb .<= first .<= ub)
        N = 40000
        D = Matrix{Float64}(undef, N, n)
        quietm(() -> for i in 1:N; D[i, :] = Jm.prior_draw(pr, lb, ub, rng); end)
        # means against the priors' (Dynare's moments: beta a/(a+b) scaled, gamma shape*scale + shift, inverse gamma 1/2, Weibull)
        sg(a) = Jm.SpecialFunctions.gamma(a)
        want = [0.1 + 0.8 * 4 / 6, 0.5 + 3 * 0.4, 0.5 * sg(0.5 / 2), 2.0 / (8 - 2), 1.5 * sg(1 + 1 / 2.5)]
        @test D[:, 1] |> mean ≈ want[1] atol = 0.01
        @test mean(D[:, 2]) ≈ want[2] rtol = 0.02
        @test mean(D[:, 4]) ≈ want[4] rtol = 0.03
        @test mean(D[:, 5]) ≈ want[5] rtol = 0.02
        # the sampler is Distributions.jl's: the same stream gives Distributions.jl's number
        r1 = Random.Xoshiro(3); r2 = Random.Xoshiro(3)
        D_ = Base.require(Jm, :Distributions)
        @test Jm._gamma_draw(r1, 2.5) == Base.invokelatest(() -> rand(r2, D_.Gamma(2.5, 1.0)))
        # an OctaveRNG (random=:octave) works with the samplers too
        ro = Jm.OctaveRNG(3)
        @test all(isfinite, [Jm._gamma_draw(ro, 0.7), Jm._beta_draw(ro, 2.0, 3.0), Jm._weibull_draw(ro, 2.0, 1.5), Jm._exponential_draw(ro)])
    end
end
