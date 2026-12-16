# Round o2 (overnight tracing): every remaining difference to Octave 8.4 traced call by call; references in test/ref_o2 are Octave output of
# Dynare 7.2 itself (instrumented shadow copies of Dynare's .m files). Progress log with the trace evidence: docs/O2_PROGRESS.md.
include("common.jl")
using MAT
const Jo = JDyn.JDynCore
const REF_O2 = joinpath(@__DIR__, "ref_o2")
quieto(f) = with_logger(f, NullLogger())
with_octave(f) = (prev = JDyn.set_octave_exact!(true); try f() finally JDyn.set_octave_exact!(prev) end)
nbad(a, b) = size(a) == size(b) ? count(vec(a) .!== vec(b)) : typemax(Int)
run_ref_mod(name) = begin
    d = mktempdir(); cp(joinpath(REF_O2, name), joinpath(d, name))
    cd(d) do; quieto(() -> JDyn.dynare(joinpath(d, name); replicate_dynare_bugs=true, random=:octave)); end
end

@testset "o2" begin
    @testset "item 1: order-3 solution and k_order_simul of fs2000k3_m are Octave's, bit for bit" begin
        # Causes: (a) libjdyn_korder.so resolved liblapack to Julia's OpenBLAS (now its own dlmopen namespace on netlib, like libjdyn_mex.so);
        # (b) Dynare's thread pool (thread_pool.cc keeps its jobs in a std::map ordered by job address) adds the Faa di Bruno terms in an order
        # that depends on malloc state; deps/korder/thread_pool_order.patch makes it deterministic (reverse creation order), which is
        # what the first solve of a fresh Octave process does.
        with_octave() do
            ws = run_ref_mod("fs2000k3_m.mod")
            dr = ws.oo_["dr"]; O = matread(joinpath(REF_O2, "octave_dr_k3.mat"))["dr"]
            for k in ("g_0", "g_1", "g_2", "g_3", "ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")
                @test nbad(dr[k], O[k]) == 0
            end
            # variance decomposition, mean, variance, skewness, kurtosis of the simulated moments
            Oo = matread(joinpath(REF_O2, "octave_oo_k3.mat"))
            @test nbad(ws.oo_["variance_decomposition"], Oo["vd"]) == 0
        end
        with_octave() do
            d = matread(joinpath(REF_O2, "octave_kos_in.mat")); a = d["args"]; dr = a[10]
            tens = Dict{String,Any}("g_$i" => Matrix{Float64}(dr["g_$i"]) for i in 0:3)
            ov = Int.(vec(dr["order_var"])); y0 = vec(d["y0"])
            y = JDyn.mex_call("k_order_simul", 1, 3.0, Float64(a[2]), Float64(a[3]), Float64(a[4]), Float64(a[5]), Float64(a[6]), y0[ov],
                              Matrix{Float64}(a[8]), vec(a[9]), tens, false)[1]
            out = similar(y); out[ov, :] .= y
            @test nbad(out, d["y_"]) == 0
        end
    end

    @testset "item 1: variance decomposition by simulation uses Octave's sequential mean/var" begin
        # first divergence: var(y_sim_one_shock); Octave's var is a sequential sumsq, Julia's sum(; dims=1) reorders the additions
        D = matread(joinpath(REF_O2, "octave_vd_dbg.mat"))["DBG"]
        with_octave() do
            for j in 1:length(D["ysim"])
                @test nbad(Jo._ocolvar(Matrix{Float64}(D["ysim"][j])), vec(D["var"][j])) == 0
            end
        end
    end

    @testset "item 2: order-2 simulation (simult_.m case 2) and cov reproduce Octave on Octave's own dr" begin
        with_octave() do
            S = matread(joinpath(REF_O2, "octave_simult_order2.mat"))["S"]; dr = S["dr"]
            ov = Int.(vec(dr["order_var"])); ns = Int(S["nstatic"]); np = Int(S["nspred"]); sv = ov[ns+1:ns+np]
            d = Dict{String,Any}("ghx" => dr["ghx"], "ghu" => dr["ghu"], "ghxx" => dr["ghxx"], "ghxu" => dr["ghxu"], "ghuu" => dr["ghuu"],
                                 "ghs2" => vec(dr["ghs2"]), "ys" => vec(dr["ys"]), "order_var" => ov, "state_var" => sv, "order" => 2)
            y = JDyn.simulate(d, Matrix{Float64}(S["exo_simul"]); order=2, pruning=false, y0=vec(S["y0"]))
            yo = S["y_out"]
            @test nbad(permutedims(y), yo) == 0          # JDyn returns (periods, variables) in declaration order, Octave (variables, periods)
            C = matread(joinpath(REF_O2, "octave_cov_order2.mat"))
            @test nbad(Jo._octave_cov(C["y_"]), C["C"]) == 0
        end
    end

    @testset "item 3: smoother covariance of the shocks, QQ = R*Q*R' as Octave's dgemm sequence (Smets-Wouters, lik_init=2)" begin
        # first divergence of the SW smoother (missing_DiffuseKalmanSmootherH1_Z with Pinf = []): P(t+1) = T*P*L' + QQ with QQ = R*Q*R';
        # Julia's generic product differs from Octave's dgemm((R*Q), R') in 426/1600 entries.
        with_octave() do
            A = matread(joinpath(REF_O2, "octave_sw_smoother_dump.mat")); O = A["O"]; A = A["A"]
            R, Q = A["R"], A["Q"]
            @test count(R * Q * R' .!= Jo._sm(Jo._sm(R, Q), R; tb=true)) > 0       # the two products really differ on this data
            out = Jo._smoother_multivariate(A["T"], A["Z"], R, Q, A["H"], nothing, A["Pstar1"], A["Y"], [collect(1:Int(A["pp"])) for _ in 1:Int(A["smpl"])], 1,
                                            only(A["kalman_tol"]), only(A["diffuse_kalman_tol"]), false, false, true, nothing, nothing)
            @test nbad(out.alphahat, O["alphahat"]) == 0
            @test nbad(out.etahat, O["etahat"]) == 0
            @test nbad(out.updated, O["atilde"]) == 0
            @test nbad(out.P, O["P"]) == 0
            @test nbad(out.aK, O["aK"]) == 0
        end
    end

    @testset "item 4: th_autocovariances and compute_variance_decomposition products in Octave's dgemm order" begin
        # first divergence on AIM/fs2000_b1L1L: aa*V*aa' + bb*Sigma*bb' (58/256 entries differ with Julia's products, up to 2e-19)
        with_octave() do
            S = matread(joinpath(REF_O2, "octave_th_b1L1L.mat"))["S"]
            inv = Int.(vec(S["inv_order_var"])); ist = inv[Int.(vec(S["ivar"]))]
            aa = S["ghx"][ist, :]; bb = S["ghu"][ist, :]; v = S["Gamma_y"][1]; mk = .!isnan.(v)
            mine = Jo._om3t(aa, S["Vs"], aa) + Jo._om3t(bb, S["Sig"], bb); mine[abs.(mine) .< 1e-12] .= 0.0
            @test nbad(mine[mk], v[mk]) == 0
            Dv = matread(joinpath(REF_O2, "octave_cvd_b1L1L.mat"))["D"]
            for i in 1:length(Dv["V"])
                vx = diag(Jo._om3t(Dv["aa"], Dv["V"][i], Dv["aa"]) + Jo._om(Dv["b2"][:, i:i], permutedims(Dv["b2"][:, i:i])))
                @test nbad(vx, vec(Dv["vx2"][i])) == 0
            end
            ws = run_ref_mod("fs2000_b1L1L.mod")
            Oo = matread(joinpath(REF_O2, "octave_oo_b1L1L.mat"))["oo_"]
            @test nbad(ws.oo_["var"], Oo["var"]) == 0
            @test nbad(ws.oo_["variance_decomposition"], Oo["variance_decomposition"]) == 0
        end
    end
end
