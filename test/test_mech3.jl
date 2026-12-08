# mech3 (docs/MECH3_PROGRESS.md): mechanical fidelity fixes, each against Octave 8.4 values.
include("common.jl")
using MAT, JDyn, Logging

@testset "Octave arithmetic in the interpreter (glibc exp/log/pow, vector norm, array .^2)" begin
    r = matread(joinpath(@__DIR__, "data", "mech3", "arith.mat"))
    x, y, v = vec(r["x"]), vec(r["y"]), vec(r["v"])
    ws = JDyn.mrun("""
        e = exp(y); l = log(x); l10 = log10(x); l2 = log2(x);
        p = zeros(numel(x),1); for i=1:numel(x), p(i) = x(i)^y(i); end
        pv = x.^y; sq_arr = x.^2; inv_arr = x.^(-1);
        sq_sc = zeros(numel(x),1); for i=1:numel(x), sq_sc(i) = x(i)^2; end
        sq_sc2 = zeros(numel(x),1); for i=1:numel(x), sq_sc2(i) = x(i).^2; end
        nrm = zeros(1000,1); for i=1:1000, nrm(i) = norm(v((i-1)*12+(1:12))); end
        nrmfro = norm(reshape(v(1:3000),30,100),'fro');
        """; variables=Dict{String,Any}("x" => reshape(x, :, 1), "y" => reshape(y, :, 1), "v" => reshape(v, :, 1)))
    for (a, b) in (("e", "e"), ("l", "l"), ("l10", "l10"), ("l2", "l2"), ("p", "p"), ("pv", "pv"), ("sq_arr", "sq_arr"), ("sq_sc", "sq_sc"),
                   ("sq_sc2", "sq_sc2"), ("inv_arr", "inv_arr"), ("nrm", "nrm"))
        got = vec(Float64.(ws[a])); want = vec(r[b])
        @test got == want
    end
    @test Float64(ws["nrmfro"]) == r["nrmfro"]
    # the sample is chosen so that the old Julia functions would have differed
    @test count(JDyn.JDynCore._vnorm(v[(i-1)*12+1:i*12]) != LinearAlgebra.norm(v[(i-1)*12+1:i*12]) for i in 1:1000) > 100
end

@testset "lyapunov=doubling and square_root_solver (Octave 8.4 / Dynare 7.2 runs of fs2000, mode_compute=4)" begin
    d = joinpath(@__DIR__, "data", "mech3")
    C = JDyn.JDynCore
    r = MAT.matread(joinpath(d, "lyap.mat"))
    for c in 1:3
        T, R, Q = r["T$c"], r["R$c"], r["Q$c"]
        QQ = C.omtimes(C.omtimes(R, Q), R; tb=true)
        P1, f = C.disclyap_fast_octave(T, QQ, 1e-16)
        @test !f && P1 == r["db$c"]                          # the MEX file's dgemm order, bit for bit
        @test C.lyapunov_srs(T, R, Q; oct=true) == r["srs$c"]   # SLICOT SB03OD through dlyapchol, bit for bit
    end
    for tag in ("db", "srs")
        ref = MAT.matread(joinpath(d, "lyap_est_$tag.mat"))
        w = mktempdir(); for f in ("fs2000_lyap_$tag.mod", "fsdat_simul.m"); cp(joinpath(d, f), joinpath(w, f)); end
        prev = JDyn.set_octave_exact!(true)
        local m
        try
            with_logger(NullLogger()) do
                m = JDyn.load(joinpath(w, "fs2000_lyap_$tag.mod"))
                est = JDyn.Estimation(m)
                @test est.options["lyapunov_" * tag] == true
                # the log posterior at Dynare's own mode is Dynare's, bit for bit (the optimiser's end point is another matter)
                ord = [findfirst(==(n), est.names) for n in ["stderr e_a", "stderr e_m", "alp", "bet", "gam", "mst", "rho", "psi", "del"]]
                th = zeros(9); th[ord] = vec(ref["mode"])
                @test JDyn.log_posterior(est, th) == ref["ld"]
            end
        finally
            JDyn.set_octave_exact!(prev)
        end
    end
end

@testset "mcmc-estimated-params-bounds: the sampler checks the prior support, Dynare's stale intersection under replicate_dynare_bugs" begin
    d = joinpath(@__DIR__, "data", "mech3")
    w = mktempdir(); for f in ("fs2000_lyap_db.mod", "fsdat_simul.m"); cp(joinpath(d, f), joinpath(w, f)); end
    m = with_logger(NullLogger()) do; JDyn.load(joinpath(w, "fs2000_lyap_db.mod")); end
    est = with_logger(NullLogger()) do; JDyn.Estimation(m); end
    C = JDyn.JDynCore
    mlb, mub = C.prior_bounds(est.prior, 0.0)
    est.ub[3] = est.ub[3] - 0.1                           # an estimated_params upper bound inside the prior support
    ids(f) = (lg = Test.TestLogger(min_level=Logging.Debug); with_logger(f, lg); String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug])
    local b1, b2
    C.reset_dynare_bug_warnings!()                        # one warning per bug and run
    @test ids(() -> (b1 = C._sampler_default_bounds(est, mlb, mub, false))) == ["mcmc-estimated-params-bounds"]
    C.reset_dynare_bug_warnings!()
    ids(() -> (b2 = C._sampler_default_bounds(est, mlb, mub, true)))
    @test b1[2] == mub && b2[2] == est.ub && b2[2] != mub
end

@testset "mode_compute=0 skips the whole optimisation block (additional_optimizer_steps left in options_)" begin
    d = joinpath(@__DIR__, "data", "mech3")
    w = mktempdir(); for f in ("fs2000_lyap_db.mod", "fsdat_simul.m"); cp(joinpath(d, f), joinpath(w, f)); end
    m = with_logger(NullLogger()) do; JDyn.load(joinpath(w, "fs2000_lyap_db.mod")); end
    est = with_logger(NullLogger()) do; JDyn.Estimation(m; additional_optimizer_steps=[4], mode_compute=0); end
    md = with_logger(NullLogger()) do; JDyn.posterior_mode(est; mode_compute=0, compute_hessian=false); end
    @test length(md.stages) == 1 && md.nfev == 0
end

@testset "B1: [info,oo_,options_,M_] = stoch_simul(M_,options_,oo_,var_list_) from the .mod file's MATLAB lines" begin
    dir = mktempdir()
    write(joinpath(dir, "fsf.mod"), """
var y; varexo e; parameters rho;
rho = 0.5;
model; y = rho*y(-1) + e; end;
shocks; var e; stderr 1; end;
stoch_simul(order=1, noprint, nograph);
r1 = oo_.var;
M_.params(1) = 0.9;
[info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list_);
r2 = oo_.var;
if abs(r1 - 1/(1-0.25)) > 1e-10 || abs(r2 - 1/(1-0.81)) > 1e-10
    error('function form of stoch_simul did not re-solve');
end
""")
    cd(dir) do
        @test JDyn.dynare("fsf.mod") !== nothing
    end
end
