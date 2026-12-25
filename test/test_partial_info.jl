# stoch_simul(partial_information) (src/partial_info.jl, src/results_pinfo.jl) against Dynare 7.2 under Octave 8.4 and against models whose solution is known.
# References: test/ref_pinfo is pydyn's tests/data/partial_info (cases) with expected.npz (oo_ of Dynare runs) rewritten as expected.mat (per array its shape and up to 20 values).
include("common.jl")
using JDyn: MStruct, Cell

const PI_ = joinpath(@__DIR__, "ref_pinfo")
const JC = JDyn.JDynCore
const PI_KEEP = ("dr", "irfs", "autocorr", "contemporaneous_correlation", "steady_state", "keep")

function pi_run(name; text=nothing, exact=false, rep=false, dir=mktempdir(), logger=NullLogger(), kw...)
    f = joinpath(dir, name * ".mod")
    text === nothing ? cp(joinpath(PI_, name * ".mod"), f; force=true) : write(f, text)
    was = JDyn.set_octave_exact!(exact)
    try
        with_logger(() -> redirect_stdout(() -> dynare(f; random=:octave, replicate_dynare_bugs=rep, kw...), devnull), logger)
    finally
        JDyn.set_octave_exact!(was)
    end
end
pi_warned(name; kw...) = (ws = pi_run(name; kw...); (ws, filter(startswith("pinfo-"), JC.dynare_bugs_warned())))
pi_message(name; kw...) = try pi_run(name; kw...); "" catch e; sprint(showerror, e) end
function pi_flat!(out, x, pre)
    if x isa MStruct
        for k in keys(x); pi_flat!(out, x[k], isempty(pre) ? String(k) : pre * "." * String(k)); end
    elseif x isa Cell
        for (i, v) in enumerate(x.items); pi_flat!(out, v, pre * "{$i}"); end
    elseif x isa Union{Number,AbstractArray{<:Number}}
        out[pre] = x
    end
    out
end
function pi_collect(ws)
    out = Dict{String,Any}()
    for k in PI_KEEP; haskey(ws.oo_, k) && pi_flat!(out, ws.oo_[k], k); end
    out
end
function pi_sample(a)
    a = a isa Number ? fill(a, 1, 1) : a
    v = vec(collect(a))
    collect(Float64, ndims(a) == 1 ? (length(a), 1) : size(a)), v[1:max(1, length(v) ÷ 20):end]
end
pi_vec(x) = x isa AbstractArray ? vec(x) : [x]
const PI_EXPECTED = let d = matread(joinpath(PI_, "expected.mat"))
    Dict(String(n) => (pi_vec(s), pi_vec(v)) for (n, s, v) in zip(vec(d["names"]), vec(d["shapes"]), vec(d["values"])))
end
const PI_CASES = sort(unique(first.(split.(collect(keys(PI_EXPECTED)), "|"))))
pi_wanted(name) = Dict(k[length(name)+2:end] => v for (k, v) in PI_EXPECTED if startswith(k, name * "|"))

@testset "as Dynare, bit for bit in Octave mode: $name" for name in PI_CASES
    got, want = pi_collect(pi_run(name; exact=true, rep=true)), pi_wanted(name)
    empty_(x) = x isa AbstractArray && isempty(x)
    @test sort([k for (k, v) in got if !empty_(v)]) == sort([k for (k, (s, _)) in want if prod(s) > 0])
    bad = String[]
    for (k, (shape, v)) in want
        haskey(got, k) || continue
        s, w = pi_sample(got[k])
        ok = s == shape && (isequal(w, v) || (name == "osrpi" && isapprox(w, v; rtol=1e-9)))         # osrpi: the parameters come from an optimiser
        ok || push!(bad, k)
    end
    @test bad == String[]
end

@testset "default mode, Dynare's algorithm: $name" for name in setdiff(PI_CASES, ("osrpi", "unstablenp"))
    got, bad = pi_collect(pi_run(name; rep=true)), String[]
    for (k, (shape, v)) in pi_wanted(name)
        # order, complex phase or (without the reference LAPACK) the basis of the state differ
        if any(startswith(k, p) for p in ("dr.", "keep.")) && !any(endswith(k, p) for p in (".ys", "rank", "PI_FL_RANK", "PI_eu"))
            (endswith(k, "eigval") || endswith(k, "PI_gev") || !JDyn.ref_available() || name == "ramseyq") && continue
        end
        s, w = pi_sample(got[k])
        big = maximum(x -> isfinite(x) ? abs(x) : 0.0, v; init=0.0)
        ok = s == shape && all(i -> isequal(w[i], v[i]) || abs(w[i] - v[i]) <= 1e-6 * abs(v[i]) + 1e-8 * max(1.0, big), eachindex(v))
        ok || push!(bad, k)
    end
    @test bad == String[]
end

# ------------------------------------------------------------------------------------------ against solutions known otherwise
"y = b*E_t y(+1) + z + k*w when agents see s = z + n and w: E_t z(+j) from the scalar Kalman filter."
function by_hand(se, sn, sv; T=8)
    b, r, rw, k = 0.9, 0.8, 0.5, 0.3
    P = se^2
    for _ in 1:2000
        K = P / (P + sn^2)
        P = r * r * P * (1 - K) + se^2
    end
    K = P / (P + sn^2)
    out = Dict{String,Vector{Float64}}()
    for (name, size) in (("e", se), ("n", sn), ("v", sv))
        z = zz = w = 0.0
        out["y_$name"] = map(1:T) do t
            hit = t == 1 ? size : 0.0
            z = r * z + (name == "e" ? hit : 0.0)
            w = rw * w + (name == "v" ? hit : 0.0)
            zz = r * zz + K * (z + (name == "n" ? hit : 0.0) - r * zz)
            z + k * w + b * (r * zz / (1 - b * r) + k * rw * w / (1 - b * rw))
        end
    end
    out
end
pi_irfs(ws) = Dict(k => vec(ws.oo_.irfs[k]) for k in keys(ws.oo_.irfs))
off(res, truth) = maximum(maximum(abs, res[k] - w) / maximum(abs, w) for (k, w) in truth)
pi_hand() = read(joinpath(PI_, "hand.mod"), String)
setting(text, value) = replace(text, "stoch_simul(" => "options_.partial_information_measurement_error = $value;\nstoch_simul(")
const PI_CMD = "contemporaneous_correlation,nograph"

@testset "the solution by hand (pinfo-added-measurement-error)" begin
    want = by_hand(1e-3, 0.7e-3, 0.4e-3)
    @test off(pi_irfs(pi_run("hand")), by_hand(1, 0.7, 0.4)) < 1e-12
    ws, ids = pi_warned("scaled")
    @test off(pi_irfs(ws), want) < 1e-12 && ids == ["pinfo-added-measurement-error"]
    ws, ids = pi_warned("scaled"; rep=true)
    @test off(pi_irfs(ws), want) > 0.3 && ids == ["pinfo-added-measurement-error"]
end

@testset "the measurement error set to Dynare's gives Dynare's numbers: $name" for name in ("hand", "scaled", "ar2", "sing")
    text = setting(read(joinpath(PI_, name * ".mod"), String), "1e-6")
    want = filter(kv -> startswith(kv.first, "irfs.") || startswith(kv.first, "autocorr") || startswith(kv.first, "contemp"), pi_wanted(name))
    for exact in (false, true)
        ws, ids = pi_warned(name; text=text, exact=exact, rep=exact)
        @test ids == []
        got = pi_collect(ws)
        @test all(want) do (k, (s, v))
            w = pi_sample(got[k])[2]
            exact ? isequal(w, v) : isapprox(w, v; rtol=1e-6, atol=1e-8 * maximum(abs, v; init=0.0))
        end
    end
end

@testset "partial_information_measurement_error" begin
    hand = pi_hand()
    want = by_hand(1, sqrt(0.7^2 + 0.3^2), 0.4)["y_e"]           # an error of s is a larger shock n
    me = replace(hand, "var e; stderr 1;" => "var e; stderr 1; var s; stderr 0.3;")
    for text in (setting(hand, "[0.09 0]"), setting(hand, "[0.09; 0]"), me, setting(me, "[0.5 0]"))
        ws, ids = pi_warned("hand"; text=text)
        @test !("pinfo-added-measurement-error" in ids)
        @test pi_irfs(ws)["y_e"] ≈ want rtol = 1e-11
    end
    ws = pi_run("hand")
    with_logger(NullLogger()) do
        redirect_stdout(devnull) do
            JDyn.stoch_simul!(ws, ["y"]; partial_information=true, irf=8, partial_information_measurement_error=[0.09, 0.0])
        end
    end
    @test vec(ws.oo_.irfs.y_e) ≈ want rtol = 1e-11
    for bad in ("-1e-6", "NaN", "Inf", "[1 2 3]", "'a'", "[1e-6 -1]")
        @test occursin("variance of a measurement error", pi_message("hand"; text=setting(hand, bad)))
    end
end

@testset "observed variables without information: $extra" for extra in ("s2 = s; a = y - y(-1);", "s2 = s + 2*w; a = y - y(-1);", "s2 = 0*s; a = y - y(-1);",
                                                                        "s2 = w(-1) - rhow*w(-2); a = y - y(-1);", "s2 = 1e-4*s; a = y - y(-1);")
    text = replace(pi_hand(), "var y z s a w;" => "var y z s a w s2;", "a = y - y(-1);" => extra, "varobs s w;" => "varobs s w s2;")
    want, got = pi_irfs(pi_run("hand")), pi_irfs(pi_run("hand"; text=text))
    @test maximum(maximum(abs, got[k] - v) for (k, v) in want) < 1e-11
end

pi_full(text; kw...) = map((text, replace(text, "partial_information," => ""))) do t
    ws = pi_run("case"; text=t, kw...)
    pi_irfs(ws), ws.oo_.contemporaneous_correlation, ws.oo_.autocorr.items[3]
end
@testset "everything observed is the ordinary solution: $name" for (name, key) in (("novarobs", ""), ("corrsh", "pinfo-responses-correlated-shocks"), ("rbclog", "pinfo-loglinear"),
                                                                                   ("leads", ""), ("sing", ""), ("unit", "pinfo-unit-root-moments"))
    text = replace(read(joinpath(PI_, name * ".mod"), String), r"varobs [^;]*;" => "")
    function differences(out)
        (a, ca, aa), (b, cb, ab) = out
        off(a, filter(kv -> maximum(abs, kv.second) > 1e-10, b)), isapprox(ca, cb; atol=1e-5, nans=true) && isapprox(aa, ab; atol=1e-5, nans=true)
    end
    o, same = differences(pi_full(text))
    @test o < 1e-11 && same
    if !isempty(key)
        o, same = differences(pi_full(text; rep=true))
        @test o > 0.01 || !same
    end
end

@testset "measurement errors (pinfo-measurement-error-rows, pinfo-responses-no-measurement-error)" begin
    both = replace(pi_hand(), "var e; stderr 1;" => "var e; stderr 1; var s; stderr 0.3; var w; stderr 0.2;")
    @test occursin("nonconformant", pi_message("hand"; text=both, rep=true))
    @test pi_warned("hand"; text=both)[2] == ["pinfo-measurement-error-rows", "pinfo-responses-no-measurement-error"]
    one = replace(pi_hand(), "var e; stderr 1;" => "var e; stderr 1; var s; stderr 0.3;", "stderr 0.4;" => "stderr 0;", "varobs s w;" => "varobs s;")
    want = Dict("y_e" => by_hand(1, sqrt(0.7^2 + 0.3^2), 0.4)["y_e"])
    @test off(pi_irfs(pi_run("hand"; text=one)), want) < 1e-11
    ws, ids = pi_warned("hand"; text=one, rep=true)
    @test off(pi_irfs(ws), want) > 0.01 && "pinfo-responses-no-measurement-error" in ids
end

@testset "a singular block (pinfo-singular-block)" begin
    a22(x, obs) = """var y k u s; varexo e v; model(linear); k = 1.5*k(-1) - y + e; y(+1) = $(x)0.4*k(-1) + 0.3*u(-1); u = 0.7*u(-1) + v; s = k + 0.5*u; end;
shocks; var e; stderr 1; var v; stderr 0.5; end; $obs
stoch_simul(order=1,partial_information,irf=8,contemporaneous_correlation,nograph);"""
    @test all(occursin("A22", pi_message("m"; text=a22("", "varobs s;"), rep=r)) for r in (false, true))
    @test "pinfo-singular-block" in pi_warned("m"; text=a22("1e-14*y + ", ""), rep=true)[2]
    @test occursin("A22", pi_message("m"; text=a22("1e-14*y + ", "varobs s;")))
    (a, ca, _), (b, cb, _) = pi_full(a22("", ""))
    @test off(a, filter(kv -> maximum(abs, kv.second) > 1e-10, b)) < 1e-11 && isapprox(ca, cb; atol=1e-10)
end

@testset "a badly conditioned but regular matrix (pinfo-near-singular)" begin
    a0, a1, a2, PSI = [0.0 0 0; 0 0 0; 0 0 0.5], [1.0 0 0.2; 0 3e-9 1e-9; 0.1 0 1.0], [0.5 0 0; 0 1e-9 0; 0 0 0.0], reshape([1.0, 0, 0], 3, 1)
    @test_throws JC.PartialInfoError JC.pi_gensys(a0, a1, a2, PSI, 1)
    sol = JC.pi_gensys(a0, a1, a2, PSI, 1; invert=() -> true)
    s = [1.0, 1e9, 1.0]                                          # the same equations
    scaled = JC.pi_gensys(a0, a1 .* s, a2 .* s, PSI, 1; invert=() -> error("not asked for a well conditioned matrix"))
    @test sol.G1pi ≈ scaled.G1pi && sol.nmat ≈ scaled.nmat
end

@testset "where Dynare stops" begin
    cmd(x) = replace(pi_hand(), PI_CMD => x)
    @test occursin("AIM solver is not compatible", pi_message("hand"; text=cmd("nograph,aim_solver")))
    base = pi_irfs(pi_run("hand"))
    for (c, what, key) in (("noprint", "PCL_varobs", "pinfo-noprint"), ("nograph,nocorr", "DELTA", "pinfo-nocorr"))
        ws, ids = pi_warned("hand"; text=cmd(c))
        @test key in ids && all(pi_irfs(ws)[k] == base[k] for k in keys(base))
        @test occursin(what, pi_message("hand"; text=cmd(c), rep=true))
    end
    explosive = replace(pi_hand(), "varobs s w;" => "set_param_value('rho',1.2);\nvarobs s w;")
    @test occursin("no stable equilibrium", pi_message("hand"; text=explosive))
    @test occursin("indeterminacy", pi_message("hand"; text=explosive, rep=true))
    det = """var c a y; varexo e n; varexo_det d; parameters ro; ro=0.9; model(linear); c = 0.4*c(+1)+a+n+d; y=c; a=ro*a(-1)+e; end;
shocks; var e; stderr 1; var n; stderr 1; end; varobs y;\nstoch_simul(order=1,partial_information,nograph);\n"""
    @test occursin("varexo_det", pi_message("d"; text=det))
    expe = replace(det, "varexo_det d;" => "", "c(+1)+a+n+d" => "EXPECTATION(0)(c(+1))+a+n")
    @test occursin("does not support EXPECTATION(0)", pi_message("e"; text=expe))
end

@testset "parameters of the steady state file, a row of observed names" begin
    text = """var c a; varexo e; parameters ro g; ro=0.9; g=1; model; c = 0.4*c(+1)+a+g; a=ro*a(-1)+e; end;
steady_state_model; g=2; a=0; c=g/0.6; end; shocks; var e; stderr 1; end; varobs c;
stoch_simul(order=1,partial_information,nograph);"""
    for (rep, g) in ((false, 2), (true, 1))
        ws, ids = pi_warned("p"; text=text, rep=rep)
        @test ws.M_.params[2] == g && "pinfo-steady-state-parameters" in ids
        @test "pinfo-varobs-row" in pi_warned("rowobs"; rep=rep)[2]
    end
end

@testset "files, options, messages" begin
    d = mktempdir()
    ws = pi_run("hand"; dir=d)
    m, f = JC.mat_read(joinpath(d, "hand", "Output", "hand_PCL_moments")), JC.mat_read(joinpath(d, "hand_PCL_PtInfoIRFs_2_n"))
    @test size(m["COV_YR0"]) == size(m["AutoCOR_YRk"]) == size(m["COR_Y"]) == (5, 5)
    @test f["irfmat"][1, 1:8] == vec(ws.oo_.irfs.y_n) && size(f["irfst"]) == (16, 9)
    @test ws.options_.partial_information == 0
    @test_logs (:warn, r"does not use the options periods, hp_filter") match_mode = :any pi_run("hand"; text=replace(pi_hand(), PI_CMD => "nograph,periods=100,hp_filter=1600"), logger=current_logger())
end

@testset "commands that need the ordinary decision rules stop afterwards" begin
    for more in ("forecast;", "yy=simult_(M_,options_,oo_.dr.ys,oo_.dr,zeros(2,M_.exo_nbr),1);")
        @test occursin(r"order_var", pi_message("hand"; text=pi_hand() * "\n" * more))
    end
end

@testset "estimation uses the full information likelihood, without the classical smoother" begin
    text = split(pi_hand(), "varobs")[1] * """varobs s w;
stoch_simul(order=1,periods=120,irf=0,nograph,nomoments);
dd.s=oo_.endo_simul(3,:)'; dd.w=oo_.endo_simul(5,:)'; save('xd.mat','-struct','dd');
estimated_params; rho,0.8,0,0.99; end;
estimation(datafile=xd,order=1,mode_compute=4,nograph,mh_replic=0MORE);"""
    a = pi_run("casea"; text=replace(text, "MORE" => ",partial_information"))
    b = pi_run("caseb"; text=replace(text, "MORE" => ""))
    @test a.oo_.mle_mode.parameters.rho == b.oo_.mle_mode.parameters.rho
    @test !haskey(a.oo_, "SmoothedVariables") && haskey(b.oo_, "SmoothedVariables")
end
