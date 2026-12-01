# Tier-2 style benchmarks of the estimation hot paths (capabilities-and-profiling B11, B13, B14).
#   julia --project=. bench/rperf/bench.jl b11|b13|b14 [nwarm=5] [--alloc]
# Run single-threaded on an idle machine:  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
#   b11  Smets-Wouters 2007 (7 observables, 230 periods, tests/estimation/pct/SW_2007_fmincon_parallel.mod), one log-likelihood
#        evaluation at the initial values (the inner loop of estimation)
#   b13  posterior mode of fs2000 (csminwel from the initial values), `dynare()` end to end, mh_replic = 0
#   b14  RWMH of fs2000, 2 chains x 20,000 draws from the mode file of b13 (mode_compute=0), `dynare()` end to end
# Prints one line per run (seconds, bytes allocated) and the cold time, the median of the warm ones.
# A result fingerprint (hash of the bits of the key results) is printed so before/after can be compared with `==`.
using JDyn, Logging, Statistics, SHA, Printf, MAT
const DYN = get(ENV, "DYNARE_SRC", "/root/ref/dynare-7.2")
const WHAT = ARGS[1]
const NW = length(ARGS) >= 2 && !startswith(ARGS[2], "--") ? parse(Int, ARGS[2]) : 5
const ALLOC = "--alloc" in ARGS

bits(x::AbstractArray{Float64}) = bytes2hex(sha1(reinterpret(UInt8, vec(Array(x)))))
bits(x::Real) = bytes2hex(sha1(reinterpret(UInt8, [Float64(x)])))

function scratch(name, files)
    d = mktempdir(; prefix="rperf_$(name)_")
    for (src, dst) in files
        cp(src, joinpath(d, dst); force=true)
    end
    d
end

function timed(f, label; n=NW)
    ts = Float64[]; al = Float64[]; res = nothing
    for i in 1:(n + 1)
        GC.gc()
        a0 = Base.gc_bytes()
        t = @elapsed(res = f())
        push!(ts, t); push!(al, (Base.gc_bytes() - a0) / 1e6)
        @printf("%s run %d: %.4f s  alloc %.1f MB%s\n", label, i, t, al[end], i == 1 ? "  (cold)" : "")
    end
    @printf("%s SUMMARY cold %.4f s, warm median %.4f s (min %.4f), warm alloc median %.1f MB\n", label, ts[1], median(ts[2:end]), minimum(ts[2:end]), median(al[2:end]))
    res
end

if WHAT == "b11"
    d = scratch("b11", [("$DYN/tests/estimation/pct/SW_2007_fmincon_parallel.mod", "sw.mod"), ("$DYN/tests/estimation/pct/usmodel_data.mat", "usmodel_data.mat")])
    src = read(joinpath(d, "sw.mod"), String)
    i = findfirst("estimation(", src)
    src = src[1:first(i)-1]
    # three declared-but-unused parameters of the model file are never set (NaN): JDyn rejects NaN parameters, so give them values
    src = replace(src, "steady_state_model;" => "ccs=0; cinvs=0; crdpi=0;\nsteady_state_model;"; count=1)
    src = src * "estimation(datafile=usmodel_data, mode_compute=0, first_obs=1, presample=4, lik_init=2, prefilter=0, mh_replic=0, nograph, nodiagnostic, nobs=230);\n"
    write(joinpath(d, "sw.mod"), src)
    cd(d)
    t0 = time()
    m = with_logger(NullLogger()) do; JDyn.load(joinpath(d, "sw.mod")); end
    dat = matread(joinpath(d, "usmodel_data.mat"))
    table = Dict{String,Vector{Float64}}(k => vec(Float64.(v)) for (k, v) in dat)
    est = JDyn.Estimation(m; statement=0, data=table, first_obs=1, presample=4, lik_init=2, prefilter=0)
    @printf("b11 setup %.2f s; %d states, %d estimated parameters, %d obs, %d periods\n", time() - t0, length(m.endo_names), est.n, length(est.varobs), est.nobs)
    th = Float64.(est.x0)
    isdefined(JDyn, :STEADY_STATE_REUSE) && (JDyn.STEADY_STATE_REUSE[] = false)        # time the whole evaluation (steady state and solution included), not a cache hit
    JDyn.log_likelihood(est, th); println("last_info: ", est.last_info, " x0 len ", length(th))
    ll = timed(() -> JDyn.log_likelihood(est, th), "b11 loglik"; n=NW * 10)
    println("b11 FINGERPRINT loglik=", ll, " bits=", bits(ll))
elseif WHAT in ("b13", "b14")
    d = scratch(WHAT, [("$DYN/tests/estimation/fs2000.mod", "fs.mod"), ("$DYN/tests/estimation/fsdat_simul.m", "fsdat_simul.m")])
    src = read(joinpath(d, "fs.mod"), String)
    i = findfirst("estimation(", src)
    head = src[1:first(i)-1]
    est_stmt = WHAT == "b13" ?
        "estimation(order=1,silent_optimizer,datafile=fsdat_simul,nobs=192,loglinear,mode_compute=4,mh_replic=0,nograph,nodiagnostic);\n" :
        "estimation(order=1,silent_optimizer,datafile=fsdat_simul,nobs=192,loglinear,mode_compute=4,mh_replic=20000,mh_nblocks=2,mh_jscale=0.8,nograph,nodiagnostic);\n"
    write(joinpath(d, "fs.mod"), head * est_stmt)
    cd(d)
    kw = (; random=:octave, particle_rng=:octave, mcmc_rng=:octave)
    ws = timed(() -> with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "fs.mod"); kw...); end, WHAT; n=WHAT == "b13" ? NW : max(NW - 2, 2))
    oo = ws.oo_
    mode = oo["posterior_mode"]
    vals = Float64[]
    for k in mode._keys, kk in (mode[k] isa JDyn.MStruct ? mode[k]._keys : String[])
        push!(vals, Float64(mode[k][kk]))
    end
    println(WHAT, " FINGERPRINT mode bits=", bits(vals), " n=", length(vals))
    if WHAT == "b14"
        pm = oo["posterior_mean"]
        pv = Float64[]
        for k in pm._keys, kk in (pm[k] isa JDyn.MStruct ? pm[k]._keys : String[])
            push!(pv, Float64(pm[k][kk]))
        end
        println("b14 FINGERPRINT posterior_mean bits=", bits(pv))
    end
else
    error("unknown benchmark $WHAT")
end
