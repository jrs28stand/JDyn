# What a cold dynare() call compiles: julia --trace-compile=T --trace-compile-timing cold_probe.jl <mod file> <out json>   (cold_probe.py)
using JDyn, Logging
const CMDARGS = let s = get(ENV, "T2_ARGS", "[]"); String[m.captures[1] for m in eachmatch(r"\"((?:[^\"\\]|\\.)*)\"", s)]; end
JDyn._INTERACTIVE[] = false
function probe(mod, out)
    kw = merge(get(ENV, "T2_REPLICATE", "") == "1" ? (; replicate_dynare_bugs=true) : (;), isempty(CMDARGS) ? (;) : (; extra_args=CMDARGS),
               get(ENV, "PROBE_RNG", "") == "octave" ? (; random=:octave, particle_rng=:octave, mcmc_rng=:octave) : (;))      # as the timing worker
    cd(dirname(abspath(mod)))
    JDyn.JDynCore._PP_TIMER[] = 0.0
    res = @timed try
        Base.invokelatest(JDyn.dynare, mod; kw...); "ok"             # with the usual logger: printing the first warning is part of a cold call
    catch e
        first(sprint(showerror, e), 300)
    end
    t = time_ns(); st2 = haskey(ENV, "PROBE_ONCE") ? "" : try Logging.with_logger(() -> Base.invokelatest(JDyn.dynare, mod; kw...), Logging.NullLogger()); "ok" catch e "failed" end
    write(out, string("{\"status\": ", repr(replace(res.value, '\n' => ' ', '"' => ' ', '\\' => ' ', '$' => ' ')), ", \"cold\": ", res.time, ", \"compile\": ", res.compile_time,
        ", \"recompile\": ", res.recompile_time, ", \"gc\": ", res.gctime, ", \"pre\": ", JDyn.JDynCore._PP_TIMER[] / 2, ", \"second\": ", (time_ns() - t) / 1e9, "}\n"))
end
probe(ARGS...)
