# Tier-2 timing worker for JDyn (bench/tier2/tier2_jdyn.py).  One fresh process per test file:
#
#   julia --project=<jdyn> t2_worker.jl <mod file> <out json> <warm threshold s> <n warm short> <n warm long>
#
# Environment: T2_REPLICATE=1 (dynare(...; replicate_dynare_bugs=true)), T2_RNG=octave (random, particle_rng, mcmc_rng = :octave, as
# the acceptance worker), T2_ARGS (json list: the entry's dynare command-line options).
# Records: load_s = process start -> `using JDyn` done; the cold (first) dynare() call and warm repeats in this process, each split
# into the preprocessor (JDynCore's off-by-default timing hook `_PP_TIMER`, see JDynCore/src/model.jl) and the rest ("compute").
# The json is rewritten after every call, so a run that is killed or crashes keeps what it finished.
using JDyn, Logging

const T_LOADED = time()
function proc_age()
    try
        ticks = parse(Int, split(rsplit(read("/proc/self/stat", String), ")"; limit=2)[2])[20])
        boot = parse(Int, split(first(filter(l -> startswith(l, "btime"), readlines("/proc/stat"))))[2])
        time() - (boot + ticks / 100)
    catch
        NaN
    end
end
const LOAD_S = proc_age()
JDyn.console_output!(false)                    # what the .mod files print is not wanted here

const MOD, OUT = ARGS[1], ARGS[2]
const THR, NSHORT, NLONG = parse(Float64, ARGS[3]), parse(Int, ARGS[4]), parse(Int, ARGS[5])
const REPLICATE = get(ENV, "T2_REPLICATE", "") == "1"
const OCTAVE_RNG = get(ENV, "T2_RNG", "") == "octave"
const CMDARGS = let s = get(ENV, "T2_ARGS", "[]")       # a json list of strings, parsed without a JSON dependency
    String[m.captures[1] for m in eachmatch(r"\"((?:[^\"\\]|\\.)*)\"", s)]
end
const PP = JDyn.JDynCore._PP_TIMER
const REFUSAL = ("ModelError", "Unsupported", "EstimationError", "SmootherError", "NonlinearFilterError", "OptimalPolicyError",
                 "OSRError", "DiscretionaryPolicyError", "LoglinearError", "KOrderError", "ParseError")
JDyn._INTERACTIVE[] = false      # never show figures

jstr(s) = "\"" * replace(first(s, 600), "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\r" => " ", "\t" => " ") * "\""
call_json(c) = string("{\"call_s\": ", c[1], ", \"pre_s\": ", c[2], ", \"compute_s\": ", c[1] - c[2], "}")

function call()
    kw = merge(REPLICATE ? (; replicate_dynare_bugs=true) : (;), isempty(CMDARGS) ? (;) : (; extra_args=CMDARGS),
               OCTAVE_RNG ? (; random=:octave, particle_rng=:octave, mcmc_rng=:octave) : (;))
    PP[] = 0.0
    t = time_ns()
    Logging.with_logger(Logging.NullLogger()) do
        JDyn.dynare(MOD; kw...)
    end
    tot = (time_ns() - t) / 1e9
    pre = PP[]
    PP[] = -1.0
    (tot, pre)
end

function write_out(cold, warm, status, msg)
    parts = String["\"load_s\": $(LOAD_S)", "\"import_s\": $(LOAD_S)", "\"status\": $(jstr(status))",
                   "\"octave_exact\": $(JDyn.octave_exact())", "\"replicate_dynare_bugs\": $(REPLICATE)",
                   "\"rng\": $(jstr(OCTAVE_RNG ? "octave" : "julia"))",
                   "\"julia_threads\": $(Threads.nthreads())"]
    cold === nothing || push!(parts, "\"cold\": " * call_json(cold))
    push!(parts, "\"warm\": [" * join(call_json.(warm), ", ") * "]")
    isempty(msg) || push!(parts, "\"message\": " * jstr(msg))
    tmp = OUT * ".tmp"
    write(tmp, "{" * join(parts, ", ") * "}\n")
    mv(tmp, OUT; force=true)
end

function main()
    cd(dirname(abspath(MOD)))
    cold = nothing; warm = Tuple{Float64,Float64}[]
    try
        cold = call()
    catch e
        e isa InterruptException && rethrow()
        msg = sprint(showerror, e)
        st = (string(nameof(typeof(e))) in REFUSAL || occursin("not supported", msg)) ? "refused" : "error"
        write_out(nothing, warm, st, string(nameof(typeof(e))) * ": " * msg)
        return
    end
    write_out(cold, warm, "ok", "")
    n = cold[1] <= THR ? NSHORT : NLONG
    for i in 1:n
        try
            push!(warm, call())
        catch e
            e isa InterruptException && rethrow()
            write_out(cold, warm, "ok", "warm repeat failed: " * string(nameof(typeof(e))) * ": " * sprint(showerror, e))
            return
        end
        write_out(cold, warm, "ok", "")
    end
end
main()
