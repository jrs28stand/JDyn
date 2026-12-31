# The test files in groups, on any system:  julia tools/ci/run_tests.jl OUTDIR
# Each group of 6 files runs in its own Julia process (compiled code is never freed). A file that crashes or hangs is noted and the rest of its group
# goes on in a new process. Files that need pydyn's reference data are left out when JDYN_REF is not a folder. tools/ci/only.txt (names of test files), if
# there is one, limits the run. Writes OUTDIR/<k>.log and OUTDIR/summary.md; exit code 1 if anything failed.
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const OUT = abspath(ARGS[1]); mkpath(OUT)
const LIMIT = 60 * parse(Float64, get(ENV, "JDYN_CI_MINUTES", "40"))            # for one process
const T0 = time()
const BUDGET = 3600 * parse(Float64, get(ENV, "JDYN_CI_HOURS", "4.5"))          # for the whole run: GitHub stops a job after six hours

files = [String(m[1]) for m in eachmatch(r"\"(test_\w+\.jl)\"", read(joinpath(ROOT, "test", "runtests.jl"), String))]
only_ = joinpath(@__DIR__, "only.txt")
isfile(only_) && filter!(in(split(read(only_, String))), files)
needs_ref(f) = (t = read(joinpath(ROOT, "test", f), String); occursin(r"\bREF\b|JDYN_REF", t) && !occursin(r"const REF\b", t))
left_out = isdir(get(ENV, "JDYN_REF", "")) ? String[] : filter(needs_ref, files)
setdiff!(files, left_out)

"Run the files in one process; the files that ran to an end, those that failed, and what ended the process (\"\" if it finished)."
function group(k, fs)
    log = joinpath(OUT, "$k.log")
    p = open(log, "w") do io
        p = run(pipeline(ignorestatus(`$(Base.julia_cmd()) --project=$ROOT $(joinpath(ROOT, "test", "runtests.jl")) $fs`); stdin=devnull, stdout=io, stderr=io); wait=false)
        t = Timer(_ -> kill(p, Base.SIGKILL), LIMIT); wait(p); close(t); p
    end
    text = String(read(log)); started = [String(m[1]) for m in eachmatch(r"^=== (test_\w+\.jl)"m, text)]
    m = match(r"^failed: (.*)$"m, text)
    ended = m !== nothing || occursin(r"^all passed"m, text)
    bad = [String(m[1]) for m in eachmatch(r"^=== (test_\w+\.jl)\r?\n(?:(?!^=== ).*\r?\n)*?FAILED: "m, text)]
    m === nothing || (bad = String.(strip.(split(m[1], ","))))
    started, bad, ended ? "" : p.termsignal != 0 ? "signal $(p.termsignal)" : "exit code $(p.exitcode)"
end

passed, failed = String[], Tuple{String,String,Int}[]
k = 0
queue = [files[i:min(end, i + 5)] for i in 1:6:length(files)]
while !isempty(queue)
    global k += 1
    fs = popfirst!(queue)
    if time() - T0 > BUDGET
        foreach(f -> push!(failed, (f, "not run: out of time", k)), fs); continue
    end
    t = time(); started, bad, stop = group(k, fs)
    for f in started
        f in bad ? push!(failed, (f, "failed", k)) : (stop != "" && f == last(started)) ? push!(failed, (f, stop, k)) : push!(passed, f)
    end
    rest = setdiff(fs, started)
    if isempty(started); push!(failed, (first(fs), "did not start: $stop", k)); rest = fs[2:end]; end
    isempty(rest) || pushfirst!(queue, rest)
    println(k, "  ", round(Int, time() - t), " s  ", join(fs, " "), isempty(bad) && stop == "" ? "" : "   FAILED: $(join(bad, " ")) $stop"); flush(stdout)
end

"The lines of a log that say what went wrong in file `f`."
function reasons(k, f)
    out = String[]; here = false
    for l in eachline(joinpath(OUT, "$k.log"))
        startswith(l, "=== ") && (here = strip(l[4:end]) == f; continue)
        here && occursin(r"Test Failed at|Error During Test|^\s+Expression:|^\s+Evaluated:|^\s+\w*(Error|Exception)\b|^FAILED: |signal \(|EXCEPTION_", l) && push!(out, first(rstrip(l), 300))
        length(out) >= 40 && break
    end
    out
end
open(joinpath(OUT, "summary.md"), "w") do io
    println(io, "## JDyn on ", Sys.KERNEL, " ", Sys.ARCH, ", Julia ", VERSION, "\n\n", length(passed), " test files passed, ", length(failed), " failed, ", length(left_out),
            " left out (pydyn's reference data not available), ", round(Int, (time() - T0) / 60), " minutes\n")
    for (f, why, k) in failed
        println(io, "### ", f, ": ", why, " (", k, ".log)\n```")
        isfile(joinpath(OUT, "$k.log")) && foreach(l -> println(io, l), reasons(k, f))
        println(io, "```")
    end
    println(io, "\nLeft out: ", join(left_out, " "))
end
s = read(joinpath(OUT, "summary.md"), String); println(s)
haskey(ENV, "GITHUB_STEP_SUMMARY") && open(io -> write(io, first(s, 900_000)), ENV["GITHUB_STEP_SUMMARY"], "a")
exit(isempty(failed) ? 0 : 1)
