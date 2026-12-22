# One long-lived Julia session with JDyn and Revise: edits under JDynCore/src are live in the next job (tools/dev/jr starts and uses it).
using Revise, JDyn, Test, Logging
const DIR = ARGS[1]; mkpath(DIR); foreach(f -> rm(joinpath(DIR, f); force=true), readdir(DIR))
JDyn._INTERACTIVE[] = false
touch(joinpath(DIR, "ready"))
while !isfile(joinpath(DIR, "stop"))
    jobs = sort(filter(endswith(".job"), readdir(DIR)); by=f -> parse(Int, first(split(f, '.'))))
    isempty(jobs) && (sleep(0.2); continue)
    id = first(split(jobs[1], '.')); src = read(joinpath(DIR, jobs[1]), String); rm(joinpath(DIR, jobs[1]))
    out = joinpath(DIR, id * ".out"); t = time(); ok = true
    open(out, "w") do io
        redirect_stdio(stdout=io, stderr=io) do
            try
                Revise.revise()
                m = Module(); Core.eval(m, :(using JDyn, Test, LinearAlgebra; include(p) = Base.include($m, p); eval(x) = Core.eval($m, x)))
                Base.invokelatest(Base.include_string, m, src, "job")
            catch e
                ok = false; Base.invokelatest(showerror, stdout, e, catch_backtrace()); println()
            finally
                JDyn.set_octave_exact!(get(ENV, "JDYN_OCTAVE_EXACT", "0") == "1")      # a job that fails must not leave Octave mode on
            end
        end
    end
    write(joinpath(DIR, id * ".done"), string(ok ? "ok" : "FAILED", " ", round(time() - t, digits=1), " s"))
end
