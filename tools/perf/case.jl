# case.jl NAME : one fresh-process first-call measurement. Run with `julia --project=<jdyn> case.jl NAME`.
# Prints load time, case time and the share of the case time spent compiling (Base.cumulative_compile_time_ns).
Base.cumulative_compile_timing(true)
t0 = time_ns()
using JDyn
t_load = (time_ns() - t0) / 1e9
const D = get(ENV, "PERFMODS", "/tmp/perfmods")
name = ARGS[1]
function run_case(name)
    cd(D)
    if name == "load"; return nothing
    elseif name == "w_o1"; Base.invokelatest(dynare, joinpath(D, "w.mod"))
    elseif name == "w_o2"; Base.invokelatest(dynare, joinpath(D, "w_o2.mod"))
    elseif name == "sw_o1"; Base.invokelatest(dynare, joinpath(D, "sw_minimal.mod"))
    elseif name == "fs_o1"; Base.invokelatest(dynare, joinpath(D, "fs_o1.mod"))
    elseif name == "fs_o2"; Base.invokelatest(dynare, joinpath(D, "fs_o2.mod"))
    elseif name == "fs_est"; Base.invokelatest(dynare, joinpath(D, "fs_est.mod"))
    else error("unknown case $name") end
end
c0 = Base.cumulative_compile_time_ns()
t1 = time_ns()
redirect_stdout(devnull) do
    run_case(name)
end
t_case = (time_ns() - t1) / 1e9
cc = Base.cumulative_compile_time_ns(); tc = (cc[1] - c0[1]) / 1e9; trc = (cc[2] - c0[2]) / 1e9
println("CASE $name: load=$(round(t_load, digits=2))s case=$(round(t_case, digits=2))s compile_in_case=$(round(tc, digits=2))s (of which recompile $(round(trc, digits=2))s)")
t2 = time_ns()
redirect_stdout(devnull) do
    run_case(name)
end
println("CASE $name second call: $(round((time_ns() - t2) / 1e9, digits=2))s")
