# snoop_inf.jl CASE OUT : SnoopCompile inference profile of the first call of CASE (see case.jl) in a fresh process.
# Run: JULIA_LOAD_PATH="@:/root/jl/perfenv:@stdlib" julia --project=<jdyn> snoop_inf.jl w_o1 out.txt
using SnoopCompileCore
using JDyn
const D = "/tmp/perfmods"
const casefile = Dict("w_o1"=>"w.mod", "w_o2"=>"w_o2.mod", "sw_o1"=>"sw_minimal.mod", "fs_o1"=>"fs_o1.mod", "fs_o2"=>"fs_o2.mod", "fs_est"=>"fs_est.mod")
name = ARGS[1]; out = ARGS[2]
cd(D)
path = joinpath(D, casefile[name])
Base.cumulative_compile_timing(true)
c0 = Base.cumulative_compile_time_ns(); t0 = time_ns()
tinf = redirect_stdout(devnull) do
    @snoop_inference Base.invokelatest(JDyn.dynare, path)
end
wall = (time_ns() - t0) / 1e9; cc = Base.cumulative_compile_time_ns()
using SnoopCompile
open(out, "w") do io
    ft = flatten(tinf)
    tot_incl = SnoopCompile.inclusive(tinf)
    ex = sum(t -> SnoopCompile.exclusive(t), ft)
    println(io, "CASE $name wall=$(round(wall, digits=1)) compile_total=$(round((cc[1]-c0[1])/1e9, digits=1)) inference_exclusive_sum=$(round(ex, digits=1)) inclusive_root=$(round(tot_incl, digits=1)) n_MI=$(length(ft))")
    # per source file of the method
    byfile = Dict{String,Tuple{Float64,Int}}()
    for t in ft
        mi = Core.MethodInstance(t)
        m = mi.def
        f = m isa Method ? (startswith(string(m.file), "/") && occursin("/src/", string(m.file)) ? replace(string(m.file), r".*/src/" => "src/") : string(m.module) * ":" * basename(string(m.file))) : "toplevel"
        a = get(byfile, f, (0.0, 0)); byfile[f] = (a[1] + SnoopCompile.exclusive(t), a[2] + 1)
    end
    println(io, "\n== inference exclusive time by file (s, #MI)")
    for (f, (s, n)) in sort(collect(byfile), by = kv -> -kv[2][1])[1:min(45, length(byfile))]
        println(io, rpad(f, 46), lpad(round(s, digits=2), 8), lpad(n, 7))
    end
    byfn = Dict{String,Tuple{Float64,Int}}()
    for t in ft
        mi = Core.MethodInstance(t); m = mi.def
        f = m isa Method ? string(m.module, ".", m.name) : "toplevel"
        a = get(byfn, f, (0.0, 0)); byfn[f] = (a[1] + SnoopCompile.exclusive(t), a[2] + 1)
    end
    println(io, "\n== top 40 methods by exclusive inference time (summed over specializations)")
    for (f, (s, n)) in sort(collect(byfn), by = kv -> -kv[2][1])[1:min(40, length(byfn))]
        println(io, rpad(f, 52), lpad(round(s, digits=2), 8), lpad(n, 7))
    end
    println(io, "\n== top 25 single MethodInstances")
    for t in sort(ft, by = t -> -SnoopCompile.exclusive(t))[1:min(25, length(ft))]
        println(io, round(SnoopCompile.exclusive(t), digits=3), "  ", string(Core.MethodInstance(t))[1:min(150, end)])
    end
    # entry points: inference roots, i.e. methods first inferred because of a runtime call (dynamic dispatch or first call from top level)
    roots = tinf.children
    println(io, "\n== inference roots (entry points): $(length(roots)); top 40 by inclusive time")
    for r in sort(roots, by = r -> -inclusive(r))[1:min(40, length(roots))]
        println(io, rpad(round(inclusive(r), digits=2), 7), string(Core.MethodInstance(r))[1:min(140, end)])
    end
    byroot = Dict{String,Tuple{Float64,Int}}()
    for r in roots
        m = Core.MethodInstance(r).def
        k = m isa Method ? string(m.module, ".", m.name) : "toplevel"
        a = get(byroot, k, (0.0, 0)); byroot[k] = (a[1] + inclusive(r), a[2] + 1)
    end
    println(io, "\n== inference roots aggregated by method name (incl. time, #roots)")
    for (k, (sv, n)) in sort(collect(byroot), by = kv -> -kv[2][1])[1:min(30, length(byroot))]
        println(io, rpad(k, 52), lpad(round(sv, digits=2), 8), lpad(n, 7))
    end
end
println("wrote ", out)
