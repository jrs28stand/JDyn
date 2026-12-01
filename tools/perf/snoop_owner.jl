# snoop_owner.jl CASE OUT : attribute inference time of the first call of CASE to the nearest JDyn-owned ancestor method and its src file.
using SnoopCompileCore
using JDyn
const D = "/tmp/perfmods"
const casefile = Dict("w_o1"=>"w.mod", "w_o2"=>"w_o2.mod", "sw_o1"=>"sw_minimal.mod", "fs_o1"=>"fs_o1.mod", "fs_o2"=>"fs_o2.mod", "fs_est"=>"fs_est.mod")
name = ARGS[1]; out = ARGS[2]
cd(D)
path = joinpath(D, casefile[name])
tinf = redirect_stdout(devnull) do
    @snoop_inference Base.invokelatest(JDyn.dynare, path)
end
using SnoopCompile
isjd(m) = m isa Method && Base.moduleroot(m.module) === JDyn
srcfile(m) = replace(string(m.file), r".*/src/" => "")
bymod = Dict{String,Tuple{Float64,Int}}()          # exclusive inference time / #MI by module root
byowner = Dict{String,Tuple{Float64,Int}}()        # by nearest JDyn ancestor method (name)
byownerfile = Dict{String,Tuple{Float64,Int}}()    # by nearest JDyn ancestor's file
function walk(node, owner)
    mi = Core.MethodInstance(node); m = mi.def
    own = isjd(m) ? m : owner
    ex = SnoopCompile.exclusive(node)
    mr = m isa Method ? string(Base.moduleroot(m.module)) : "toplevel"
    a = get(bymod, mr, (0.0, 0)); bymod[mr] = (a[1] + ex, a[2] + 1)
    k = own === nothing ? "(no JDyn ancestor)" : string(own.name)
    a = get(byowner, k, (0.0, 0)); byowner[k] = (a[1] + ex, a[2] + 1)
    kf = own === nothing ? "(no JDyn ancestor)" : srcfile(own)
    a = get(byownerfile, kf, (0.0, 0)); byownerfile[kf] = (a[1] + ex, a[2] + 1)
    for c in node.children; walk(c, own); end
end
for r in tinf.children; walk(r, nothing); end
open(out, "w") do io
    tot = sum(v[1] for v in values(bymod))
    println(io, "CASE $name total exclusive inference $(round(tot, digits=1)) s over $(sum(v[2] for v in values(bymod))) MIs")
    println(io, "\n== by module root (s, #MI)")
    for (k, (s, n)) in sort(collect(bymod), by = kv -> -kv[2][1])[1:min(15, length(bymod))]; println(io, rpad(k, 20), lpad(round(s, digits=2), 9), lpad(n, 8)); end
    println(io, "\n== by nearest JDyn ancestor FILE (inference time it causes incl. Base/dep specializations, #MI)")
    for (k, (s, n)) in sort(collect(byownerfile), by = kv -> -kv[2][1])[1:min(40, length(byownerfile))]; println(io, rpad(k, 34), lpad(round(s, digits=2), 9), lpad(n, 8)); end
    println(io, "\n== by nearest JDyn ancestor FUNCTION (top 40)")
    for (k, (s, n)) in sort(collect(byowner), by = kv -> -kv[2][1])[1:min(40, length(byowner))]; println(io, rpad(k, 40), lpad(round(s, digits=2), 9), lpad(n, 8)); end
end
println("wrote ", out)
