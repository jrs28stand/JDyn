"""
JDynWarm holds no code: it is the first half of JDyn's install-time compilation (the statements of `precompile_statements.txt`, native code
for JDynCore's functions). JDyn loads it and adds the second half. Two packages, because Julia compiles a package in one process and
all of it in one would need more than 4 GB of memory. See tools/precompile/README.md.
"""
module JDynWarm
using JDynCore
module _PC end
const _OWN = Core.CodeInstance[]                                 # compiled copies of methods of earlier images (JDynStart's statements.jl)
const _FILE = joinpath(@__DIR__, "precompile_statements.txt")
include_dependency(_FILE)
if ccall(:jl_generating_output, Cint, ()) == 1 && JDynCore._precompile_level() in ("estimation", "full")
    Base.invokelatest(JDynCore.Statements.run, _PC, _FILE, "JDynWarm", _OWN; full=JDynCore._precompile_level() == "full")
end
__init__() = JDynCore.Statements.register!(_OWN)
end
