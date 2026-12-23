# Step 3 of tools/precompile (README.md): raw statement lists -> the packages' precompile_statements.txt, in the form that survives source changes.
# Run it with the SAME source that was traced:  julia --project=<traced checkout> tools/precompile/encode.jl RAWDIR <checkout to write to>
# With --add first, the statements are added to the lists' core part, and what no longer applies is taken out (add.py).
using JDynCore
module R end
const S = JDynCore.Statements
S.bind_modules!(R)
applies(l) = try Core.eval(R, S.decode(R, l).args[2]) isa Type catch; false end
if ARGS[1] == "--add"
    for (raw, dest) in (("warm.raw", "JDynWarm/src"), ("jdyn.raw", "src"), ("start.raw", "JDynStart/src"))
        path = joinpath(ARGS[3], dest, "precompile_statements.txt")
        old = readlines(path); k = something(findfirst(==("#full"), old), length(old) + 1)
        core = filter(l -> startswith(l, "precompile") && applies(l), old[1:k-1]); rest = filter(l -> startswith(l, "precompile") && applies(l), old[k:end])
        have = Set(core); n = 0
        for l in (isfile(joinpath(ARGS[2], raw)) ? eachline(joinpath(ARGS[2], raw)) : ())
            startswith(l, "precompile") || continue
            e = try replace(S.encode(R, l), "\n" => " ") catch; continue end
            (occursin(r"JDynCore\.var\"#\d+#\d+", e) || e in have) && continue
            push!(core, e); push!(have, e); n += 1
        end
        filter!(l -> !(l in have), rest)
        write(path, join(vcat(core, "#full", rest), "\n") * "\n")
        println(dest, ": ", n, " added, ", length(core), " in the core, ", length(rest), " more in full; ", length(old) - 1 - length(core) - length(rest) + n, " taken out")
    end
    exit()
end
for (raw, dest) in (("warm.raw", "JDynWarm/src"), ("jdyn.raw", "src"), ("start.raw", "JDynStart/src"))
    n = dropped = 0
    open(joinpath(ARGS[2], dest, "precompile_statements.txt"), "w") do io
        for l in eachline(joinpath(ARGS[1], raw))
            startswith(l, "#") && (println(io, l); continue)
            isempty(l) && continue
            e = try S.encode(R, l) catch; dropped += 1; continue end
            occursin(r"JDynCore\.var\"#\d+#\d+", e) && (dropped += 1; continue)        # a closure made at run time from the user's model
            n += 1; println(io, replace(e, "\n" => " "))
        end
    end
    println(dest, ": ", n, " statements (", dropped, " dropped)")
end
