# Step 3 of tools/precompile (README.md): raw statement lists -> the packages' precompile_statements.txt, in the form that survives source changes.
# Run it with the SAME source that was traced:  julia --project=<traced checkout> tools/precompile/encode.jl RAWDIR <checkout to write to>
using JDynCore
module R end
const S = JDynCore.Statements
S.bind_modules!(R)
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
