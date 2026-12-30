# A model of the size of a user's (30 December 2026: 115 variables): the benchmark model of this folder and three more economies like it (no bound of their own, not observed),
# linked by small spillovers so that nothing is block diagonal: 126 variables, 61 states, 40 shocks, 10 series, one bound.
#   include("make_big.jl"); make_big(folder)      writes sw_big.mod, sw_big2.mod (order 2) sw_big_ivf.mod (no measurement errors, the shocks of the first economy only)
# and sw_big_lin.mod (without the bound)
# With `@#define RLB = 1.75` in the first line the bound binds in a third of the data's 110 quarters (sw_fin_data.txt); with RLB = -100 it never does.
function make_big(dir::AbstractString; n::Int=4)
    for (src, out) in (("sw_fin_me.mod", "sw_big.mod"), ("sw_fin2.mod", "sw_big2.mod"), ("sw_fin.mod", "sw_big_ivf.mod"))
        s = read(joinpath(@__DIR__, src), String)
        between(a, b) = (i = findfirst(a, s); j = findnext(b, s, last(i)); s[last(i)+1:first(j)-1])
        vars, exo = split(between("var ", ";")), split(between("varexo ", ";"))
        drop = ["labobs", "robs", "pinfobs", "dy", "dc", "dinve", "dw", "dcredit", "ewma", "epinfma"]        # observations and copies of shocks: the first economy only
        own = setdiff(vars, drop)
        k = findfirst(r"\nmodel[^;]*;", s)
        j = findnext("\nend;", s, last(k))
        eqs = [strip(replace(e, r"^\s*(//[^\n]*\n|\s)*"s => "")) for e in split(replace(s[last(k)+1:first(j)-1], r"//[^\n]*" => ""), ";")]
        eqs = [replace(e, r"^\[[^\]]*\]\s*"s => "") for e in eqs if !isempty(e) && !occursin("bind='zlb'", e)]        # the copies: ordinary times
        eqs = [e for e in eqs if !any(d -> startswith(e, d * "=") || startswith(e, d * " ="), drop)]
        names = Regex("\\b(" * join(vcat(own, exo), "|") * ")\\b")
        copies = IOBuffer()
        for i in 2:n, e in eqs
            e = replace(e, names => m -> "$(m)_$i")
            startswith(e, "b_$i =") && (e *= " + 0.05*b$(i == 2 ? "" : "_$(i - 1)")(-1)")
            startswith(e, "a_$i =") && (e = replace(e, "crhoa*" => "0.97*crhoa*") * " + 0.01*a$(i == n ? "" : "_$(i + 1)")(-1)")
            startswith(e, "g_$i =") && (e = replace(e, "crhog*" => "0.97*crhog*"))
            println(copies, e, ";")
        end
        t = s[1:first(k)-1] * s[first(k):last(k)] * replace(s[last(k)+1:first(j)-1], "y = ccy*c+ciy*inve+g " => "y = ccy*c+ciy*inve+g + " * join(("0.02*y_$i" for i in 2:n), " + ") * " ") *
            "\n" * String(take!(copies)) * s[first(j):end]
        t = replace(t, r"\bvar " => "var " * join(("$(v)_$i" for i in 2:n for v in own), " ") * " "; count=1)
        t = replace(t, r"\bvarexo " => "varexo " * join(("$(x)_$i" for i in 2:n for x in exo), " ") * " "; count=1)
        sd = Dict(m[1] => m[2] for m in eachmatch(r"var (\w+);\s*stderr\s*([\d.]+)", s) if m[1] in exo)
        t = replace(t, "\nestimated_params;" => "\nshocks;\n" * join(("var $(x)_$i; stderr $(sd[x]);\n" for i in 2:n for x in exo)) * "end;\nestimated_params;"; count=1)
        out == "sw_big_ivf.mod" && (t = replace(t, r"(var \w+_\d; stderr )[\d.]+" => s"\g<1>0"))                  # (the inversion filter: as many shocks as series)
        if out == "sw_big.mod"                                        # the same without the bound, for the ordinary filter
            u = replace(t, r"\[[^\]]*bind='zlb'[^\]]*\][^;]*;" => "", r"\noccbin_constraints;.*?\nend;"s => "", ",relax='zlb'" => "", "rlb=1.75;" => "rlb=-100;")
            write(joinpath(dir, "sw_big_lin.mod"), u)
        end
        write(joinpath(dir, out), "@#ifndef RLB\n@#define RLB = 1.75\n@#endif\n" * replace(t, "rlb=1.75;" => "rlb=@{RLB};"))
    end
end
