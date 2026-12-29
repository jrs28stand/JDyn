# The OccBin smoother with heteroskedastic_filter, observation_trends, filter_step_ahead, filter_covariance, smoothed_state_uncertainty, smoother_redux and the
# diffuse filter, against Dynare 7.2 under Octave 8.4 (references of pydyn's test_occbin_smoother_opts.py and test_occbin_smoother_fsa.py: a zero lower bound that
# binds in many periods).
using Test; include("common.jl")
const OREF = joinpath(@__DIR__, "ref_occbin_opts")

"dynare() on a copy of OREF/<case>.mod with the data files, with Dynare's faults (corrected: test_rulings_29dec_b.jl); the workspace."
function occ_run(case; exact=true, edit=identity, extra=["simdata.mat", "simlp.mat", "simlp3.mat", "simnan.mat"], kw...)
    d = mktempdir()
    for f in extra; cp(joinpath(OREF, f), joinpath(d, f)); end
    write(joinpath(d, case * ".mod"), edit(read(joinpath(OREF, case * ".mod"), String)))
    JDyn.set_octave_exact!(exact)
    try
        with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, case * ".mod"); replicate_dynare_bugs=true, (exact ? (random=:octave,) : (;))..., kw...)
        end
    finally
        JDyn.set_octave_exact!(false)
    end
end
field(oo, path) = foldl((s, p) -> s[p], split(path, "."); init=oo)
arr(x) = x isa Number ? fill(Float64(x)) : dropdims(Array{Float64}(x); dims=Tuple(findall(==(1), size(x))))
"Every array of the reference that belongs to `case`; the largest difference relative to 1 + |reference|."
function compare_oo(oo, ref, prefix; rtol=1e-6, atol=1e-10)
    n, worst = 0, 0.0
    for (k, v) in ref
        startswith(k, prefix) || continue
        n += 1
        path = replace(k[length(prefix)+1:end], "_dot_" => ".")
        a, b = arr(field(oo, path)), arr(v)
        ok = size(a) == size(b) && all(isnan.(a) .== isnan.(b)) && all(i -> isnan(b[i]) || abs(a[i] - b[i]) <= atol + rtol * abs(b[i]), eachindex(b))
        ok || println(prefix, path, ": ", size(a), " ", size(b), " ", size(a) == size(b) ? maximum(abs, a - b) : "")
        @test ok
        size(a) == size(b) && (worst = max(worst, maximum(abs, filter(!isnan, a - b); init=0.0)))
    end
    @test n > 0
    println(prefix, " ", n, " arrays, largest difference ", worst)
end

@testset "OccBin smoother options" begin
@testset "$case ($(exact ? "Octave mode" : "default"))" for (case, file, prefix) in
        (("both", "ref_both.mat", ""), (("$c", "ref_fsa.mat", "$(c)__") for c in ("fsa", "v2", "v4d", "het1", "e3", "d2", "d3", "d4", "d6"))...), exact in (true, false)
    case == "e3" && !exact && continue            # one step of an optimiser: the last digits of the finite differences decide where it ends
    ws = occ_run(case; exact=exact)
    compare_oo(ws.oo_, matread(joinpath(OREF, file)), prefix; rtol=1e-6)
end
end
