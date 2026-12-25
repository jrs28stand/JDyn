# Identification at order 1 (src/identification.jl) against Dynare 7.2 under Octave 8.4: ref_identification/<case>_identif.mat is
# the file Dynare writes into <case>/identification/ (pydyn's references).  Fields that are rounding noise of exactly singular
# problems are not compared: `cond` of rank-deficient matrices, the multicorrelations Mco/Pco of collinear columns, the arbitrary
# null-space basis V and the null-space based indno of the Hessian.
using Test; include("common.jl")
using Random, Logging, MAT

haskey(ENV, "ID_DEV") && Base.include(JDyn.JDynCore, joinpath(@__DIR__, "..", "JDynCore", "src", "identification.jl"))   # development: no precompile
const RI = joinpath(@__DIR__, "ref_identification")
const ID_CASES0 = ["BrockMirman", "fl1", "cgg_criteria_differ", "as2007_QT", "forward_looking_varobs_x", "au5", "au6", "kim2",
                  "fs2000_corr_pt", "as2007_kron_m1", "as2007_kron_p1", "as2007_negF",
                  "forward_looking_empty_ghx", "ident_unit_root", "rbc_ident_varexo_only", "rbc_ident_std_as_structural_par"]   # the last four: Octave 8.4 / Dynare 7.2 runs of the Dynare test suite
const ID_CASES = haskey(ENV, "ID_ONLY") ? split(ENV["ID_ONLY"], ",") : ID_CASES0
const ID_PREREQ = Dict("rbc_ident_varexo_only" => ("rbc_ident_std_as_structural_par",))
const ID_BASIS = Dict("fs2000_corr_pt" => ("ide_minimal_point.dMINIMAL", "ide_minimal_point.norm_dMINIMAL"))
const ID_KRON = ("si_dMOMENTSnorm", "si_dREDUCEDFORMnorm", "si_dDYNAMICnorm", "jweak", "jweak_pair", "indno")
const ID_SINGULAR = Dict("kim2" => ("si_dMOMENTSnorm", "si_dREDUCEDFORMnorm", "si_dDYNAMICnorm"),
                         "as2007_kron_m1" => ID_KRON, "as2007_kron_p1" => ID_KRON,
                         "as2007_negF" => (ID_KRON..., "ind_dREDUCEDFORM", "norm_dREDUCEDFORM", "si_dREDUCEDFORM", "REDUCEDFORM"))
const ID_TOL = Dict("kim2" => 1e-7, "au5" => 1e-7, "au6" => 1e-7, "as2007_kron_m1" => 1e-5, "as2007_kron_p1" => 1e-5, "as2007_negF" => 1e-5,
                      "rbc_ident_std_as_structural_par" => 1e-6, "rbc_ident_varexo_only" => 1e-6)   # cond ~ 1e16 problems: rounding differences of 1e-7
const ID_NOISE = ("cond", "Mco", "Pco", "V")

function id_cmp(a, b, path, bad, tol, skip)
    last = String(last_component(path))
    if a isa AbstractDict
        b isa AbstractDict || (push!(bad, "$path: not a struct"); return)
        Set(keys(a)) == Set(keys(b)) || (push!(bad, "$path: fields $(sort(collect(keys(a)))) vs $(sort(collect(keys(b))))"); return)
        for k in keys(a)
            id_cmp(a[k], b[k], "$path.$k", bad, tol, skip)
        end
        return
    end
    (last in ID_NOISE || path == "ide_hess_point.indno" || path in skip || last in skip) && return
    a isa AbstractString && return
    if a isa AbstractArray && eltype(a) === Any
        size(a) == size(b) || (push!(bad, "$path: cell size $(size(a)) vs $(size(b))"); return)
        for i in eachindex(a)
            id_cmp(a[i], b[i], "$path{$i}", bad, tol, skip)
        end
        return
    end
    a = Array{Float64}(a isa Number ? fill(a, 1, 1) : a); b = Array{Float64}(b isa Number ? fill(b, 1, 1) : b)
    if size(a) != size(b) && length(a) == length(b) && 1 in size(a) && 1 in size(b)
        b = reshape(b, size(a))
    end
    size(a) == size(b) || (push!(bad, "$path: shape $(size(a)) vs $(size(b))"); return)
    na, nb = isnan.(a), isnan.(b)
    na == nb || (push!(bad, "$path: NaN pattern"); return)
    a = ifelse.(na, 0.0, a); b = ifelse.(nb, 0.0, b)
    fin = filter(isfinite, a)
    sc = max(1.0, isempty(fin) ? 1.0 : maximum(abs, fin))
    d = ifelse.(a .== b, 0.0, abs.(a .- b))
    isempty(a) || maximum(d) <= tol * sc || push!(bad, "$path: maxdiff $(maximum(d)) (scale $sc)")
end
last_component(p) = split(p, '.')[end]

# One white-noise observable: the spectrum is one number, so its rank with respect to the parameters is 1. Dynare finds 3, as the rounding errors of
# its products (8e-14) are above its tolerance (bug ident-spectrum-rank-rounding, reproduced in the comparison below).
const ID_WHITE_NOISE = ("fl1", "forward_looking_varobs_x")

# Two observables and one shock: the second forecast error variance is zero up to rounding, and where its rounding error is negative the likelihood's
# Hessian does not exist and the strength is simulated, with random numbers that the next point then does not get. Moving Dynare's own T, R and Pstar by
# 2e-16 changes the sign too (one try in six). All fields are compared in Octave mode, the default mode without those that depend on the simulation.
const ID_SIGN_OF_ZERO = Dict("kim2" => ("ide_hess_point.deltaM", "ide_hess_point.AHess", "ide_hess_point.ide_strength_dMOMENTS"))

function id_run_case(case; exact=false, replicate=false)
    d = mktempdir(); before = JDyn.octave_exact()
    JDyn.set_octave_exact!(exact)
    try
        _id_run_case(case, d, replicate)
    finally
        JDyn.set_octave_exact!(before)
    end
end
function _id_run_case(case, d, replicate)
    for f in readdir(RI)
        (endswith(f, ".inc") || endswith(f, "_QT.mat")) && cp(joinpath(RI, f), joinpath(d, f))
    end
    cp(joinpath(RI, case * ".mod"), joinpath(d, case * ".mod"))
    with_logger(NullLogger()) do
        # a file that loads another file's output: run that file first in the same folder, as Dynare's test list does
        # (rbc_ident_varexo_only compares its identification with rbc_ident_std_as_structural_par's; a load of a missing file stops, as in Octave)
        for pre in get(ID_PREREQ, case, ())
            cp(joinpath(RI, pre * ".mod"), joinpath(d, pre * ".mod"))
            JDyn.dynare(joinpath(d, pre * ".mod"); random=:octave)
        end
        JDyn.dynare(joinpath(d, case * ".mod"); random=:octave, replicate_dynare_bugs=replicate)
    end
    joinpath(d, case, "identification")
end

@testset "identification (order 1) vs Dynare 7.2" begin
    @testset "$case" for (case, exact) in vcat([(c, c in ID_WHITE_NOISE) for c in ID_CASES], [(c, true) for c in ID_CASES if haskey(ID_SIGN_OF_ZERO, c)])
        out = id_run_case(case; exact=exact, replicate=exact)
        case in ID_WHITE_NOISE && @test matread(joinpath(id_run_case(case), case * "_identif.mat"))["ide_spectrum_point"]["rank"] == 1
        skip = (get(ID_BASIS, case, ())..., get(ID_SINGULAR, case, ())..., (exact ? () : get(ID_SIGN_OF_ZERO, case, ()))...)
        stems = [case * "_identif"; [splitext(f)[1] for f in sort(readdir(RI)) if occursin(Regex("^" * case * "_identif_\\d+\\.mat\$"), f)]]
        for stem in stems
            ref = matread(joinpath(RI, stem * ".mat"))
            got = matread(joinpath(out, stem * ".mat"))
            bad = String[]
            for k in keys(ref)
                k == "store_options_ident" && continue
                @test haskey(got, k)
                haskey(got, k) || continue
                if startswith(k, "STO_")
                    a, b = ref[k], got[k]
                    @test size(a) == size(b)
                    if eltype(a) !== Any && size(a) == size(b)
                        @test maximum(abs, a .- b) <= 1e-7 * max(1.0, maximum(abs, a))
                    end
                    continue
                end
                id_cmp(ref[k], got[k], k, bad, get(ID_TOL, case, 1e-8), skip)
            end
            @test isempty(bad)
            isempty(bad) || println(stem, ": ", join(bad, "; "))
        end
        @test any(f -> occursin(Regex("^" * case * "_.*_identif\\.mat\$"), f), readdir(out))
    end
end

@testset "identification refusals" begin
    d0 = mktempdir(); cp(joinpath(RI, "forward_looking_common.inc"), joinpath(d0, "forward_looking_common.inc"))
    base = replace(read(joinpath(RI, "forward_looking_empty_ghx.mod"), String), "identification;" => "identification(load_ident_files=1);")
    write(joinpath(d0, "r.mod"), base)
    msg = try; with_logger(NullLogger()) do; JDyn.dynare(joinpath(d0, "r.mod"); random=:octave); end; ""; catch e; sprint(showerror, e); end
    @test occursin("load_ident_files are not supported", msg)
end
