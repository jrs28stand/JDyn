# Three believed Dynare 7.2 bugs (Jacob's ruling, 22 Dec 2026; the same ids in pydyn), corrected by default and copied with replicate_dynare_bugs:
# mh-recover-several-saved-files, pac-evaluate-growth-sign, pac-evaluate-growth-lag.
include(joinpath(@__DIR__, "common.jl"))
using Test, Logging

b3_ids(l) = Set(String(r.kwargs[:dynare_bug]) for r in l.logs if haskey(r.kwargs, :dynare_bug))
function b3_run(path; bugs=false, kw...)
    l = Test.TestLogger(min_level=Logging.Warn)
    err = try
        cd(() -> with_logger(() -> redirect_stdout(() -> JDyn.dynare(basename(path); replicate_dynare_bugs=bugs, kw...), devnull), l), dirname(path)); nothing
    catch e
        e
    end
    err, b3_ids(l)
end

# ---------------------------------------------------------------------------------------- mh_recover after several saved files
# pydyn's cases (tests/test_mh_recover_files.py): 10 draws per file, 5 files per chain, from one session of 41 draws or, with `second`, 19 draws (file 2
# partly full) and 31 more. The second chain's files after `keep` are deleted, then mh_recover runs.
const B3D = joinpath(@__DIR__, "data", "mh_files")
function b3_recover(second, keep; kw...)
    est(o, n) = "estimation(order=1, datafile='fsdat_simul', nobs=192, mode_compute=0, mode_file='mode_in', loglinear, $o mh_replic=$n, mh_nblocks=2, mh_jscale=0.8, nodiagnostic, nograph);\n"
    file(f) = "[M_.dname filesep 'metropolis' filesep M_.dname '_mh$(f)_blck2.mat']"
    src = read(joinpath(B3D, "mhf.mod"), String)
    s = src[1:first(findfirst("estimation(order=1", src))-1] * est("", second ? 19 : 41)
    second && (s *= est("load_mh_file,", 31))
    for f in 1:5; s *= "copyfile($(file(f)),['orig_mh$(f)_blck2.mat'])\n"; end
    for f in keep+1:5; s *= "delete($(file(f)))\n"; end
    s *= est("mh_recover,", second ? 31 : 41)
    d = mktempdir(); write(joinpath(d, "mhf.mod"), s)
    for f in ("mode_in.mat", "fsdat_simul.m"); cp(joinpath(B3D, f), joinpath(d, f)); end
    d, b3_run(joinpath(d, "mhf.mod"); kw...)...
end
b3_mh(d, f) = joinpath(d, "mhf", "metropolis", "mhf_mh$(f)_blck2.mat")

@testset "mh_recover: the files are those of the uninterrupted chain ($r draws, second session $second, $keep files kept)" for r in (:octave, :julia),
        (second, keep) in ((false, 1), (false, 2), (false, 3), (false, 4), (true, 2), (true, 3), (true, 4))
    d, err, ids = b3_recover(second, keep; random=r, mcmc_rng=r === :octave ? :octave : nothing)
    @test err === nothing
    @test ("mh-recover-several-saved-files" in ids) == (keep > (second ? 2 : 1))          # reached only with two or more files of the crashed run
    for f in 1:5
        a, b = matread(joinpath(d, "orig_mh$(f)_blck2.mat")), matread(b3_mh(d, f))
        @test a["x2"] == b["x2"] && a["logpo2"] == b["logpo2"]
    end
end
@testset "mh_recover, replicate_dynare_bugs: Octave's files, and the run stops ($second, $keep)" for (second, keep) in ((false, 3), (true, 3), (true, 4))
    d, err, ids = b3_recover(second, keep; bugs=true, random=:octave, mcmc_rng=:octave)
    @test "mh-recover-several-saved-files" in ids && err !== nothing
    ref = joinpath(B3D, "octave_recover", "$(Int(second))_$keep")
    @test sort(filter(f -> occursin(r"_mh\d_blck2", f), readdir(joinpath(d, "mhf", "metropolis")))) == sort(readdir(ref))
    for f in readdir(ref)
        a, b = matread(joinpath(ref, f)), matread(joinpath(d, "mhf", "metropolis", f))
        @test size(a["x2"]) == size(b["x2"])
        @test isapprox(a["x2"], b["x2"]; rtol=1e-9) && isapprox(a["logpo2"], b["logpo2"]; rtol=1e-9)
    end
end

# ---------------------------------------------------------------------------------------- growth terms of the PAC evaluate.m
const B3P = joinpath(get(ENV, "DYNARE_TESTS", joinpath(DYNARE_SRC, "tests")), "pac", "trend-component-19-growth-lin-comb")
"The growth terms in the generated evaluate.m, coefficients shortened (0.3000000000000000 -> 0.3)."
function b3_growth(growth, bugs)
    d = joinpath(mktempdir(), "t"); cp(B3P, d)
    s = read(joinpath(B3P, "example1.mod"), String)
    s = s[1:first(findfirst("pac.estimate.nls(", s))-1] * "pac.print('pacman','zpac');\n"          # without the estimation, which needs a MATLAB toolbox
    s = replace(s, r"growth *= *0\.5\*gg\(-1\)\+beta\+ex1" => "growth = $growth"; count=1)
    f = joinpath(d, "gr.mod"); write(f, s)
    err, ids = b3_run(f; bugs=bugs)
    err === nothing || throw(err)
    ev = read(joinpath(d, "+gr", "+pac_expectations", "+pacman", "evaluate.m"), String)
    t = match(r"\+0\.33\d+\*\((.*)\);", ev).captures[1]
    replace(replace(t, r"(\d\.\d*?)0+(?=\*|$|\+|-)" => s"\1"), "dbase." => ""), intersect(ids, ("pac-evaluate-growth-sign", "pac-evaluate-growth-lag"))
end
if isdir(B3P)
    # growth, Dynare's text (7.2 under Octave), the corrected text
    @testset "PAC evaluate.m, growth = $g" for (g, dyn, right) in (
            ("0.5*gg(-1)-0.3*x1(-1)", "0.5*gg(-1)--0.3*x1.lag(2)", "0.5*gg(-1)-0.3*x1.lag(1)"),
            ("-gg(-1)", "gg(-1)", "-gg(-1)"),
            ("-gg(-1)+beta*x1(-1)", "0.2*x1.lag(2)-gg(-1)", "0.2*x1.lag(1)-gg(-1)"),
            ("x1(-2)", "x1.lag(3)", "x1.lag(2)"),
            ("x1bar(-3)-0.4*gg(-1)", "x1bar.lag(3)--0.4*gg(-1)", "x1bar.lag(3)-0.4*gg(-1)"),
            ("0.5*diff(x1(-1))-0.25*diff(x2(-2))", "0.5*x1.lag(1).diff()--0.25*x2.lag(2).diff()", "0.5*x1.lag(1).diff()-0.25*x2.lag(2).diff()"),
            ("diff(x1(-1))", "x1.lag(1).diff()", "x1.lag(1).diff()"))
        t, ids = b3_growth(g, true)
        @test t == dyn
        @test isempty(ids) == (dyn == right)
        @test first(b3_growth(g, false)) == right
    end
end
