# Standard errors of GMM: options_.mom_standard_errors_method ('check', the default; 'adaptive'; 'off') and analytic derivatives where the steady state sets a parameter from
# estimated ones (`mom-analytic-se-steady-state-parameters`), against numbers computed with 50 digits from the model's equations (pydyn's test_mom_standard_errors.py: own
# solution at order 2, own pruned moments, derivatives with a step of 1e-14).
using Test, Logging
import JDyn
const SEC = JDyn.JDynCore
const SED = joinpath(@__DIR__, "ref_mom")
# with DERIVED the steady state sets THETA from the target NSS, so that THETA moves with the estimated parameters
const SE_EXACT = Dict(
    false => Dict("ALFA" => 0.00140337439247, "BETTA" => 0.00084310156989, "ETAc" => 0.00619968348976, "RHOA" => 0.0388057130826, "RHOB" => 0.364210531791, "RHOZ" => 2.54138447752,
                  "u" => 0.00379170222453, "v" => 0.0058656281123, "w" => 0.0301968895268),
    true => Dict("ALFA" => 0.0502866604324, "BETTA" => 0.256529898241, "ETAc" => 174.557512505, "RHOA" => 9.5338824734, "RHOB" => 1271.09638973, "RHOZ" => 3382.25055154,
                 "u" => 1.17813632698, "v" => 19.4473028455, "w" => 40.6132207691))
"Standard errors, warnings and the ids of the bugs."
function se_run(; derived=false, method="", tol="1e-5", more="", exact=false, kw...)
    d = mktempdir(); cp(joinpath(SED, "se_small.mat"), joinpath(d, "se_small.mat"))
    text = replace(read(joinpath(SED, "se_small.mod"), String), "se_tolx=1e-5" => "se_tolx=$tol$more")
    isempty(method) || (text = replace(text, "method_of_moments(" => "options_.mom_standard_errors_method = '$method';\nmethod_of_moments("))
    write(joinpath(d, "m.mod"), (derived ? "@#define DERIVED=1\n" : "") * text)
    l = Test.TestLogger(min_level=Logging.Warn)
    before = SEC.set_octave_exact!(exact)
    ws = try
        with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "m.mod"); kw...), devnull), l)
    finally
        SEC.set_octave_exact!(before)
    end
    s = ws.oo_.mom.gmm_std_at_mode
    se = Dict{String,Float64}(k => only(v) for g in keys(s) for (k, v) in ((k, s[g][k]) for k in keys(s[g])))
    se, join((string(r.message) for r in l.logs), " "), String[r.kwargs[:dynare_bug] for r in l.logs if r.group == :dynare_bug]
end
off(se, derived) = maximum(abs(se[k] / v - 1) for (k, v) in SE_EXACT[derived])

@testset "standard errors of the method of moments" begin
@testset "adaptive steps are exact, derived=$derived$more" for (derived, more) in ((false, ""), (true, ""), (true, ", analytic_standard_errors"))
    se, said, _ = se_run(; derived, method="adaptive", tol="1e-10", more)                # neither option matters
    println("adaptive, derived=", derived, more, ": largest relative error ", off(se, derived))
    @test off(se, derived) < 1e-5 && !occursin("not reliable", said)
end
@testset "the default checks the step and keeps the numbers" begin
    a, said, _ = se_run(; derived=true, tol="1e-11", method="off")
    b, warned, _ = se_run(; derived=true, tol="1e-11")
    @test a == b && !occursin("not reliable", said) && occursin("not reliable", warned) && occursin("se_tolx=1.0e-11", warned)
    se, said, _ = se_run()
    @test off(se, false) < 1e-5 && !occursin("not reliable", said)
    @test !occursin("not reliable", se_run(; derived=true)[2])
end
@testset "Octave mode keeps Dynare's" begin
    a, said, _ = se_run(; tol="1e-10", exact=true)
    @test a == se_run(; tol="1e-10", exact=true, method="adaptive")[1] && !occursin("not reliable", said)
end
@testset "mom-analytic-se-steady-state-parameters" begin
    more = ", analytic_standard_errors"
    a, _, ia = se_run(; derived=true, more)
    b, _, ib = se_run(; derived=true, more, replicate_dynare_bugs=true)
    c, _, ic = se_run(; more)
    id = "mom-analytic-se-steady-state-parameters"
    println("analytic, THETA from the steady state: largest relative error ", off(a, true), ", Dynare ", off(b, true))
    @test id in ia && id in ib && !(id in ic)
    @test off(a, true) < 1e-3 && off(b, true) > 0.1 && off(c, false) < 1e-6
    # Dynare 7.2 under Octave 8.4
    for (k, v) in (("ALFA", 0.007444774999139149), ("BETTA", 0.032444042638507836), ("ETAc", 2.45191008750384), ("RHOA", 1.7746131804839365), ("RHOB", 793.9084378582854),
                   ("RHOZ", 239.36295799812376), ("u", 0.2003167297471609), ("v", 10.700269415007442), ("w", 3.1773575945148624))
        @test b[k] ≈ v rtol = 1e-6
    end
    @test c == se_run(; more, replicate_dynare_bugs=true)[1]                                # nothing changes without such a parameter
end
@test_throws "mom_standard_errors_method" se_run(; method="best")
end
