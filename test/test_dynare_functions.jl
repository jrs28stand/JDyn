# Dynare functions called from the MATLAB lines of a .mod file (JDynCore/src/dynare_functions.jl) and options_ as those lines read it under
# dynare() (JDynCore/src/matlab/session.jl). References: Dynare 7.2 under Octave 8.4, test/ref_funcs/make_refs.sh. The last test sets run files
# of Dynare's own test-suite (DYNARE_TESTS) and are skipped without it.
include(joinpath(@__DIR__, "common.jl"))
using Test, Logging

const RF = joinpath(@__DIR__, "ref_funcs")
const DF_DYN = get(ENV, "DYNARE_TESTS", joinpath(DYNARE_SRC, "tests"))
function df_run(path; octave=true, bugs=true, copydir=false, kw...)
    d = mktempdir()
    copydir ? cp(dirname(path), joinpath(d, "t")) : foreach(f -> cp(joinpath(RF, f), joinpath(d, f)), filter(f -> endswith(f, ".mod") || endswith(f, ".inc"), readdir(RF)))
    copydir && (d = joinpath(d, "t"))
    old = JDyn.JDynCore._OCTAVE_EXACT[]
    log = Test.TestLogger(min_level=Logging.Warn)
    try
        JDyn.set_octave_exact!(octave)
        ws = cd(() -> with_logger(() -> JDyn.dynare(basename(path); replicate_dynare_bugs=bugs, random=octave ? :octave : :julia, kw...), log), d)
        return ws, [r.message for r in log.logs], d
    finally
        JDyn.set_octave_exact!(old)
    end
end
num(x::Real) = fill(Float64(x), 1, 1)
num(x::AbstractArray) = Float64.(x)
df_err(a, b) = (A = num(a); B = num(b); size(A) == size(B) || return Inf; isempty(A) ? 0.0 : maximum(abs.(A .- B)) / max(1.0, maximum(abs, B)))
skipped(msgs) = any(m -> occursin("skip", string(m)), msgs)

@testset "simult_, sample_hp_filter: orders 1 to 3, pruning, changed copies of options_ and dr ($(o ? "Octave" : "default") mode)" for o in (true, false)
    R = matread(joinpath(RF, "simult_fn_ref.mat"))
    ws, msgs, _ = df_run("simult_fn.mod"; octave=o, bugs=o)
    @test !skipped(msgs)
    @testset "$k" for k in sort(collect(keys(R)))
        @test df_err(ws.vars[k], R[k]) < 1e-11
    end
end

@testset "options_ as the MATLAB lines of a file read it; simult_ with loglinear" begin
    R = matread(joinpath(RF, "simult_log_ref.mat"))
    ws, msgs, _ = df_run("simult_log.mod")
    @test !skipped(msgs)
    @testset "$k" for k in sort(collect(keys(R)))
        @test df_err(ws.vars[k], R[k]) < 1e-13
    end
    # the defaults are what MATLAB lines read, not what the file set: options_ of the results holds no more than before
    @test !haskey(ws.options_, "gmhmaxlik")
    @test ws.options_.simul.maxit == 77 && ws.options_.irf == 3
end

@testset "forecasts.run, identification.get_minimal_state_representation, options_.varobs_id" begin
    R = matread(joinpath(RF, "forecast_fn_ref.mat"))
    same(a, b, p) = for k in keys(b)
        @test haskey(a, k)
        b[k] isa AbstractDict ? same(a[k], b[k], p * "." * k) : (@test df_err(a[k], b[k]) < 1e-9)
    end
    ws, msgs, _ = df_run("forecast_fn.mod")
    @test !skipped(msgs)
    for k in ("fs", "fsm", "fsu", "fsm2"); same(ws.vars[k], R[k], k); end
    for k in ("CheckCO", "minns", "mA", "mB", "mC", "mD", "CheckCO1", "minns1", "dA", "vid"); @test df_err(ws.vars[k], R[k]) < 1e-12; end
    @test vec(ws.vars["vn"].items) == ["yobs", "gdp"]
    # Dynare adds the trend to the mean forecast only (registered bug): corrected by default
    w, = df_run("forecast_fn.mod"; bugs=false)
    f, g = w.vars["fsm"], R["fsm"]
    @test df_err(f.Mean.gdp, g["Mean"]["gdp"]) < 1e-9
    @test df_err((f.HPDinf.gdp .+ f.HPDsup.gdp) ./ 2, f.Mean.gdp) < 1e-9
    @test df_err((g["HPDinf"]["gdp"] .+ g["HPDsup"]["gdp"]) ./ 2, g["Mean"]["gdp"]) > 0.1
end
