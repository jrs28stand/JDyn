# Dynare functions called from the MATLAB lines of a .mod file (JDynCore/src/dynare_functions.jl) and options_ as those lines read it under
# dynare() (JDynCore/src/matlab/session.jl). References: Dynare 7.2 under Octave 8.4, test/ref_funcs/make_refs.sh. The last test sets run files
# of Dynare's own test-suite (DYNARE_TESTS) and are skipped without it.
include(joinpath(@__DIR__, "common.jl"))
using Test, Logging

const RF = joinpath(@__DIR__, "ref_funcs")
const DF_DYN = get(ENV, "DYNARE_TESTS", joinpath(DYNARE_SRC, "tests"))
function df_run(path; octave=true, bugs=true, copydir=false, kw...)
    d = mktempdir()
    copydir ? cp(dirname(path), joinpath(d, "t")) : foreach(f -> cp(joinpath(RF, f), joinpath(d, f)), filter(f -> endswith(f, ".mod") || endswith(f, ".inc") || f in ("fdat.mat", "find_c.m"), readdir(RF)))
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
    @test ws.options_.simul.maxit == 60 && ws.options_.irf == 4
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

@testset "evaluate_planner_objective, mult_elimination, dyntable, perfect_foresight_problem" begin
    R = matread(joinpath(RF, "ramsey_fn_ref.mat"))
    out = tempname()
    ws, msgs, = open(out, "w") do io; redirect_stdout(() -> df_run("ramsey_fn.mod"), io); end
    @test !skipped(msgs)
    @testset "$k" for k in sort(collect(keys(R))); @test df_err(ws.vars[k], R[k]) < 1e-9; end
    lines(s) = filter(!isempty, rstrip.(split(s, "\n")))
    T = lines(read(joinpath(RF, "tables.txt"), String)); L = lines(read(out, String))
    i = findfirst(==(T[1]), L)
    @test i !== nothing && L[i:i+length(T)-1] == T
    R = matread(joinpath(RF, "pfproblem_fn_ref.mat"))
    ws, msgs, = df_run("pfproblem_fn.mod")
    @test !skipped(msgs)
    @test df_err(ws.vars["res"], R["res"]) < 1e-13 && ws.vars["res0"] < 1e-8
end

"Run a file of Dynare's test-suite from a copy of its folder, with `edit` applied to its text; what it printed is returned too."
function df_dynare(id; edit=identity, kw...)
    d = joinpath(mktempdir(), "t"); cp(joinpath(DF_DYN, dirname(id)), d)
    f = joinpath(d, basename(id) * ".mod"); write(f, edit(read(f, String)))
    out = joinpath(d, "stdout.txt")
    r = open(out, "w") do io
        redirect_stdout(() -> df_run(f; copydir=true, kw...), io)
    end
    (r..., read(out, String))
end

if isdir(joinpath(DF_DYN, "var-expectations"))
    @testset "search: the equations of a variable, expectations expanded" begin
        for (id, ref, edit) in (("var-expectations/2/example1", "search_var2.txt", identity), ("var-expectations/2-with-time-shift/example1", "search_var2shift.txt", identity),
                                ("pac/trend-component-19-growth-lin-comb/example1", "search_pac19.txt", s -> begin         # without its nonlinear least squares, which needs a MATLAB toolbox
                                     a = first(findfirst("pac.estimate.nls(", s)); b = first(findfirst("// Test printing of PAC", s)); c = first(findfirst("e_c_m_iterative_ols", s))
                                     s[1:a-1] * s[b:c-1] * "\n"
                                 end))
            _, msgs, _, out = df_dynare(id; edit=edit)
            @test occursin(strip(read(joinpath(RF, ref), String)), out)
            @test !skipped(msgs)
        end
    end
    @testset "print: the evaluators of VAR and PAC expectations (evaluate.m)" begin
        # the `ds.<name> = ...` lines of Dynare's files
        for f in sort(readdir(joinpath(RF, "evaluators")))
            id = replace(f[1:end-4], "__" => "/")
            _, _, d = df_dynare(id; edit=s -> first(split(s, "cherrypick(")))          # the evaluators are all this test needs
            kind = startswith(id, "var-") ? "var" : "pac"
            dir = joinpath(d, "+" * basename(id), "+$(kind)_expectations")
            ev = only(joinpath(dir, x, "evaluate.m") for x in readdir(dir))
            lines = filter(l -> startswith(l, "ds."), readlines(ev))
            ref = readlines(joinpath(RF, "evaluators", f))
            @test length(lines) == length(ref)
            # same formula; the calibrated coefficients agree to all 16 decimals or the last ones
            numb = r"\d+\.\d{16}"
            for (a, b) in zip(lines, ref)
                @test replace(a, numb => "#") == replace(b, numb => "#")
                na, nb = [parse.(Float64, [m.match for m in eachmatch(numb, x)]) for x in (a, b)]
                @test maximum(abs, na .- nb) < 1e-12
            end
        end
    end
    @testset "epilogue_dynamic, evaluate, forecasts.run in Dynare's test files" begin
        for id in ("epilogue/example1", "var-expectations/10/example1", "var-expectations/12/example1", "minimal_state_space_system/as2007_minimal", "minimal_state_space_system/sw_minimal")          # moments/example1_hp_test (2.5 million periods, minutes) is left to the acceptance check
            _, msgs, = df_dynare(id)
            @test !skipped(msgs)
        end
    end
end

@testset "HP filter in Octave mode: the band alone gives the bits of Octave's sparse solve" begin
    C = JDyn.JDynCore; old = C._OCTAVE_EXACT[]
    JDyn.set_octave_exact!(true)
    try
        sp(T, s) = (d = fill(1 + 6s, T); d[1] = d[T] = 1 + s; d[2] = d[T-1] = 1 + 5s; e = fill(-4s, T - 1); e[1] = e[T-1] = -2s;
                    f = fill(s, T - 2); C.spdiagm(-2 => f, -1 => e, 0 => d, 1 => e, 2 => f))
        for T in (99, 100, 101, 5000), s in (6.25, 1600.0, 129600.0), n in (1, 3)
            y = cumsum(sin.((1:T) .* (1:n)' .* 1.7) .+ 0.01 .* (1:T); dims=1); y0 = copy(y)
            trend, cycle = C.hp_filter(y, s)
            @test trend == C.osparse_mldivide(sp(T, s), y) && cycle == y - trend && y == y0
        end
        y = zeros(20_000, 1) .+ (1:20_000); C.hp_filter(y, 1600.0)
        @test @allocated(C.hp_filter(y, 1600.0)) < 100 * 20_000
    finally
        JDyn.set_octave_exact!(old)
    end
end
