# lik_init = 4: the smoothed state of period 0 (bug smoothed-initial-state-lik-init-4), against the joint normal distribution of states and data, and with replicate_dynare_bugs
# against Dynare 7.2 under Octave (ref_audit2b/smoothed_initial_state/octave.mat, pydyn's: S, U, E smoothed and updated variables and shocks, A = Init_State, V0 and the fields la, l0,
# lu, lV0 of oo_.occbin.linear_smoother; data d1 complete, d2 with gaps, also in period 1).
using Test, Logging, LinearAlgebra
isdefined(@__MODULE__, :REF) || include("common.jl")
const SI = JDyn.JDynCore
const SIDIR = joinpath(@__DIR__, "ref_audit2b", "smoothed_initial_state")
const SIREF = matread(joinpath(SIDIR, "octave.mat"))
const SINAMES = split("x q w z xb y")
# first letter of a case: m multivariate, u univariate, c correlated measurement errors, b filter_initial_state, h heteroskedastic, o OccBin; then lik_init, smoother_redux, data
const SICASES = sort(unique([k[1:5] for k in keys(SIREF) if occursin("_", k) && !startswith(k, "_")]))

function si_run(case; octave_exact=false, kw...)
    kind, li, redux, d = case[1], case[2], case[3] == '1', case[4:5]
    text = read(joinpath(SIDIR, "model.mod"), String)
    text = replace(text, "MARK_XB" => kind == 'o' ? "[name='c', relax='bnd']\nxb = x;\n[name='c', bind='bnd']\nxb = 100;" : "xb = x;",
                   "MARK_CON" => kind == 'o' ? "occbin_constraints;\nname 'bnd'; bind x > 100; relax x < 100;\nend;" : "", "MARK_COV" => kind == 'c' ? "var y, z = 0.03;" : "")
    text *= get(Dict('b' => "filter_initial_state; x(0)=1; q(0)=0.5; end;\n", 'h' => "heteroskedastic_shocks; var e; periods 1:3; scales 2; end;\n", 'o' => "occbin_setup;\n"), kind, "")
    options = ",lik_init=$li" * (redux ? ",smoother_redux" : "") * get(Dict('u' => ",kalman_algo=2", 'c' => ",kalman_algo=2", 'h' => ",heteroskedastic_filter"), kind, "") *
              (kind == 'c' ? "" : ",smoothed_state_uncertainty")
    text *= "estimation(datafile='$d.csv',mode_compute=0,mh_replic=0,nograph,smoother$options) $(join(SINAMES, " "));\n"
    dir = mktempdir()
    open(joinpath(dir, "$d.csv"), "w") do io
        println(io, "y,z")
        for r in eachrow(SIREF[d]); println(io, join(string.(r), ",")); end
    end
    write(joinpath(dir, "m.mod"), text)
    SI.reset_dynare_bug_warnings!()
    was = JDyn.set_octave_exact!(octave_exact)
    ws = try
        with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(dir, "m.mod"); kw...), devnull), NullLogger())
    finally
        JDyn.set_octave_exact!(was)
    end
    ws, "smoothed-initial-state-lik-init-4" in SI.dynare_bugs_warned()
end
function si_fields(oo)
    s = oo.Smoother
    cols(f, names) = reduce(hcat, [vec(Float64.(oo[f][String(v)])) for v in names])
    out = Dict("S" => cols("SmoothedVariables", SINAMES), "U" => cols("UpdatedVariables", SINAMES), "E" => cols("SmoothedShocks", ["e", "v", "u"]),
               "A" => Float64[first(s.Init_State[String(v)]) for v in SINAMES])
    haskey(s, "Init_State_uncertainty") && (out["V0"] = Matrix{Float64}(s.Init_State_uncertainty))
    if haskey(oo, "occbin")
        lin = oo.occbin.linear_smoother
        for (k, f) in (("la", "alphahat"), ("l0", "alphahat0"), ("lu", "ahat"), ("lV0", "state_uncertainty0"))
            haskey(lin, f) && (out[k] = Matrix{Float64}(reshape(collect(lin[f]), size(lin[f], 1), :)))
        end
    end
    out
end

@testset "lik_init = 4: Dynare's numbers with replicate_dynare_bugs" begin
    for case in SICASES, exact in (false, true)
        ws, warned = si_run(case; replicate_dynare_bugs=true, octave_exact=exact)
        got = si_fields(ws.oo_)
        for (f, v) in got
            haskey(SIREF, "$(case)_$f") || continue
            r = SIREF["$(case)_$f"]
            @testset "$case $f $exact" begin; @test vec(collect(v)) ≈ vec(collect(Float64.(r))) atol = 1e-11; end
        end
        @testset "$case warned" begin; @test warned == (case[2] == '4'); end
    end
end

"Mean and variance of the states of the periods 0 to T given the data."
function si_exact(G, R, Q, H, z, Y, a0, scale)
    n, k, T = size(G, 1), size(Q, 1), size(Y, 1)
    Z = Matrix(1.0I, n, n)[z, :]
    P = Matrix(1.0I, n, n)
    for _ in 1:4000                                                   # the fixed point of the filter
        U = P - P * Z' * ((Z * P * Z' + H) \ (Z * P))
        P = G * U * G' + R * Q * R'; P = (P + P') / 2
    end
    A, S = zeros(n * (T + 1), n + k * T), zeros(n + k * T, n + k * T)      # the states in terms of the first and the shocks
    A[1:n, 1:n] = Matrix(1.0I, n, n); S[1:n, 1:n] = P - P * Z' * ((Z * P * Z' + H) \ (Z * P))
    for t in 1:T
        e = n+k*(t-1)+1:n+k*t
        A[n*t+1:n*(t+1), :] = G * A[n*(t-1)+1:n*t, :]
        A[n*t+1:n*(t+1), e] += R
        S[e, e] = Q .* (scale[t, :] * scale[t, :]')
    end
    y = vec(Y')
    o = findall(!isnan, y)
    m, V, C = A[:, 1:n] * a0, A * S * A', kron(Matrix(1.0I, T + 1, T + 1)[2:end, :], Z)[o, :]
    K = (V * C') / (C * V * C' + kron(Matrix(1.0I, T, T), H)[o, o])
    permutedims(reshape(m + K * (y[o] - C * m), n, T + 1)), (V-K*C*V)[1:n, 1:n]
end

@testset "lik_init = 4: the joint distribution of states and data" begin
    for case in vcat([c for c in SICASES if c[2] == '4'], "c41d2"), exact in (false, true)
        ws, warned = si_run(case; octave_exact=exact)
        got, m = si_fields(ws.oo_), ws.model
        sol = SI.first_order(m)
        pos = [m.ie[String(v)] for v in SINAMES]
        a0 = zeros(m.n_endo); case[1] == 'b' && (a0[m.ie["x"]] = 1; a0[m.ie["q"]] = 0.5)
        Y = Matrix{Float64}(SIREF[case[4:5]])
        scale = ones(size(Y, 1), 3); case[1] == 'h' && (scale[1:3, 1] .= 2)
        x, V0 = si_exact(sol.G, sol.H, Matrix{Float64}(ws.M_.Sigma_e), Matrix{Float64}(ws.M_.H), [m.ie["y"], m.ie["z"]], Y, a0, scale)
        kept = [i for (i, v) in enumerate(SINAMES) if case[3] == '0' || v in ("x", "q", "y", "z")]          # smoother_redux leaves the others at zero
        @testset "$case $exact" begin
            @test warned
            @test got["S"] ≈ x[2:end, pos] atol = 1e-10
            @test got["A"][kept] ≈ x[1, pos][kept] atol = 1e-10
            haskey(got, "V0") && !(case[1] == 'o' && case[3] == '1') && @test got["V0"] ≈ V0 atol = 1e-10
            if case[1] == 'o'                                            # the constraint never binds: the linear smoother is exact as well
                ov = Int.(vec(ws.oo_.dr.order_var))
                l0, la = zeros(m.n_endo), zeros(m.n_endo, size(Y, 1))
                l0[ov], la[ov, :] = vec(got["l0"]), got["la"]
                @test l0[pos][kept] ≈ x[1, pos][kept] atol = 1e-10
                @test la[pos, :]' ≈ x[2:end, pos] atol = 1e-10
            end
        end
    end
    for li in "125"; @test !si_run("m$(li)0d1")[2]; end
end
