# Look-ahead of the particle filter for models with a bound (JDynCore/src/obc_ahead.jl, option obc_pf_look_ahead, docs/OBC_PARTICLE.md): the port of
# pydyn's tests/test_obc_ahead.py, plus equality with pydyn given its random draws (obc/filters/make_ahead_refs.py).
include(joinpath(@__DIR__, "obc", "filters", "common_filters.jl"))
using Statistics

const AHREF = matread(joinpath(FDIR, "pf_ahead.mat"))
const MANY2 = load_copy(joinpath(FDIR, "many_k2.mod"))
_mat(x) = x isa AbstractMatrix ? Matrix{Float64}(x) : reshape(_vec(x), :, 1)
_cube(x, T) = reshape(Float64.(x), size(x, 1), size(x, 2), T)

"The transition of pydyn's linear test model (`MANY2` or `many_model(K)`) and its observed rows."
function many_transition(m, order; kw...)
    ob = JDyn.Occbin(m)
    f, _ = JDyn._resolve_formulation(ob, :auto)
    h = f == :regime ? JDyn.obc_ho_regime(ob; order=order) : JDyn.obc_ho(ob; order=order, m_diagnostic=false)
    tr = JDyn.NewsTransition(h; kw...)
    tr, JDyn.sf_obs_rows(tr, [m.ie[v] for v in m.varobs])
end

"(transition, data, H, Sigma_e, observed rows) of a case of make_ahead_refs.py."
function ahead_case(tag, r)
    order = Int(r["order"])
    Y, R = _mat(r["Y"]), _mat(r["R"])
    if startswith(tag, "many")
        tr, rows = many_transition(MANY2, order; obc_burnin=Int(r["obc_burnin"]), initial_scale=Float64(r["scale"]))
        Q = Matrix{Float64}(I, tr.h.nx, tr.h.nx)
    elseif startswith(tag, "nk_")
        tr, rows = nk_transition(order; form=Symbol(split(tag, "_")[3]))
        Q = ones(1, 1)
    else
        e, th = nkm_est(24; obc_filter="particle", obc_method="news", obc_order=order, obc_formulation=String(split(tag, "_")[3]))
        tr, _, _, Q, _ = JDyn._sim_problem(e, th)
        rows = JDyn.sf_obs_rows(tr, e.obs_decl)
    end
    order == 2 && (tr.burnin = Int(r["nburn"]))
    tr, Y, R, Q, rows
end

function ahead_draws(d, T)
    b, eta, chi = d["burnin"], d["eta"], d["chi"]
    N = size(chi, 1)
    b = reshape(Float64.(b), :, N, length(b) ÷ (N * size(b, 1)))
    eta = reshape(Float64.(eta), :, N, T)
    u0, u1 = _vec(d["u0"]), _vec(d["u1"])
    JDyn.InjectedDraws(N=N, initial=reshape(Float64.(d["initial"]), :, N), burnin=Dict(t - 1 => b[:, :, t] for t in axes(b, 3)),
                       pf=Dict(t - 1 => (u0[t], eta[:, :, t], Float64.(chi[:, t]), u1[t]) for t in 1:T))
end
windows_of(x) = isempty(x) ? Tuple{Int,Int}[] : (m = reshape(Float64.(x), :, 2); [(Int(m[i, 1]) + 1, Int(m[i, 2]) + 1) for i in axes(m, 1)])
gap_of(a, b) = maximum(((isfinite(x) && isfinite(y)) ? abs(x - y) : (isequal(x, y) || x === y ? 0.0 : Inf)) for (x, y) in zip(vec(a), vec(b)); init=0.0)

@testset "look-ahead: psi and the filter equal pydyn's given the same draws" begin
    worst = Dict("psi" => 0.0, "likelihood" => 0.0, "states" => 0.0, "ess" => 0.0)
    for tag in sort!(collect(keys(AHREF)))
        r = AHREF[tag]
        tr, Y, R, Q, rows = ahead_case(tag, r)
        t0 = time()
        T = size(Y, 2)
        psi = r["psi"]
        a = JDyn._ahead(tr, Y, R, rows)
        @test (a === nothing) == (Int(psi["n"]) == 0)
        if a !== nothing
            @test a.gap == Int(psi["gap"]) && a.windows == windows_of(psi["windows"])
            @test Set("t$t" for t in 0:T if a.at[t+1] !== nothing) == Set(keys(psi["at"]))
            for (k, v) in psi["at"]
                q = a.at[parse(Int, k[2:end])+1]
                C, V, y = reshape(_vec(v["C"]), size(q.C)), reshape(_vec(v["V"]), size(q.V)), _vec(v["y"])
                d = max(maximum(abs, q.C .- C) / max(1, maximum(abs, C)), maximum(abs, q.V .- V) / maximum(abs, V), maximum(abs, q.y .- y) / max(1, maximum(abs, y)),
                        abs(q.blind - v["blind"]), abs(q.flat - v["flat"]), abs(q.logdet - v["const"]))
                worst["psi"] = max(worst["psi"], d)
                @test d < 1e-9
            end
        end
        run_ = r["run"]
        d = ahead_draws(run_["draws"], T)
        for (name, kw) in ("on" => (;), "off" => (look_ahead=false,), "pre" => (presample=3,), "fast" => (periods=false,))
            q = run_[name]
            s = JDyn.obc_particle_filter(tr, Y, R, Q; particles=d.N, obs_rows=rows, draws=d, guided_start=true, kw...)
            dl = max(abs(-s.LIK - q["loglik"]), gap_of(-s.lik, _vec(q["lik"])), gap_of(s.binding_share, _vec(q["share"])))
            total = permutedims(JDyn.sf_total(tr, permutedims(s.filtered)))
            ds = gap_of(total, q["total"])
            de = max(gap_of(s.ess, _vec(q["ess"])), gap_of(s.shock_size, _vec(q["shock"])), gap_of(s.unguided, _vec(q["unguided"])))
            worst["likelihood"] = max(worst["likelihood"], dl); worst["states"] = max(worst["states"], ds); worst["ess"] = max(worst["ess"], de)
            ok = dl < 1e-7 && ds < 1e-7 && de < 1e-6
            ok || println("  ", tag, " ", name, ": ", (dl, ds, de), " LIK ", -s.LIK, " pydyn ", q["loglik"])
            @test ok
            @test s.lumped == windows_of(q["lumped"])
        end
        println(tag, " ", round(time() - t0; digits=2), " s")
    end
    println("  largest differences from pydyn: ", worst)
end
