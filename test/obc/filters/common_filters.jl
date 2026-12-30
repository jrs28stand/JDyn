# Shared by test_obc_pf.jl and test_obc_enkf.jl: the models, pydyn's references and pydyn's draws (test/obc/filters/make_refs.py).
using Test
isdefined(@__MODULE__, :load_copy) || include(joinpath(@__DIR__, "..", "..", "common.jl"))
using Random, LinearAlgebra, Logging

const FDIR = @__DIR__
const PFREF = matread(joinpath(FDIR, "pf_nk.mat"))
const NKMREF = matread(joinpath(FDIR, "nkm.mat"))
const NKMOD = load_copy(joinpath(FDIR, "..", "ho", "nk_occ.mod"))
const NKM_FILE = joinpath(FDIR, "..", "..", "ref_occbin", "occest_nkm.mod")
const NKM = load_copy(NKM_FILE)
const NKM_LIK = matread(joinpath(FDIR, "..", "..", "ref_occbin", "occest_nkm_lik.mat"))
const NKMDATA = (d = NKM_LIK["data"]; Matrix{Float64}(d))
const NKM_THETA = (X = Matrix{Float64}(NKM_LIK["X"]); size(X, 2) > 1 || size(X, 1) > 1 ? X : X)

_vec(x) = x isa AbstractArray ? vec(Float64.(x)) : [Float64(x)]

"nk_occ.mod at order `order`: (transition, observed rows)."
function nk_transition(order; form=:auto, sig=0.006, obs=("c", "pi"))
    p = copy(JDyn.Occbin(NKMOD).params)
    p[findfirst(==("sig"), NKMOD.param_names)] = sig
    ob = JDyn.Occbin(NKMOD; params=p)
    f, _ = JDyn._resolve_formulation(ob, form)
    h = f == :regime ? JDyn.obc_ho_regime(ob; order=order) : JDyn.obc_ho(ob; order=order, m_diagnostic=false)
    tr = JDyn.NewsTransition(h)
    tr, JDyn.sf_obs_rows(tr, [NKMOD.ie[v] for v in obs])
end

"""
pydyn's references were made when the starting draws were multiplied by the symmetric root of the states' covariance matrix. Since 30 December 2026 it is another root
(`_sf_start_root`): `d` with the normals that give the same starting members with it. `tr`: the transition.
"""
function same_start(d, tr)
    P = hasproperty(tr, :root0) ? tr.root0 * tr.root0' : tr.P0s
    JDyn.InjectedDraws(d.N, pinv(JDyn.JDynCore._sf_start_root(P)) * JDyn.JDynCore._sf_sym_root(P) * d.initial, d.shocks, d.measurement, d.burnin, d.proposal, d.pf)
end

"pydyn's draws of the particle filter as `InjectedDraws`."
function pf_injected(d)
    u0, eta, chi = _vec(d["u0"]), d["eta"], d["chi"]
    T = length(u0)
    N = size(chi, 1)
    k = length(eta) ÷ (N * T)
    eta = reshape(eta, k, N, T)
    b = d["burnin"]
    ns = length(d["initial"]) ÷ N
    nx = ndims(b) >= 2 ? size(b, 1) : 1
    JDyn.InjectedDraws(N=N, initial=reshape(Float64.(d["initial"]), ns, N),
                       burnin=Dict(t - 1 => reshape(b[:, :, t], nx, N) for t in 1:(isempty(b) ? 0 : size(b, 3))),
                       pf=Dict(t - 1 => (u0[t], eta[:, :, t], chi[:, t]) for t in 1:T))
end

"pydyn's draws of the ensemble filter as `InjectedDraws`."
function enkf_injected(d, nx, p)
    z = d["shocks"]
    N = size(z, 2)
    T = size(z, 3)
    b = d["burnin"]
    k = size(d["prop_eta"], 1)
    JDyn.InjectedDraws(N=N, initial=Matrix{Float64}(d["initial"]),
                       burnin=Dict(t - 1 => Matrix{Float64}(b[:, :, t]) for t in 1:size(b, 3)),
                       shocks=Dict(t - 1 => Matrix{Float64}(z[:, :, t]) for t in 1:T),
                       measurement=Dict(t - 1 => Matrix{Float64}(d["measurement"][:, :, t]) for t in 1:T),
                       proposal=Dict(t - 1 => (Matrix{Float64}(d["prop_eta"][:, :, t]), d["prop_chi"][:, t], d["prop_un"][:, t]) for t in 1:T))
end

"An OccBin estimation of NKM (as pydyn's tests build it: measurement error `me` times the variance of each series)."
function nkm_est(nobs=60; data=nothing, me=0.05, model=NKM, kw...)
    d = data === nothing ? NKMDATA : data
    e = with_logger(NullLogger()) do
        JDyn.Estimation(model; data=d, nobs=nobs, first_obs=1, mode_compute=0, mh_replic=0, kw...)
    end
    v = [(x = filter(!isnan, NKMDATA[:, j]); sum(abs2, x .- sum(x) / length(x)) / length(x)) for j in 1:size(NKMDATA, 2)]
    e.H0 .= Matrix(Diagonal(me .* v))
    X = NKM_THETA
    e, size(X, 1) == e.n ? X[:, 1] : vec(X[1, :])
end

"The model with extra lines before the estimation command of the .mod file."
function with_native(lines; file=NKM_FILE)
    d = mktempdir()
    src = read(file, String)
    i = findfirst("estimation(datafile", src)
    cp(joinpath(dirname(file), "occest_nkm_data.csv"), joinpath(d, "occest_nkm_data.csv"); force=true)
    write(joinpath(d, "native.mod"), i === nothing ? src * lines : src[1:first(i)-1] * lines * src[first(i):end])
    with_logger(NullLogger()) do
        JDyn.load(joinpath(d, "native.mod"))
    end
end

"""
The exact likelihood of `nk_occ.mod` (one shock: the observables are a function of the exogenous state alone), a sequence
of one-dimensional integrals on a grid. The port of `_exact` of pydyn's tests/test_obc_pf.py.
"""
function exact_nk(tr, rows, Y, R; sig=0.006, G=2001, width=8, rho=0.8)
    sda = sig / sqrt(1 - rho^2)
    a = collect(range(-width, width, G)) .* sda
    d = a[2] - a[1]
    g = JDyn.sf_step(tr, zeros(JDyn.sf_dim(tr), G), reshape(a ./ sig, 1, G))[1][rows, :]
    f = exp.(-0.5 .* (a ./ sda) .^ 2) ./ sda ./ sqrt(2pi)
    K = [exp(-0.5 * ((a[i] - rho * a[j]) / sig)^2) / sig / sqrt(2pi) * d for i in 1:G, j in 1:G]
    ll = 0.0
    for t in 1:size(Y, 2)
        f = K * f
        o = findall(isfinite, view(Y, :, t))
        isempty(o) && continue
        v = diag(R)[o]
        lp = [-0.5 * sum((Y[o[k], t] - g[o[k], i])^2 / v[k] for k in eachindex(o)) - 0.5 * sum(log.(2pi .* v)) for i in 1:G]
        mx = maximum(lp)
        f .*= exp.(lp .- mx)
        z = sum(f) * d
        f ./= z
        ll += mx + log(z)
    end
    ll
end

"Data simulated from a transition with one shock: `(Y, R, binding)`, measurement error `me` times the variance."
function simulate_transition(tr, rows, seed, T, me; burn=50)
    rng = Xoshiro(seed)
    X = zeros(JDyn.sf_dim(tr), 1)
    Y, B = zeros(length(rows), T), falses(T)
    for t in 1:burn+T
        X, flags, _ = JDyn.sf_step(tr, X, fill(randn(rng), 1, 1))
        t > burn && (Y[:, t-burn] = X[rows, 1]; B[t-burn] = flags[1, 1])
    end
    v = [sum(abs2, Y[j, :] .- sum(Y[j, :]) / T) / T for j in 1:length(rows)]
    Y .+ sqrt.(me .* v) .* randn(rng, length(rows), T), Matrix(Diagonal(me .* v)), B
end

"The message of the error that `f` throws (\"\" when it does not)."
function errmsg(f)
    try
        with_logger(f, NullLogger())
    catch e
        return sprint(showerror, e)
    end
    ""
end
