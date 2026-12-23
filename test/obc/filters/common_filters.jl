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
