# Milliseconds of processor time per likelihood of the filters with a bound:  julia --project=. bench/filters/run.jl
# sw_fin.mod: Smets-Wouters with a lower bound on the policy rate and a made-up financial block (39 variables, 16 states, 10 shocks, 10 series); sw_fin_me.mod: with measurement
# errors; sw_fin2.mod: with second-order terms too. sw_fin_data.txt: 110 quarters simulated with pydyn at the parameters of the file (seed 318), the bound binding in a third of them.
using JDyn, DelimitedFiles, LinearAlgebra, Logging, Printf
BLAS.set_num_threads(1)
const DIR = mktempdir(); foreach(f -> cp(joinpath(@__DIR__, f), joinpath(DIR, f)), ("sw_fin.mod", "sw_fin_me.mod", "sw_fin2.mod", "sw_fin_data.txt"))
const D = readdlm(joinpath(DIR, "sw_fin_data.txt"))
const TH = [1.488, 0.0593, 0.05]
function run(name, file, n; kw...)
    e = with_logger(NullLogger()) do
        m = JDyn.load(joinpath(DIR, file))
        JDyn.Estimation(m; data=D, first_obs=1, nobs=size(D, 1), mode_compute=0, mh_replic=0, kw...)
    end
    lik = JDyn.log_likelihood(e, TH)
    t = map(1:n) do i
        c = ccall(:clock, Clong, ())
        JDyn.log_likelihood(e, TH .* (1 + 1e-3i))
        (ccall(:clock, Clong, ()) - c) / 1e3
    end
    @printf("%-28s best %8.1f  median %8.1f   log likelihood %.10f\n", name, minimum(t), sort(t)[cld(n, 2)], lik)
end
const NEWS = (obc_method="news", obc_formulation="regime")
run("ensemble filter, order 1", "sw_fin_me.mod", 40; obc_filter="enkf", NEWS...)
run("ensemble filter, order 2", "sw_fin2.mod", 15; obc_filter="enkf", obc_order=2, NEWS...)
run("particle filter, order 1", "sw_fin_me.mod", 8; obc_filter="particle", obc_pf_particles=500, NEWS...)
run("particle filter, order 2", "sw_fin2.mod", 5; obc_filter="particle", obc_order=2, obc_pf_particles=200, NEWS...)
run("inversion filter, news", "sw_fin.mod", 60; occbin=Dict("likelihood_inversion_filter" => true), NEWS...)
run("piecewise Kalman filter", "sw_fin_me.mod", 40)
run("... periodic_solution", "sw_fin_me.mod", 40; occbin=Dict("likelihood_periodic_solution" => true))
