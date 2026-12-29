# Transcription of Dynare 7.2's matlab/optimization/simulated_annealing.m (mode_compute=2): Corana et al.'s simulated annealing as
# Dynare's `dynare_minimize_objective.m` calls it. Same loops, same order of the uniform draws (one `rand(1,1)` per trial coordinate
# and one per out-of-bounds replacement, one per downhill acceptance test), so that with Octave's stream (`OctaveRNG`, Dynare's
# seeding) it replays Dynare's run under Octave.

"Dynare's `options_.saopt` defaults (default_option_values.m)."
const SAOPT_DYNARE_DEFAULTS = Dict{String,Any}("neps" => 10, "maximizer_indicator" => 0, "rt" => 0.10, "MaxIter" => 100000, "verbosity" => 1,
    "TolFun" => 1.0e-8, "initial_temperature" => 15.0, "ns" => 10, "nt" => 10, "step_length_c" => 0.1, "initial_step_length" => 1.0)

"""
    simulated_annealing(fcn, x, opt, lb, ub; rng) -> (xopt, fopt, exitflag, n_accepted, n_total, n_out_of_bounds, t, vm, message)

`fcn(x)` is minus the log posterior (`opt["maximizer_indicator"] == 0`). `opt` holds the keys of `SAOPT_DYNARE_DEFAULTS` (`step_length_c` and
`initial_step_length` already expanded to vectors of length `length(x)`); `lb`, `ub` are finite.
"""
function simulated_annealing(fcn, x0::AbstractVector, opt::AbstractDict, lb::AbstractVector, ub::AbstractVector; rng=Random.default_rng())
    c = Float64.(opt["step_length_c"])
    t = Float64(opt["initial_temperature"])
    vm = Float64.(opt["initial_step_length"])
    neps, ns, nt = Int(opt["neps"]), Int(opt["ns"]), Int(opt["nt"])
    rt, tolfun, maxiter = Float64(opt["rt"]), Float64(opt["TolFun"]), opt["MaxIter"]
    maxind = Int(opt["maximizer_indicator"])
    verbosity = Int(opt["verbosity"])
    x = Float64.(x0)
    n = length(x)
    xp = zeros(n)
    n_accepted = 0; n_oob = 0; n_total = 0
    exitflag = 99; message = "something wrong"
    xopt = copy(x)
    nacp = zeros(n)
    fstar = fill(1e20, neps)
    if t <= 0.0
        message = "The initial temperature is not positive. Reset the variable t"
        verbosity > 0 && println("\n", message, "\n")
        return xopt, NaN, 3, n_accepted, n_total, n_oob, t, vm, message
    end
    if sum(x .> ub) + sum(x .< lb) > 0
        message = "Initial condition out of bounds"
        verbosity > 0 && println("\n", message, "\n")
        return xopt, NaN, 2, n_accepted, n_total, n_oob, t, vm, message
    end
    f = fcn(x)
    maxind == 0 && (f = -f)
    n_total += 1
    fopt = f
    fstar[1] = f
    while true
        nup = 0; nrej = 0; nnew = 0; ndown = 0; lnobds = 0
        m = 1
        while m <= nt
            j = 1
            while j <= ns
                h = 1
                while h <= n
                    for i in 1:n
                        if i == h
                            xp[i] = x[i] + (rand(rng) * 2.0 - 1.0) * vm[i]
                        else
                            xp[i] = x[i]
                        end
                        if xp[i] < lb[i] || xp[i] > ub[i]
                            xp[i] = lb[i] + (ub[i] - lb[i]) * rand(rng)
                            lnobds += 1
                            n_oob += 1
                        end
                    end
                    fp = fcn(xp)
                    maxind == 0 && (fp = -fp)
                    n_total += 1
                    if n_total >= maxiter
                        message = "Too many function evaluations; consider increasing optim.MaxIter or optim.TolFun or decreasing optim.nt or optim.rt. These results are likely to be poor"
                        verbosity > 0 && println("\n", message, "\n")
                        maxind == 0 && (fopt = -fopt)
                        return xopt, fopt, 1, n_accepted, n_total, n_oob, t, vm, message
                    end
                    if fp >= f
                        x .= xp
                        f = fp
                        n_accepted += 1
                        nacp[h] += 1
                        nup += 1
                        if fp > fopt
                            xopt = copy(xp)
                            fopt = fp
                            nnew += 1
                        end
                    else
                        p = _gexp((fp - f) / t)
                        pp = rand(rng)
                        if pp < p
                            x .= xp
                            f = fp
                            n_accepted += 1
                            nacp[h] += 1
                            ndown += 1
                        else
                            nrej += 1
                        end
                    end
                    h += 1
                end
                j += 1
            end
            for i in 1:n
                ratio = nacp[i] / ns
                if ratio > 0.6
                    vm[i] = vm[i] * (1.0 + c[i] * (ratio - 0.6) / 0.4)
                elseif ratio < 0.4
                    vm[i] = vm[i] / (1.0 + c[i] * ((0.4 - ratio) / 0.4))
                end
                vm[i] > (ub[i] - lb[i]) && (vm[i] = ub[i] - lb[i])
            end
            fill!(nacp, 0.0)
            m += 1
        end
        quit = false
        fstar[1] = f
        (fopt - fstar[1]) <= tolfun && (quit = true)
        sum(abs.(f .- fstar) .> tolfun) > 0 && (quit = false)
        if quit
            exitflag = 0
            maxind == 0 && (fopt = -fopt)
            message = "SA achieved termination criteria."
            return xopt, fopt, exitflag, n_accepted, n_total, n_oob, t, vm, message
        end
        t = rt * t
        for i in neps:-1:2
            fstar[i] = fstar[i-1]
        end
        f = fopt
        x = copy(xopt)
    end
end

# ---------------------------------------------------------------------------------------------------------------------------------
# simpsa (mode_compute=10): Cardoso, Salcedo and de Azevedo's simplex-simulated-annealing hybrid, as Dynare's matlab/optimization/simpsa.m
# (Copyright (C) 2006 Donghoon Lee, Matthias Pilz; modified by Dynare). Transcribed with its order of draws: rand per initial vertex
# coordinate, rand(NDIM+1,1) per iteration, one rand per AMOTRY.
#
# Dynare bug (simpsa.m, "multiple contraction"): the costs are recomputed for the vertices 2:NDIM only, not 2:NDIM+1, so the last
# vertex keeps the cost of its old position. JDyn computes all NDIM vertices by default; `replicate_dynare_bugs=true` reproduces Dynare.

"Dynare's `options_.simpsa` defaults (default_option_values.m)."
const SIMPSA_DEFAULTS = Dict{String,Any}("TOLFUN" => 1e-4, "TOLX" => 1e-4, "TEMP_END" => 0.1, "COOL_RATE" => 10.0,
    "INITIAL_ACCEPTANCE_RATIO" => 0.95, "MIN_COOLING_FACTOR" => 0.9, "MAX_ITER_TEMP_FIRST" => 50, "MAX_ITER_TEMP_LAST" => 2000,
    "MAX_ITER_TEMP" => 10, "MAX_ITER_TOTAL" => 5000, "MAX_TIME" => 2500.0, "MAX_FUN_EVALS" => 20000, "DISPLAY" => "iter")

mutable struct _SimpsaState
    ybest::Float64
    pbest::Vector{Float64}
    nfun::Int
    temp::Float64
end

function _simpsa_cost(fun, st::_SimpsaState, p::AbstractVector, lb, ub)
    for i in eachindex(p)
        p[i] < lb[i] && return 1e12 + (lb[i] - p[i]) * 1e6
        p[i] > ub[i] && return 1e12 + (p[i] - ub[i]) * 1e6
    end
    y = Float64(fun(Vector{Float64}(p)))
    st.nfun += 1
    if y < st.ybest
        st.ybest = y
        st.pbest = Float64.(p)
    end
    y
end

function _simpsa_amotry(fun, st, P, fac, lb, ub, rng)
    nd = size(P, 2)
    psum = zeros(nd)
    for i in 1:nd                       # sum(P(1:NDIM,:)): column sums accumulated down the rows
        a = 0.0
        for r in 1:nd
            a += P[r, i]
        end
        psum[i] = a / nd
    end
    ptry = psum .* (1 - fac) .+ P[end, :] .* fac
    ytry = _simpsa_cost(fun, st, ptry, lb, ub)
    yftry = ytry - st.temp * abs(_glog(rand(rng)))          # Octave's log (glibc)
    yftry, ytry, ptry
end

"""
    simpsa(fun, x0, lb, ub, opt; rng, replicate_dynare_bugs=false) -> (x, fval, exitflag, output)

`opt` as `SIMPSA_DEFAULTS` (plus optionally `TEMP_START`); `output` has `MESSAGE`, `nITERATIONS`, `nFUN_EVALS`.
"""
function simpsa(fun, x0::AbstractVector, lb::AbstractVector, ub::AbstractVector, opt::AbstractDict; rng=Random.default_rng(),
                replicate_dynare_bugs::Bool=false)
    nd = length(x0)
    o = opt
    exitflag = -2
    message = "something wrong"
    P = zeros(nd + 1, nd)
    Y = zeros(nd + 1)
    st = _SimpsaState(Inf, Float64.(x0), 1, 0.0)
    st.ybest = Inf                      # YBEST is a global of the previous run in Dynare (cleared by `global` only once); it is set below
    st.ybest = _simpsa_cost_first(fun, st, x0, lb, ub)
    ybest0 = st.ybest
    temp_start = get(o, "TEMP_START", nothing)
    st.temp = temp_start === nothing ? abs(ybest0) * 1e5 : Float64(temp_start)
    t0 = time()
    st.nfun = 1
    niter = 0
    temp_loop = 1
    succ = 0; unsucc = 0; unsucc_costs = 0.0
    algostep = "initial simplex"
    while true
        exitflag != -2 && break
        if temp_loop == 1
            maxitertemp = o["MAX_ITER_TEMP_FIRST"] * nd
            temp_start === nothing && (succ = 0; unsucc = 0; unsucc_costs = 0.0)
        elseif st.temp < o["TEMP_END"]
            st.temp = 0.0
            maxitertemp = o["MAX_ITER_TEMP_LAST"] * nd
        else
            maxitertemp = o["MAX_ITER_TEMP"] * nd
        end
        P[1, :] .= st.pbest
        Y[1] = _simpsa_cost(fun, st, P[1, :], lb, ub)
        for k in 1:nd
            P[k+1, :] .= P[1, :]
            P[k+1, k] = lb[k] + rand(rng) * (ub[k] - lb[k])
            Y[k+1] = _simpsa_cost(fun, st, P[k+1, :], lb, ub)
        end
        algostep = "initial simplex"
        costs = zeros(max(0, floor(Int, (nd + 1) * maxitertemp)))
        itertemp = 0
        for it in 1:floor(Int, maxitertemp)
            itertemp = it
            niter += 1
            yfluct = Y .+ st.temp .* abs.(_glog.(rand(rng, nd + 1)))
            ord = sortperm(yfluct; alg=MergeSort)          # sortrows(..., 1) is stable
            yfluct = yfluct[ord]; Y = Y[ord]; P = P[ord, :]
            if abs(maximum(Y) - minimum(Y)) < o["TOLFUN"] && temp_loop != 1
                message = "Change in the objective function value less than the specified tolerance (TOLFUN)."
                exitflag = 1
                break
            end
            dmax = 0.0
            for r in 1:nd, c in 1:nd
                dmax = max(dmax, abs(P[r+1, c] - P[r, c]))
            end
            if dmax < o["TOLX"] && temp_loop != 1
                message = "Change in X less than the specified tolerance (TOLX)."
                exitflag = 2
                break
            end
            if niter >= o["MAX_ITER_TOTAL"] * nd || st.nfun >= o["MAX_FUN_EVALS"] * nd * (nd + 1)
                message = "Maximum number of function evaluations (MAX_FUN_EVALS*NDIM*(NDIM+1)) or iterations (MAX_ITER_TOTAL*NDIM) reached."
                exitflag = 0
                break
            end
            if (time() - t0) / 60 > o["MAX_TIME"]
                message = "Exceeded maximum time."
                exitflag = -1
                break
            end
            yftry, ytry, ptry = _simpsa_amotry(fun, st, P, -1, lb, ub, rng)
            if yftry <= yfluct[1]
                yftryexp, ytryexp, ptryexp = _simpsa_amotry(fun, st, P, -2, lb, ub, rng)
                if yftryexp < yftry
                    P[end, :] .= ptryexp; Y[end] = ytryexp; algostep = "reflection and expansion"
                else
                    P[end, :] .= ptry; Y[end] = ytry; algostep = "reflection"
                end
            elseif yftry >= yfluct[nd]
                yfc, yc, pc = _simpsa_amotry(fun, st, P, -0.5, lb, ub, rng)
                if yfc < yfluct[end]
                    P[end, :] .= pc; Y[end] = yc; algostep = "one dimensional contraction"
                else
                    for r in 2:nd+1, c in 1:nd
                        P[r, c] = 0.5 * (P[r, c] + P[1, c])
                    end
                    last_k = dynare_bug("simpsa-contraction", replicate_dynare_bugs) ? nd : nd + 1          # simpsa.m: `for k=2:NDIM`, a bug
                    for k in 2:last_k
                        Y[k] = _simpsa_cost(fun, st, P[k, :], lb, ub)
                    end
                    algostep = "multiple contraction"
                end
            else
                P[end, :] .= ptry; Y[end] = ytry; algostep = "reflection"
            end
            if temp_loop == 1 && temp_start === nothing
                if Y[1] > Y[end]
                    succ += 1
                elseif Y[1] <= Y[end]
                    unsucc += 1
                    unsucc_costs += (Y[end] - Y[1])
                end
            end
        end
        itertemp < maxitertemp && break
        costs[(itertemp-1)*nd+1:itertemp*nd+1] .= Y
        if temp_loop == 1 && temp_start === nothing
            st.temp = -(unsucc_costs / (succ + unsucc)) / _glog(((succ + unsucc) * o["INITIAL_ACCEPTANCE_RATIO"] - succ) / unsucc)
        else
            n = length(costs)
            mu = _seqsum(costs) / n
            sd = sqrt(_seqsum(abs2.(costs .- mu)) / (n - 1))
            cooling = 1 / (1 + st.temp * _glog(Float64(1 + o["COOL_RATE"])) / (3 * sd))
            st.temp = st.temp * min(o["MIN_COOLING_FACTOR"], cooling)
        end
        temp_loop += 1
    end
    st.pbest, st.ybest, exitflag, (MESSAGE=message, nITERATIONS=niter, nFUN_EVALS=st.nfun)
end

# the first YBEST of simpsa.m is CALCULATE_COST with YBEST still unset (the comparison `YTRY < YBEST` is against the previous value of
# a global: empty on a first call, so the update is skipped and YBEST takes the cost); the cost itself
function _simpsa_cost_first(fun, st, x0, lb, ub)
    p = Float64.(x0)
    for i in eachindex(p)
        p[i] < lb[i] && return 1e12 + (lb[i] - p[i]) * 1e6
        p[i] > ub[i] && return 1e12 + (p[i] - ub[i]) * 1e6
    end
    Float64(fun(p))
end
