# mode_compute = 6: Dynare 7.2's gmhmaxlik.m and gmhmaxlik_core.m (Metropolis-Hastings based mode finding, scale tuning and
# posterior covariance estimation), statement for statement. The random numbers are `randn(npar,1)` and `rand` of the run's stream.
# Believed Dynare bug `gmhmaxlik-restarts-from-initial-point`: every pass of the outer loop restarts from the initial point and the initial
# mean (OldPostMode and MeanPar are never updated in gmhmaxlik.m; OldPostMean is updated but never passed), so only the covariance and the
# scale are carried over. By default each pass starts from the previous pass's PostMode with MeanPar = its PostMean;
# replicate_dynare_bugs reproduces Dynare.

const GMHMAXLIK_DEFAULTS = Dict{String,Any}("iterations" => 3, "number" => 20000, "nclimb" => 200000, "nscale" => 200000,
                                            "target" => 1 / 3, "silent" => false)

"num2str of a double as Octave prints it in the progress lines (`max(log10(abs(x)))+5` significant digits, at least 5 for 'x < 1')."
function _gm_num2str(x::Real)
    isfinite(x) || return string(x)
    x == round(x) && return string(Int(x))
    dgt = floor(Int, log10(max(abs(x)))) + 5
    dgt = clamp(dgt, 5, 16)
    String(strip(Printf.format(Printf.Format("%11.$(dgt)g"), x)))
end

function _gm_chol_lower(C::AbstractMatrix{Float64})
    ochol(Matrix{Float64}(C))'
end

function _gm_mul(A::AbstractMatrix{Float64}, z::AbstractVector{Float64}, oct::Bool)
    oct ? vec(omtimes(A, reshape(z, :, 1))) : A * z
end

"""
    gmhmaxlik_core(fun, xparam1, bounds, o, iScale, lastcall, MeanPar, VarCov, rng) -> (PostMod, PostVar, Scale, PostMean, fcount)

`fun` returns minus the log posterior; `bounds` is the n x 2 matrix of mh_bounds; `o` holds `number`, `nscale`, `nclimb`, `target`, `silent`.
"""
function gmhmaxlik_core(fun, xparam1::Vector{Float64}, bounds::Matrix{Float64}, o, iScale::Float64, lastcall::Bool,
                        MeanPar::Vector{Float64}, VarCov::Matrix{Float64}, rng; oct::Bool=octave_exact())
    fcount = 0
    npar = length(xparam1)
    NumberOfIterations = Int(o["number"])
    MaxTune = Int(o["nscale"])
    MaxClimb = Int(o["nclimb"])
    target = Float64(o["target"])
    CovJump = copy(VarCov)
    ModePar = copy(xparam1)
    inb(p) = all(p .> view(bounds, :, 1)) && all(p .< view(bounds, :, 2))
    objl(p) = -fun(p)
    j = 1; jj = 1
    isux = 0; jsux = 0; test = 0
    ix2 = copy(ModePar)
    ilogpo2 = objl(ix2); fcount += 1
    mlogpo2 = ilogpo2
    dd = try
        _gm_chol_lower(CovJump)
    catch
        Matrix{Float64}(I, size(CovJump, 1), size(CovJump, 1))
    end
    while j <= MaxTune
        proposal = _gm_mul(iScale * dd, randn(rng, npar), oct) + ix2
        if inb(proposal)
            logpo2 = objl(proposal); fcount += 1
        else
            logpo2 = -Inf
        end
        if logpo2 > -Inf && _mlog(rand(rng)) < logpo2 - ilogpo2
            ix2 = proposal
            if logpo2 > mlogpo2
                ModePar = proposal
                mlogpo2 = logpo2
            end
            ilogpo2 = logpo2
            isux += 1
            jsux += 1
        end
        if j % 500 == 0
            test1 = jsux / jj
            cfactor = test1 / target
            iScale = cfactor > 0 ? iScale * cfactor : iScale / 10
            jsux = 0; jj = 0
            (cfactor > 0.90 && cfactor < 1.10) && (test += 1)
            test > 4 && break
        end
        j += 1
        jj += 1
    end
    # estimation of the posterior covariance
    j = 1
    isux = 0
    ilogpo2 = objl(ix2); fcount += 1
    while j <= NumberOfIterations
        j += 1
        proposal = _gm_mul(iScale * dd, randn(rng, npar), oct) + ix2
        if inb(proposal)
            logpo2 = objl(proposal); fcount += 1
        else
            logpo2 = -Inf
        end
        if logpo2 > -Inf && _mlog(rand(rng)) < logpo2 - ilogpo2
            ix2 = proposal
            if logpo2 > mlogpo2
                ModePar = proposal
                mlogpo2 = logpo2
            end
            ilogpo2 = logpo2
            isux += 1
            jsux += 1
        end
        oldMeanPar = MeanPar
        MeanPar = oldMeanPar + (1 / j) * (ix2 - oldMeanPar)
        CovJump = ((CovJump + oldMeanPar * oldMeanPar') - MeanPar * MeanPar') +
                  (1 / j) * ((ix2 * ix2' - CovJump) - oldMeanPar * oldMeanPar')
    end
    PostVar = CovJump
    PostMean = MeanPar
    if lastcall
        j = 1; jj = 1
        isux = 0; jsux = 0
        test = 0
        ilogpo2 = objl(ix2); fcount += 1
        dd = try
            _gm_chol_lower(CovJump)
        catch
            throw(EstimationError("gmhmaxlik_core: the estimated posterior covariance matrix is not positive definite (Octave: chol: input matrix must be positive definite)"))
        end
        while j <= MaxTune
            proposal = _gm_mul(iScale * dd, randn(rng, npar), oct) + ix2
            if inb(proposal)
                logpo2 = objl(proposal); fcount += 1
            else
                logpo2 = -Inf
            end
            if logpo2 > -Inf && _mlog(rand(rng)) < logpo2 - ilogpo2
                ix2 = proposal
                if logpo2 > mlogpo2
                    ModePar = proposal
                    mlogpo2 = logpo2
                end
                ilogpo2 = logpo2
                isux += 1
                jsux += 1
            end
            if j % 1000 == 0
                test1 = jsux / jj
                cfactor = test1 / target
                iScale = iScale * cfactor
                jsux = 0; jj = 0
                (cfactor > 0.90 && cfactor < 1.10) && (test += 1)
                test > 4 && break
            end
            j += 1
            jj += 1
        end
        Scale = iScale
        if MaxClimb != 0
            j = 1; jj = 1
            jsux = 0
            test = 0
            while j <= MaxClimb
                proposal = _gm_mul(iScale * dd, randn(rng, npar), oct) + ModePar
                if inb(proposal)
                    logpo2 = objl(proposal); fcount += 1
                else
                    logpo2 = -Inf
                end
                if logpo2 > mlogpo2
                    ModePar = proposal
                    mlogpo2 = logpo2
                    jsux += 1
                end
                if j % 200 == 0
                    test = jsux <= 1 ? test + 1 : 0
                    jsux = 0
                    jj = 0
                    test > 4 && (iScale = iScale / 1.10)
                    sqrt(maximum(diag(iScale * CovJump))) < 1e-4 && break
                end
                j += 1
                jj += 1
            end
        end
    else
        Scale = iScale
    end
    ModePar, PostVar, Scale, PostMean, fcount
end

"""
    gmhmaxlik(fun, xinit, Hinit, iscale, bounds, priorstd, gopts, optim_opt, rng) -> (PostMode, HessianMatrix, Scale, ModeValue, fcount)

`Hinit` is the previous Hessian or `nothing`; `optim_opt` the `optim(...)` options of the estimation statement (NumberOfMh, ncov-mh,
nscale-mh, nclimb-mh, InitialCovarianceMatrix, AcceptanceRateTarget).
"""
function gmhmaxlik(fun, xinit::Vector{Float64}, Hinit, iscale::Float64, bounds::Matrix{Float64}, priorstd::Vector{Float64}, gopts, optim_opt, rng;
                   oct::Bool=octave_exact(), replicate_dynare_bugs::Bool=false)
    o = Dict{String,Any}(string(k) => v for (k, v) in gopts)
    o["varinit"] = Hinit !== nothing ? "previous" : "prior"
    for (k, v) in optim_opt
        if k == "NumberOfMh"; o["iterations"] = v
        elseif k == "ncov-mh"; o["number"] = v
        elseif k == "nscale-mh"; o["nscale"] = v
        elseif k == "nclimb-mh"; o["nclimb"] = v
        elseif k == "InitialCovarianceMatrix"
            s = string(v)
            if s == "previous"
                Hinit === nothing && throw(EstimationError("gmhmaxlik: No previous estimate of the Hessian matrix available! You cannot use the InitialCovarianceMatrix option!"))
                o["varinit"] = "previous"
            elseif s in ("prior", "identity")
                o["varinit"] = s
            else
                throw(EstimationError("gmhmaxlik: Unknown value for option 'InitialCovarianceMatrix'!"))
            end
        elseif k == "AcceptanceRateTarget"
            o["target"] = Float64(v)
            (o["target"] > 1 || o["target"] < eps()) &&
                throw(EstimationError("gmhmaxlik: The value of option AcceptanceRateTarget should be a double between 0 and 1!"))
        else
            @warn "gmhmaxlik: Unknown option ($k)!"
        end
    end
    fcount = 0
    OldModeValue = fun(xinit); fcount += 1
    MeanPar = copy(xinit)
    CovJump = if o["varinit"] == "previous"
        oinv(Matrix{Float64}(Hinit))
    elseif o["varinit"] == "prior"
        stdev = copy(priorstd)
        stdev[isinf.(stdev)] .= sqrt(10.0)
        Matrix(Diagonal(stdev .^ 2))
    else
        Matrix(Diagonal(fill(0.1, length(priorstd))))
    end
    OldPostVariance = CovJump
    OldPostMean = xinit
    OldPostMode = xinit
    Scale = iscale
    PostMode = xinit; PostVariance = CovJump; ModeValue = OldModeValue
    iters = Int(o["iterations"])
    for i in 1:iters
        if i > 1 && dynare_bug("gmhmaxlik-restarts-from-initial-point", replicate_dynare_bugs) == false
            OldPostMode = PostMode; MeanPar = OldPostMean
        end
        PostMode, PostVariance, Scale, PostMean, fc = gmhmaxlik_core(fun, copy(OldPostMode), bounds, o, Scale, i == iters, copy(MeanPar),
                                                                   OldPostVariance, rng; oct=oct)
        fcount += fc
        ModeValue = fun(PostMode); fcount += 1
        dVariance = maximum(abs.(PostVariance - OldPostVariance))
        dMean = maximum(abs.(PostMean - OldPostMean))
        if !o["silent"]
            println()
            println("="^58)
            println("   Change in the posterior covariance matrix = ", _gm_num2str(dVariance), ".")
            println("   Change in the posterior mean = ", _gm_num2str(dMean), ".")
            println("   Current mode = ", _gm_num2str(ModeValue))
            println("   Mode improvement = ", _gm_num2str(abs(OldModeValue - ModeValue)))
            println("   New value of jscale = ", _gm_num2str(Scale))
            println("="^58)
        end
        OldModeValue = ModeValue
        OldPostMean = PostMean
        OldPostVariance = PostVariance
    end
    HessianMatrix = oinv(PostVariance)
    if !o["silent"]
        println()
        println("Optimal value of the scale parameter = ", _gm_num2str(Scale))
        println()
    end
    PostMode, HessianMatrix, Scale, ModeValue, fcount
end
