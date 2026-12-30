# `heteroskedastic_shocks` blocks and the `heteroskedastic_filter` estimation option (port of pydyn/heteroskedastic.py; Dynare's
# get_Qvec_heteroskedastic_filter.m and the "set heteroskedastic shocks" section of dynare_estimation_init.m).
# `values` replace the variance of a shock (given as standard deviations) in the periods, `scales` multiply its standard deviation.
# Periods are those of the .mod file, counted from first_obs; the arrays have nobs + 1 columns. Periods given as dates are located from the date of the first observation used (`first_date`, dataset_.dates(1)).

"`(Qvalue_orig, Qscale_orig)`: `(exo index, first period, last period, value)` in the order of the .mod file; `overwrite` discards earlier blocks. A period given as a date is a `(frequency, time)` pair."
function heteroskedastic_blocks(m::Model)
    values = Tuple{Int,Any,Any,Float64}[]
    scales = Tuple{Int,Any,Any,Float64}[]
    period(x) = (x isa AbstractString && occursin(r"[A-Za-z]", x)) ?
        (d = _date_of(x); d === nothing ? throw(ModelError("heteroskedastic_shocks: $x is not a date")) : d) : Int(_numval(x))
    for st in executed(m)
        get_or(st, "statementName", "") == "heteroskedastic_shocks" || continue
        if get_or(st, "overwrite", false) == true
            empty!(values); empty!(scales)
        end
        for (key, sub, out) in (("shocks_values", "values", values), ("shocks_scales", "scales", scales))
            for d in get_or(st, key, [])
                haskey(m.ix, d["var"]) || throw(ModelError("heteroskedastic_shocks: $(d["var"]) is not a stochastic shock"))
                for v in d[sub]
                    push!(out, (m.ix[d["var"]], period(v["period1"]), period(v["period2"]), Float64(_value(m, v["value"]))))
                end
            end
        end
    end
    values, scales
end

has_heteroskedastic_blocks(m::Model) = any(st -> get_or(st, "statementName", "") == "heteroskedastic_shocks", executed(m))

"`M_.heteroskedastic_shocks.Qvalue` and `.Qscale`: (n_exo, nobs + 1), NaN where not set (variances / squared scales)."
function heteroskedastic_arrays(m::Model, nobs::Integer, first_obs::Integer=1; first_date=nothing)
    values, scales = heteroskedastic_blocks(m)
    Qvalue = fill(NaN, m.n_exo, nobs + 1)
    Qscale = fill(NaN, m.n_exo, nobs + 1)
    for (out, entries) in ((Qvalue, values), (Qscale, scales))
        for (i, p1, p2, v) in entries
            if p1 isa Tuple
                first_date === nothing && throw(ModelError("heteroskedastic_shocks: periods are dates but the data have none"))
                (p1[1] == first_date[1] && p2[1] == first_date[1]) ||
                    throw(ModelError("heteroskedastic_shocks: dates in \"periods\" do not have the same frequency as those in the dataset"))
                for p in max(Int(p1[2] - first_date[2]) + 1, 1):min(Int(p2[2] - first_date[2]) + 1, nobs)
                    out[i, p] = v^2
                end
                continue
            end
            for p in max(p1, first_obs):min(p2, nobs + first_obs)
                out[i, p-first_obs+1] = v^2
            end
        end
    end
    any(.!isnan.(Qvalue) .& .!isnan.(Qscale)) &&
        throw(ModelError("Scale and value defined for the same shock in the same period with \"heteroskedastic_shocks\"."))
    Qvalue, Qscale
end

"""
Says once per run that `forecast=` after an estimation uses the standard deviations of the `shocks` block, as Dynare (`forecasts.run` reads `M_.Sigma_e`), where
`heteroskedastic_shocks` sets others for the last period of the sample. No number changes.
"""
function heteroskedastic_forecast_note(est)
    m, o = est.model, est.options
    _est_flag(get(o, "heteroskedastic_filter", false)) && has_heteroskedastic_blocks(m) || return nothing
    value, scale = heteroskedastic_arrays(m, est.nobs, _first_period(o); first_date=get(o, "first_date", nothing))
    sd0 = sqrt.(diag(covariances(est, est.x0)[1]))
    v, s = value[:, end-1], scale[:, end-1]                             # (the last column belongs to the period after the sample)
    sd = [(isnan(v[i]) ? sd0[i] : sqrt(v[i])) * (isnan(s[i]) ? 1.0 : sqrt(s[i])) for i in eachindex(sd0)]
    k = findall(abs.(sd .- sd0) .> 1e-12 .* max.(sd, sd0))
    isempty(k) && return nothing
    f(x) = string(round(x; sigdigits=4))
    @warn "forecast: the forecasts beyond the sample use the standard deviations of the shocks block (or their estimates), not those that heteroskedastic_shocks sets for the last " *
          "period of the sample (as Dynare). At the initial values: " * join(("$(m.exo_names[i]) $(f(sd0[i])) in the forecast, $(f(sd[i])) in the last period" for i in k), ", ") *
          ". To keep the last value in the forecast, make it the one of the shocks block and give the earlier periods in heteroskedastic_shocks." _group = :heteroskedastic_forecast
    nothing
end

"`get_Qvec_heteroskedastic_filter.m`: the (n_exo, n_exo, nobs + 1) path of the shock covariance matrix."
function heteroskedastic_qvec(Q::AbstractMatrix, Qvalue::AbstractMatrix, Qscale::AbstractMatrix)
    Q = Matrix{Float64}(Q)
    kn = size(Qvalue, 2)
    isqdiag = all(abs.(Q .- Diagonal(diag(Q))) .< 1e-14)
    out = repeat(Q, 1, 1, kn)
    for k in 1:kn
        Qk = @view out[:, :, k]
        if k > 1 && all(i -> isequal(Qvalue[i, k], Qvalue[i, k-1]) && isequal(Qscale[i, k], Qscale[i, k-1]), axes(Qvalue, 1))
            Qk .= @view out[:, :, k-1]                       # nothing changes
            continue
        end
        inx = findall(!isnan, Qvalue[:, k])
        if !isempty(inx)
            if isqdiag
                Qk[inx, inx] = Matrix(Diagonal(Qvalue[inx, k]))
            else
                for s in inx
                    if Q[s, s] > 1e-14
                        sc = sqrt(Qvalue[s, k] / Q[s, s])
                        Qk[s, :] .*= sc
                        Qk[:, s] .*= sc
                    else
                        Qk[s, s] = Qvalue[s, k]
                    end
                end
            end
        end
        inx = findall(!isnan, Qscale[:, k])
        if !isempty(inx)
            if isqdiag
                Qk[inx, inx] = Qk[inx, inx] .* Matrix(Diagonal(Qscale[inx, k]))
            else
                for s in inx
                    sc = sqrt(Qscale[s, k])
                    Qk[s, :] .*= sc
                    Qk[:, s] .*= sc
                end
            end
        end
    end
    out
end

"The different slices of `Qv` and which of them each period has."
function _different_slices(Qv::AbstractArray{<:Real,3})
    first_, at = Int[], zeros(Int, size(Qv, 3))
    for k in axes(Qv, 3)
        Q = view(Qv, :, :, k)
        j = k > 1 && Q == view(Qv, :, :, k - 1) ? at[k-1] : findfirst(q -> Q == view(Qv, :, :, q), first_)
        j === nothing && (push!(first_, k); j = length(first_))
        at[k] = j
    end
    first_, at
end
"`R Q_t R'` for every slice of `Qv`: (n_states, n_states, nobs + 1), one product for each different covariance matrix."
function heteroskedastic_rqr(R::AbstractMatrix, Qv::AbstractArray{<:Real,3})
    slices, at = _different_slices(Qv)
    # kalman_filter.m: QQ = R*Qvec(:,:,t+1)*transpose(R) (Octave mode: Octave's products)
    path = _QQPath([octave_exact() ? omtimes(omtimes(Matrix{Float64}(R), Matrix{Float64}(Qv[:, :, k])), Matrix{Float64}(R); tb=true) : R * Qv[:, :, k] * R' for k in slices], at)
    octave_exact() ? Array(path) : path
end

"""
The term `R (Q_1 - Q) R'` that the covariance of the first prediction lacks when `heteroskedastic_shocks` changes a variance in the first period of the sample
(`heteroskedastic-first-period`): the initial covariance of every `lik_init` is made with the ordinary variances `Q`, and Dynare's filters read the changed ones from the
second period on. `nothing` where the first period has the ordinary variances, or with `replicate` (`replicate = nothing`: a place where Dynare is right). The uncertainty about
the state of period 0 has nothing to do with it.
"""
function heteroskedastic_first_period(R::AbstractMatrix, Q::AbstractMatrix, Qvec::AbstractArray{<:Real,3}, replicate::Union{Bool,Nothing})
    D = Matrix{Float64}(Qvec[:, :, 1]) .- Q
    all(iszero, D) && return nothing
    replicate === nothing || !dynare_bug("heteroskedastic-first-period", replicate) || return nothing
    V = R * D * R'
    (V .+ V') ./ 2
end
"""
`P + V` with `V` from `heteroskedastic_first_period`. `guess`: `P` is not derived from the variances of the shocks (Harvey_scale_factor times the identity matrix, `lik_init`
2 and 5). Where the first period's variances are smaller, `P + V` may then not be a covariance matrix (the ordinary shocks alone have more variance than `P`, or other
covariances). In that case the part of `P` that is left to the state of period 0 is replaced by the nearest covariance matrix, and the first period's shocks are added to it.

`block`: the states and observed variables, where `P` has all variables (the smoothers). The likelihood knows only these, and nothing that is estimated for them depends on the
others. So their block is corrected on its own, as the likelihood does it, and the rows of the other variables are made to fit.
"""
function add_first_period(P::AbstractMatrix, V::AbstractMatrix, R::AbstractMatrix, Q::AbstractMatrix, guess::Bool, block=Colon())
    S = P .+ V
    valid(A, size_) = isempty(A) || eigmin(Symmetric(A)) >= -1e-10 * size_
    guess && !valid(S, maximum(abs, P)) || return S
    b = block isa Colon ? collect(axes(P, 1)) : collect(Int, block)
    c = setdiff(axes(P, 1), b)
    W = R * Q * R'
    W1 = W .+ V                                                               # the first period's shocks
    A = Matrix{Float64}(P .- W)                                              # what is left to the state of period 0
    symmetric(X) = (X .+ X') ./ 2
    e = eigen(Symmetric(A[b, b]))
    top = max.(e.values, 0.0)
    Ab = (e.vectors .* top') * e.vectors'
    out = Matrix{Float64}(S)
    valid(S[b, b], maximum(abs, view(P, b, b))) || (out[b, b] = symmetric(Ab .+ W1[b, b]))
    isempty(c) && return out
    # the others: their covariances with the block in the directions that are left, and enough variance of their own
    on = top .> 1e-10 * maximum(top; init=0.0)
    B = A[c, b] * e.vectors[:, on]                                            # (in the directions of the block)
    out[c, b] = B * e.vectors[:, on]' .+ W1[c, b]
    own(X) = (f = eigen(Symmetric(X)); (f.vectors .* max.(f.values, 0.0)') * f.vectors')
    BB = B * Diagonal(1 ./ top[on]) * B'
    out[c, c] = symmetric(own(A[c, c] .- BB) .+ BB .+ W1[c, c])
    if !valid(out, maximum(abs, out))                                         # (the block was valid by itself and kept)
        K = out[c, b] * pinv(Symmetric(out[b, b]); rtol=1e-12)
        KK = symmetric(K * out[c, b]')
        out[c, c] = symmetric(own(out[c, c] .- KK) .+ KK)
    end
    out[b, c] = out[c, b]'
    out
end
"""
For the likelihoods that solve for the shocks (conditional_likelihood, OccBin's inversion filter): `Qvec` if it changes the density of a period after the `presample`, else
`nothing`. Dynare takes the ordinary variances `Q` in every period (`heteroskedastic-filter-ignored`). `observed` (periods x shocks): the shocks that a period's data
determine; each of them needs a variance.
"""
function heteroskedastic_densities(Q::AbstractMatrix, Qvec::AbstractArray{<:Real,3}, replicate::Bool, names, presample::Int, observed::AbstractMatrix{Bool})
    T = size(observed, 1)
    all(t -> view(Qvec, :, :, t) == Q, presample+1:T) && return nothing
    dynare_bug("heteroskedastic-filter-ignored", replicate) && return nothing
    for t in presample+1:T, i in axes(observed, 2)
        observed[t, i] && Qvec[i, i, t] <= 0 &&
            throw(EstimationError("heteroskedastic_shocks switches the shock $(names[i]) off in period $t of the sample, but this likelihood solves for the shocks and needs one with a " *
                                  "variance for each observed series. Leave the series out in those periods (NaN; not possible with conditional_likelihood), give the shock a small " *
                                  "variance, or use the Kalman filter"))
    end
    Qvec
end
