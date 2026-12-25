# The numerical routines of the sensitivity analysis: matlab/+gsa/*.m of Dynare 7.2 (Copyright (C) 2012-2016 European Commission, Copyright
# (C) 2012-2025 Dynare Team, GPL-3.0-or-later; written by Marco Ratto, Joint Research Centre), ported from pydyn's gsa.py.
#
# smirnov_test.m, stability_mapping_univariate.m, the corrcoef call of stability_mapping_bivariate.m, Sampling_Function_2.m,
# Morris_Measure_Groups.m (without groups: Dynare never passes any), prior_draw.m, teff.m, standardize_columns.m, boxplot.m, cumplot.m and
# the automatic axis limits of Octave (graphics.cc).

# ---------------------------------------------------------------------------------------------- Kolmogorov-Smirnov
"""
    smirnov_test(x1, x2, alpha=0.05, iflag=0) -> (H, prob, d)

`[H, prob, d] = gsa.smirnov_test(x1, x2, alpha, iflag)`: the two-sample Kolmogorov-Smirnov test. `H` is true when the hypothesis of the same
distribution is rejected at level `alpha`; `iflag` 0 two-sided, 1 for F1 > F2, -1 for F2 > F1.
"""
function smirnov_test(x1, x2, alpha::Real=0.05, iflag::Real=0)
    a, b = Float64.(vec([x1;])), Float64.(vec([x2;]))
    n1, n2 = length(a), length(b)
    d = up = down = NaN
    if n1 > 0 && n2 > 0
        # histc on the pooled points: at duplicated points only the last of the equal bins holds the count
        edges = vcat(-Inf, sort!(vcat(a, b); alg=MergeSort), Inf)
        c1, c2 = zeros(Int, length(edges)), zeros(Int, length(edges))
        for v in a
            isnan(v) || (c1[searchsortedlast(edges, v)] += 1)
        end
        for v in b
            isnan(v) || (c2[searchsortedlast(edges, v)] += 1)
        end
        hi, lo, s1, s2 = -Inf, Inf, 0, 0
        for k in 1:length(edges)-1
            s1 += c1[k]; s2 += c2[k]
            dk = s1 / n1 - s2 / n2
            hi = max(hi, dk); lo = min(lo, dk)
        end
        d, up, down = max(hi, -lo), hi, lo != 0 ? -lo : 0.0
    end
    d = iflag == 0 ? d : iflag == 1 ? up : down
    n = n1 + n2 > 0 ? n1 * n2 / (n1 + n2) : NaN
    lam = (n != 0 && !isnan(n)) ? (sqrt(n) + 0.12 + 0.11 / sqrt(n)) * d : NaN
    lam = lam > 0 ? lam : 0.0                                # max(NaN, 0) is 0 in Octave
    prob = if iflag != 0
        _mexp(-2 * lam * lam)
    else
        s = 0.0
        for j in 1:101
            t = _mexp(-2 * lam * lam * (j * j))
            t == 0 && break
            s = isodd(j) ? s + t : s - t
        end
        min(1.0, max(2 * s, 0.0))
    end
    (alpha >= prob, prob, d)
end

"`stability_mapping_univariate`: the p-values and statistics of the two-sided test between two sub-samples, for every column."
function _gsa_univariate(x::Matrix{Float64}, ibeha, inobeha)
    n = size(x, 2)
    proba, dproba = fill(NaN, n), fill(NaN, n)
    for j in 1:n
        _, proba[j], dproba[j] = smirnov_test(x[ibeha, j], x[inobeha, j])
    end
    proba, dproba
end

_gsum(v) = octave_exact() ? _ssum(v) : sum(v)

"Octave's `[r, p] = corrcoef(x)`."
function _gsa_correlations(x::Matrix{Float64})
    m, n = size(x)
    xc = copy(x)
    for j in 1:n
        mu = _gsum(view(x, :, j)) / m
        xc[:, j] .-= mu
    end
    c = (octave_exact() ? omtimes(xc, xc; ta=true, same=true) : xc' * xc) ./ (m - 1)
    s = Float64[sqrt(_gsum(abs2.(view(xc, :, j))) / (m - 1)) for j in 1:n]
    r = c ./ (s * s')
    df = m - 2
    p = fill(NaN, n, n)
    if df > 0
        for k in eachindex(r)
            q = 1 - r[k] * r[k]                                  # |r| can exceed 1 in the last bit
            t = q < 0 ? NaN : sqrt(df) * r[k] / sqrt(q)
            p[k] = isnan(t) ? NaN : isinf(t) ? 0.0 : _o_betainc(df / (df + t * t), df / 2, 0.5)
        end
    end
    for i in 1:n
        r[i, i] = 1.0
        p[i, i] = 1.0
    end
    r, p
end

# ---------------------------------------------------------------------------------------------- Morris design and measures
_gsa_range(lo, step, hi) = Float64[lo + i * step for i in 0:floor(Int, (hi - lo) / step + 1e-9)]

"`Sampling_Function_2(p, k, r, ...)`: `r` trajectories of `k + 1` points in the unit cube, every factor changing once by `p/(2p-2)` in each."
function _morris_sampling(p, k::Int, r::Int, rng)
    delta = p / (2p - 2)
    levels = _gsa_range(0.0, 1 / (p - 1), 1 - delta)
    grid = _gsa_range(0.0, 1 / length(levels), 1.0)
    out = zeros(r * (k + 1), k)
    for i in 1:r
        u = _urand(rng, k)
        sgn = Float64[v < 0.5 ? -1.0 : 1.0 for v in u]
        perm = octave_randperm(rng, k)
        v = _urand(rng, k)
        x0 = Float64[levels[searchsortedfirst(grid, w)-1] for w in v]        # the last level of the grid below w
        for row in 1:k+1, col in 1:k
            src = perm[col]
            b = row > src ? 1.0 : 0.0                                        # tril(ones(k+1, k), -1)
            out[(i-1)*(k+1)+row, col] = x0[src] + delta * 0.5 * ((2b - 1) * sgn[src] + 1)
        end
    end
    out
end

"""
`Morris_Measure_Groups` without groups: for every column of `output` an `npar x 3` slice (mean of the absolute elementary effects, their
mean, the standard error of the mean). Points without an output (NaN) leave their effects out.
"""
function _morris_measures(sample::Matrix{Float64}, output::AbstractVecOrMat{Float64}, p)
    out_ = output isa AbstractVector ? reshape(output, :, 1) : output
    k = size(sample, 2)
    delt = p / (2p - 2)
    r = size(sample, 1) ÷ (k + 1)
    ncol = size(out_, 2)
    s_abs, s_mu, count = zeros(k, ncol), zeros(k, ncol), zeros(k, ncol)
    effects = fill(NaN, r, k, ncol)
    for i in 1:r
        r0 = (i - 1) * (k + 1)
        for s in 1:k
            moved = [j for j in 1:k if sample[r0+s+1, j] - sample[r0+s, j] != 0]
            length(moved) == 1 || throw(ModelError("=: nonconformant arguments (op1 is 1x1, op2 is 1x$(length(moved)))"))
            f = moved[1]
            up = sample[r0+s+1, f] - sample[r0+s, f] > 0
            for c in 1:ncol
                effects[i, f, c] = (up ? out_[r0+s+1, c] - out_[r0+s, c] : out_[r0+s, c] - out_[r0+s+1, c]) / delt
            end
        end
        for c in 1:ncol, f in 1:k
            e = effects[i, f, c]
            ok = !isnan(e)
            v = ok ? e : 0.0
            s_abs[f, c] += abs(v); s_mu[f, c] += v; count[f, c] += ok
        end
    end
    absmu, mu = s_abs ./ count, s_mu ./ count
    res = zeros(k, 3, ncol)
    for c in 1:ncol, f in 1:k
        acc = 0.0
        n = count[f, c]
        for i in 1:r
            isnan(effects[i, f, c]) && continue
            d = effects[i, f, c] - mu[f, c]
            acc += d * d / (n * (n - 1))
        end
        res[f, 1, c] = n == 0 ? NaN : absmu[f, c]
        res[f, 2, c] = n == 0 ? NaN : mu[f, c]
        res[f, 3, c] = octave_exact() ? _gpow(acc, 0.5) : sqrt(acc)           # x.^0.5 is pow(), not sqrt()
    end
    res
end

# ---------------------------------------------------------------------------------------------- draws from the truncated priors
_gsa_div(a, b) = b != 0 ? a / b : copysign(Inf, a)
_gsa_gammacdf(x, a, b) = _o_gammainc(max(x, 0.0) / b, a)
_gsa_wblcdf(x, lam, k) = -_mexpm1(-_gpow(max(x, 0.0) / lam, k))

"""
`prior_draw.m`: the priors truncated to `[lb, ub]`; applied to a matrix of uniform numbers (draws x parameters) it gives the draws, through the
inverse distribution functions on the part of the unit interval within the bounds.
"""
function _prior_inverse(p::Prior, lb::AbstractVector, ub::AbstractVector, u::Matrix{Float64})
    out = fill(NaN, size(u))
    for i in eachindex(p.shape)
        sh = p.shape[i]
        p3, p4, p6, p7 = p.p3[i], p.p4[i], p.p6[i], p.p7[i]
        a, b = lb[i], ub[i]
        lc, uc = 0.0, 1.0
        if sh == 1
            lc, uc = _o_betainc((a - p3) / (p4 - p3), p6, p7), _o_betainc((b - p3) / (p4 - p3), p6, p7)
        elseif sh == 2
            lc, uc = _gsa_gammacdf(a - p3, p6, p7), _gsa_gammacdf(b - p3, p6, p7)
        elseif sh == 3
            lc, uc = 0.5 * _merfc(-(a - p6) / p7 / sqrt(2)), 0.5 * _merfc(-(b - p6) / p7 / sqrt(2))
        elseif sh == 4
            lc, uc = _gsa_gammacdf(_gsa_div(1.0, (b - p3) * (b - p3)), p7 / 2, 2 / p6), _gsa_gammacdf(_gsa_div(1.0, (a - p3) * (a - p3)), p7 / 2, 2 / p6)
        elseif sh == 5
            p4, p3 = min(p4, b), max(p3, a)
        elseif sh == 6
            lc, uc = _gsa_gammacdf(_gsa_div(1.0, b - p3), p7 / 2, 2 / p6), _gsa_gammacdf(_gsa_div(1.0, a - p3), p7 / 2, 2 / p6)
        elseif sh == 8
            lc, uc = _gsa_wblcdf(a - p3, p7, p6), _gsa_wblcdf(b - p3, p7, p6)
        end
        r = Float64[v * (uc - lc) + lc for v in view(u, :, i)]
        out[:, i] .= sh == 5 ? r .* (p4 - p3) .+ p3 :
                     sh == 3 ? _o_norminv.(r, p6, p7) :
                     sh == 2 ? _o_gaminv(r, p6, p7) .+ p3 :
                     sh == 1 ? _o_betainv(r, p6, p7) .* (p4 - p3) .+ p3 :
                     sh == 4 ? sqrt.(1.0 ./ _o_gaminv(r, p7 / 2, 2 / p6)) .+ p3 :
                     sh == 6 ? 1.0 ./ _o_gaminv(r, p7 / 2, 2 / p6) .+ p3 :
                     sh == 8 ? _o_wblinv.(r, p7, p6) .+ p3 : fill(NaN, length(r))
    end
    out
end

# ---------------------------------------------------------------------------------------------- small helpers of the m-files
"""
`teff.m`: `[yt, j0, ir, ic] = teff(T, Nsam, istable)`, the entries of the draws `T[:, :, k]` (or `T[:, k]`) that vary over the draws, one
column each, NaN for the draws that are not stable.
"""
function _teff(T::AbstractArray{Float64}, Nsam::Int, istable::AbstractVector{Int})
    nd = size(T, ndims(T))
    nd == 0 && return zeros(Nsam, 0), 0, Float64[], Float64[]
    front = size(T)[1:end-1]
    n = prod(front)
    flat = reshape(T, n, nd)
    varies = Int[]
    for i in 1:n
        lo, hi = Inf, -Inf
        for k in 1:nd
            v = flat[i, k]
            isnan(v) && continue
            lo = min(lo, v); hi = max(hi, v)
        end
        hi - lo > 1e-8 && push!(varies, i)
    end
    yt = fill(NaN, Nsam, length(varies))
    for (j, i) in enumerate(varies), k in 1:nd
        yt[istable[k], j] = flat[i, k]
    end
    idx = CartesianIndices((front[1], ndims(T) == 3 ? front[2] : 1))
    ir = Float64[idx[i][1] for i in varies]
    ic = Float64[idx[i][2] for i in varies]
    yt, length(varies), ir, ic
end

"`standardize_columns.m` for one vector."
function _standardize(x::AbstractArray{Float64})
    ok = Float64[v for v in x if !isnan(v)]
    n = length(ok)
    n == 0 && return fill(NaN, size(x))
    mu = _gsum(ok) / n
    d = ok .- mu
    s = n > 1 ? sqrt(_gsum(d .* d) / (n - 1)) : 0.0
    (x .- mu) ./ s
end

function _gsa_prctile(x::Vector{Float64}, p)
    m = length(x)
    q = vcat(0.0, Float64[100 * (i - 0.5) / m for i in 1:m], 100.0)
    xx = vcat(minimum(x), sort(x), maximum(x))
    k = min(max(searchsortedlast(q, p), 1), m + 1)
    (xx[k+1] - xx[k]) / (q[k+1] - q[k]) * (p - q[k]) + xx[k]
end

"`gsa.boxplot(data, [], '.', [], maxwhisker)`: the x and y coordinates of its lines and points, and the statistics."
function _boxplot_lines(data::Matrix{Float64}, maxwhisker=1.5)
    nc = size(data, 2)
    s, box = zeros(7, nc), zeros(nc)
    col = Float64.(1:nc)
    wx = [col' col'; col' col']
    wy = zeros(2, 2nc)
    o1, o2 = (Float64[], Float64[]), (Float64[], Float64[])
    for i in 1:nc
        c = Float64[v for v in view(data, :, i) if !isnan(v)]
        box[i] = nd = length(c)
        if nd > 1
            s[1, i], s[5, i] = minimum(c), maximum(c)
            s[2, i], s[3, i], s[4, i] = _gsa_prctile(c, 25.0), _gsa_prctile(c, 50.0), _gsa_prctile(c, 75.0)
            est = 1.57 * (s[4, i] - s[2, i]) / sqrt(nd)
            s[6, i], s[7, i] = max(s[3, i] - est, s[2, i]), min(s[3, i] + est, s[4, i])
            iqr = maxwhisker * (s[4, i] - s[2, i])
            q1, q3 = s[2, i], s[4, i]
            wy[1, i], wy[2, i] = minimum(v for v in c if v >= q1 - iqr), q1
            wy[1, nc+i], wy[2, nc+i] = maximum(v for v in c if v <= q3 + iqr), q3
            for v in c
                o = (v < q1 - iqr && v >= q1 - 2iqr) || (v > q3 + iqr && v <= q3 + 2iqr) ? o1 : (v < q1 - 2iqr || v > q3 + 2iqr) ? o2 : nothing
                o === nothing || (push!(o[1], i); push!(o[2], v))
            end
        elseif nd == 1
            s[:, i] .= c[1]
            push!(o1[1], i); push!(o1[2], c[1])
        else
            s[:, i] .= NaN
        end
    end
    keep = findall(>(1), box)
    top = nc > 0 ? maximum(box) : 1.0
    box = box .* 0.23 ./ top
    shape = Float64[-1, -1, -1, 1, 1, 1, 1, 1, -1, -1, -1]
    qx = col' .+ shape .* box'
    qy = s[[3, 7, 4, 4, 7, 3, 6, 2, 2, 6, 3], :]
    mx = col' .+ [-1.0, 1.0] .* box'
    my = s[[3, 3], :]
    k2 = vcat(keep, keep .+ nc)
    wx, wy = wx[:, k2], wy[:, k2]
    fin = filter(!isnan, vec(data))
    lo, hi = isempty(fin) ? (0.0, 0.0) : extrema(fin)
    (s=s, quartile=(qx[:, keep], qy[:, keep]), whisker=(wx, wy), cap=(wx .+ [-0.05, 0.05], wy[[1, 1], :]), median=(mx[:, keep], my[:, keep]),
     outliers=(o1[1], o1[2]), outliers2=(o2[1], o2[2]), xlim=(0.5, nc + 0.5), ylim=(lo - (hi - lo) * 0.05 - eps(), hi + (hi - lo) * 0.05 + eps()))
end

"`cumplot.m`: the coordinates of the empirical distribution function."
function _cumplot_xy(x)
    v = Float64.(vec([x;]))
    n = length(v)
    y = n > 0 ? vcat(Float64.(0:n), Float64(n)) ./ n : [NaN, NaN]
    vcat(-Inf, sort(v), Inf), y
end
