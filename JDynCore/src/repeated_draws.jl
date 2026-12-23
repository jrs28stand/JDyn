# Repeated draws behind a kernel density (bug `kernel-density-repeated-draws-tolerance`): the correction of mh_optimal_bandwidth.m for
# the repeated draws of a Metropolis-Hastings chain, counted on the parameter draws behind the values instead of on the values.

"""
    RepeatedDraws(theta; replicate=false)
    RepeatedDraws(n; replicate=false)       # n draws, all distinct

The groups of identical rows (by value, in any order) of the parameter draws `theta` (draws x parameters) behind a set of densities:
`sumsq = sum_g k_g^2` over the groups, so the corrected correction of the bandwidth is `sumsq / n`. `replicate` is
`replicate_dynare_bugs`: Dynare's rule on the sorted values then applies where the two rules differ.
"""
struct RepeatedDraws
    n::Int
    sumsq::Int
    replicate::Bool
end
RepeatedDraws(n::Integer; replicate::Bool=false) = RepeatedDraws(Int(n), Int(n), replicate)
function RepeatedDraws(theta::AbstractMatrix; replicate::Bool=false)
    n = size(theta, 1)
    n == 0 && return RepeatedDraws(0, 0, replicate)
    p = sortperm(1:n; lt=(a, b) -> begin
        for j in axes(theta, 2)
            x, y = theta[a, j], theta[b, j]
            x < y && return true
            x > y && return false
        end
        false
    end)
    same(a, b) = all(j -> theta[a, j] == theta[b, j], axes(theta, 2))
    sumsq, k = 0, 1
    for t in 2:n
        if same(p[t-1], p[t])
            k += 1
        else
            sumsq += k * k; k = 1
        end
    end
    RepeatedDraws(n, sumsq + k * k, replicate)
end

"""
The correction of `mh_optimal_bandwidth.m` for the sorted series `xx`: Dynare's count of the values within `2*eps` of one another
when `repeats === nothing`; with `repeats` the count of the identical parameter draws behind the series, and where the two differ
the bug is reported and `replicate` decides which one applies.
"""
function _repeated_draws_correction(xx::AbstractVector, repeats::Union{Nothing,RepeatedDraws})
    n = length(xx)
    c = 0                                                    # correction_for_repeated_draws, times n
    for i in 1:n
        j = i
        while j <= n && xx[j] - xx[i] < 2 * eps()
            j += 1
        end
        c += 2 * (j - i) - 1
    end
    repeats === nothing && return c / n
    repeats.n == n || throw(ArgumentError("repeated draws: the groups cover $(repeats.n) draws, the series has $n"))
    c == repeats.sumsq && return c / n
    dynare_bug("kernel-density-repeated-draws-tolerance", repeats.replicate) ? c / n : repeats.sumsq / n
end

"options_.estimation.moments_posterior_density: the grid, the kernel and the bandwidth rule of a kernel density (`_posterior_density`, src/results_estimation.jl)."
struct DensityOptions
    gridpoints::Int
    kernel::String
    bandwidth::Int
end
_ngrid(g::Int) = g
_ngrid(g::DensityOptions) = g.gridpoints
