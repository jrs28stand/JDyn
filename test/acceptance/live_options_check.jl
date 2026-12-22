# With JDYN_CHECK_OPTIONS=1 the acceptance worker also compares options_ as the MATLAB lines of a file would read it at its end
# (JDynCore.live_options) with Dynare's final options_ (the reference .mat). The result goes into the reply file (options_diff), not into the verdict:
# "DIFF" is a field a MATLAB line would read wrongly, "MISSING" one whose read is refused.
import MAT
const _LC = JDyn.JDynCore
_lo_norm(x::Real) = fill(Float64(x), 1, 1)
_lo_norm(x::AbstractString) = String(x)
_lo_norm(x::AbstractArray{<:Number}) = isempty(x) ? zeros(0, 0) : ndims(x) == 1 ? reshape(Float64.(real(x)), :, 1) : Float64.(real(x))
_lo_norm(x::_LC.Cell) = Any[_lo_norm(v) for v in vec(x.items)]
_lo_norm(x::AbstractArray) = Any[_lo_norm(v) for v in vec(x)]
_lo_norm(x) = x
function _lo_diff!(out, a, b, p)
    for k in sort(collect(keys(b)))
        q, bv = p * k, b[k]
        haskey(a, k) || (push!(out, "MISSING $q"); continue)
        av = a[k]
        if bv isa AbstractDict
            av isa _LC.MStruct ? _lo_diff!(out, av, bv, q * ".") : push!(out, "KIND $q $(typeof(av))"); continue
        end
        av isa _LC.MStruct && (push!(out, "KIND $q struct"); continue)
        x, y = try; _lo_norm(av), _lo_norm(bv); catch; push!(out, "KIND $q"); continue; end
        (x isa AbstractArray || x isa AbstractString) && (y isa AbstractArray || y isa AbstractString) && isempty(x) && isempty(y) && continue
        isequal(x, y) || push!(out, "DIFF $q jdyn=$(first(repr(x), 60)) dynare=$(first(repr(y), 60))")
    end
    out
end
function options_diff(ws, id)
    f = joinpath(ENV["PYDYN_ACCEPT_REF"], id * ".mat")
    isfile(f) || return String[]
    r = MAT.matopen(io -> MAT.haskey(io, "options_") ? read(io, "options_") : nothing, f)
    r isa AbstractDict ? _lo_diff!(String[], _LC.live_options(ws), r, "") : String[]
end
