function SparseStaticG1TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    SparseStaticResidTT!(T, y, x, params)
@inbounds begin
T[4] = exp(y[2])*get_power_deriv(exp(y[2]),(-params[4]),1)
end
    return nothing
end

