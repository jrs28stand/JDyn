function SparseStaticG1TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    SparseStaticResidTT!(T, y, x, params)
@inbounds begin
T[14] = get_power_deriv(T[11],1-params[18],1)
T[15] = get_power_deriv(y[20]*y[18]/y[13],params[8],1)
end
    return nothing
end

