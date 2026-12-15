function SparseDynamicG1TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    SparseDynamicResidTT!(T, y, x, params, steady_state)
@inbounds begin
T[6] = get_power_deriv(y[11],(-params[2]),1)
T[7] = get_power_deriv(y[2],params[1],1)
T[8] = get_power_deriv(y[7],params[1]-1,1)
T[9] = T[2]*params[5]*params[1]*y[15]*T[8]
end
    return nothing
end

