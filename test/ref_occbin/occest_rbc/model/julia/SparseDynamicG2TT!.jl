function SparseDynamicG2TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    SparseDynamicG1TT!(T, y, x, params, steady_state)
@inbounds begin
T[29] = (-(T[13]+exp(y[7])*exp(y[7])*get_power_deriv(exp(y[7]),(-params[4]),2)))
T[30] = params[3]*(T[15]+exp(y[12])*exp(y[12])*get_power_deriv(exp(y[12]),(-params[4]),2))
T[31] = ((-(exp(y[9])*exp(y[4])))*T[17]-(-(exp(y[9])*exp(y[4])))*(T[17]+T[17]))/(T[17]*T[17])
T[32] = params[1]*exp(y[11])*(T[24]+exp(y[9])*exp(y[9])*get_power_deriv(exp(y[9]),params[1]-1,2))
T[33] = exp(y[6])*(T[20]+exp(y[4])*exp(y[4])*get_power_deriv(exp(y[4]),params[1],2))
end
    return nothing
end

