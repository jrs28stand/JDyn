function SparseDynamicG1TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    SparseDynamicResidTT!(T, y, x, params, steady_state)
@inbounds begin
T[13] = exp(y[7])*get_power_deriv(exp(y[7]),(-params[4]),1)
T[14] = (-T[13])
T[15] = exp(y[12])*get_power_deriv(exp(y[12]),(-params[4]),1)
T[16] = params[3]*T[15]
T[17] = exp(y[4])*exp(y[4])
T[18] = (-(exp(y[9])*exp(y[4])))/T[17]
T[19] = (exp(y[4])*2*params[7]*T[18]-exp(y[4])*2*params[7]*T[3])/T[17]
T[20] = exp(y[4])*get_power_deriv(exp(y[4]),params[1],1)
T[21] = exp(y[6])*T[20]
T[22] = 2*params[7]*(-(exp(y[9])*exp(y[14])))/(exp(y[9])*exp(y[9]))
T[23] = (-((-exp(y[14]))*exp(y[9])*2*exp(y[9])))/(T[7]*T[7])
T[24] = exp(y[9])*get_power_deriv(exp(y[9]),params[1]-1,1)
T[25] = params[1]*exp(y[11])*T[24]
T[26] = T[25]-(T[8]*T[22]+T[6]*T[23])
T[27] = T[8]*2*params[7]*exp(y[14])/exp(y[9])
T[28] = (-(T[6]*T[8]+T[27]))
end
    return nothing
end

