function SparseDynamicG1TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    SparseDynamicResidTT!(T, y, x, params, steady_state)
@inbounds begin
T[15] = get_power_deriv(y[26],1-params[8],1)
T[16] = params[2]*get_power_deriv(y[26],params[6],1)
T[17] = (-y[52])/(y[28]*y[28])
T[18] = 1/y[28]
T[19] = get_power_deriv(y[29],params[23],1)
T[20] = T[10]*T[19]
T[21] = get_power_deriv(T[12],1-params[18],1)
T[22] = params[11]*get_power_deriv(y[32],params[22],1)
T[23] = y[61]*params[10]*y[56]*y[61]*params[10]*y[56]
T[24] = get_power_deriv(y[10],params[18],1)
T[25] = 1/y[60]
T[26] = (-y[36])/(y[60]*y[60])
T[27] = (-(y[44]*y[18]))/(y[37]*y[37])
T[28] = get_power_deriv(y[44]*y[18]/y[37],params[8],1)
T[29] = y[44]/y[37]
end
    return nothing
end

