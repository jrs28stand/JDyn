function SparseDynamicG1TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    SparseDynamicResidTT!(T, y, x, params, steady_state)
@inbounds begin
T[13] = params[2]*get_power_deriv(y[18],params[6],1)
T[14] = (-y[36])/(y[20]*y[20])
T[15] = 1/y[20]
T[16] = get_power_deriv(y[21],params[23],1)
T[17] = T[3]*T[16]
T[18] = get_power_deriv(T[5],1-params[18],1)
T[19] = params[11]*get_power_deriv(y[24],params[22],1)
T[20] = y[45]*params[10]*y[40]*y[45]*params[10]*y[40]
T[21] = T[10]*(y[40]-1)+y[40]*T[10]
T[22] = get_power_deriv(y[10],params[18],1)
T[23] = y[25]*y[30]*params[1]*1/y[44]
T[24] = y[40]*(y[40]-1)*params[14]*params[1]*1/y[44]
T[25] = y[25]*y[30]*params[1]*(-y[28])/(y[44]*y[44])
T[26] = y[40]*(y[40]-1)*params[14]*params[1]*(-y[28])/(y[44]*y[44])
end
    return nothing
end

