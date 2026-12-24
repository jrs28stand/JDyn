function SparseDynamicG2TT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    SparseDynamicG1TT!(T, y, x, params, steady_state)
@inbounds begin
T[30] = (-1)/(y[60]*y[60])
T[31] = (-((-y[36])*(y[60]+y[60])))/(y[60]*y[60]*y[60]*y[60])
T[32] = get_power_deriv(y[44]*y[18]/y[37],params[8],2)
T[33] = get_power_deriv(T[12],1-params[18],2)
end
    return nothing
end

