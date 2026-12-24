function SparseDynamicResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
@inbounds begin
T[1] = y[36]/y[60]
T[2] = 1-params[24]*(y[46]-1)^2/2
T[3] = y[70]^2
T[4] = y[52]/y[28]
T[5] = y[18]/y[37]
T[6] = (y[44]*y[18]/y[37])^params[8]
T[7] = y[26]^(1-params[8])
T[8] = 1-params[14]*(y[32]-1)^2/2-params[15]*(y[45]-1)^2/2
T[9] = y[10]^params[18]
T[10] = params[11]*y[32]^params[22]
T[11] = y[29]^params[23]
T[12] = T[10]*T[11]
T[13] = T[12]^(1-params[18])
T[14] = params[2]*y[26]^params[6]
end
    return nothing
end

