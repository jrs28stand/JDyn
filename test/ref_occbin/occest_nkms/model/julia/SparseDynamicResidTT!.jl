function SparseDynamicResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
@inbounds begin
T[1] = 1-params[14]*(y[24]-1)^2/2
T[2] = y[10]^params[18]
T[3] = params[11]*y[24]^params[22]
T[4] = y[21]^params[23]
T[5] = T[3]*T[4]
T[6] = T[5]^(1-params[18])
T[7] = params[2]*y[18]^params[6]
T[8] = params[1]*y[28]/y[44]*y[30]
T[9] = y[25]*T[8]
T[10] = y[28]/y[44]*params[14]*params[1]
T[11] = y[40]*T[10]*(y[40]-1)
T[12] = y[36]/y[20]
end
    return nothing
end

