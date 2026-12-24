function SparseStaticResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
@inbounds begin
T[1] = 1-params[24]*(y[22]-1)^2/2
T[2] = y[22]^2
T[3] = y[24]*params[1]*params[24]*params[9]*T[2]
T[4] = (y[22]-1)*T[3]
T[5] = (y[20]*y[18]/y[13])^params[8]
T[6] = y[2]^(1-params[8])
T[7] = 1-params[14]*(y[8]-1)^2/2-params[15]*(y[21]-1)^2/2
T[8] = y[10]^params[18]
T[9] = params[11]*y[8]^params[22]
T[10] = y[5]^params[23]
T[11] = T[9]*T[10]
T[12] = T[11]^(1-params[18])
T[13] = params[2]*y[2]^params[6]
end
    return nothing
end

