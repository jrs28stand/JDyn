function SparseStaticResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
@inbounds begin
T[1] = 1-params[14]*(y[8]-1)^2/2
T[2] = y[10]^params[18]
T[3] = params[11]*y[8]^params[22]
T[4] = y[5]^params[23]
T[5] = T[3]*T[4]
T[6] = T[5]^(1-params[18])
T[7] = params[2]*y[2]^params[6]
end
    return nothing
end

