function SparseDynamicResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
@inbounds begin
T[1] = y[2]^params[1]
T[2] = (1+params[4])^(-1)
T[3] = y[7]^(params[1]-1)
T[4] = y[11]^(-params[2])
T[5] = T[2]*(1+T[3]*params[5]*params[1]*y[15]-params[3])
end
    return nothing
end

