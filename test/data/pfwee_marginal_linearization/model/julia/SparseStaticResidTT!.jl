function SparseStaticResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
@inbounds begin
T[1] = params[2]*exp(y[3])*y[2]^(params[2]-1)
T[2] = 1+T[1]-params[3]
T[3] = exp(y[3])*y[2]^params[2]
end
    return nothing
end

