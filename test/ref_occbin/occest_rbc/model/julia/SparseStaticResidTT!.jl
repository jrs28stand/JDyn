function SparseStaticResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
@inbounds begin
T[1] = exp(y[2])^(-params[4])
T[2] = params[1]*exp(y[1])*exp(y[4])^(params[1]-1)
T[3] = exp(y[1])*exp(y[4])^params[1]
end
    return nothing
end

