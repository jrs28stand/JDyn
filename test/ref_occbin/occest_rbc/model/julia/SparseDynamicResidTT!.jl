function SparseDynamicResidTT!(T::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
@inbounds begin
T[1] = exp(y[7])^(-params[4])
T[2] = exp(y[9])/exp(y[4])
T[3] = T[2]-1
T[4] = 1+2*params[7]*T[3]/exp(y[4])
T[5] = params[3]*exp(y[12])^(-params[4])
T[6] = 2*params[7]*(exp(y[14])/exp(y[9])-1)
T[7] = exp(y[9])^2
T[8] = (-exp(y[14]))/T[7]
T[9] = params[1]*exp(y[11])*exp(y[9])^(params[1]-1)
T[10] = 1-params[2]-T[6]*T[8]+T[9]
T[11] = exp(y[6])*exp(y[4])^params[1]
T[12] = params[9]*(y[8]-log(params[6]*params[2]*((1/params[3]-1+params[2])/params[1])^(1/(params[1]-1))))
end
    return nothing
end

