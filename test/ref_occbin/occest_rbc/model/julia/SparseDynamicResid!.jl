function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 12
    @assert length(residual) == 5
    @assert length(y) == 15
    @assert length(x) == 1
    @assert length(params) == 9
@inbounds begin
residual[1] = ((-T[1])*T[4]+T[5]*T[10]-(params[3]*(1-params[2])*y[15]-y[10]))*params[8]+(T[5]*(1-params[2]+T[9])-T[1]-(params[3]*(1-params[2])*y[15]-y[10]))*(1-params[8]);
residual[2] = params[8]*(exp(y[7])+exp(y[9])-exp(y[4])*(1-params[2])+params[7]*T[3]^2-T[11])+(1-params[8])*(exp(y[7])+exp(y[9])-exp(y[4])*(1-params[2])-T[11]);
    residual[3] = (exp(y[8])) - (exp(y[9])-exp(y[4])*(1-params[2]));
residual[4] = y[10]*(1-params[9])+params[8]*T[12]+(1-params[8])*T[12];
    residual[5] = (y[6]) - (params[5]*y[1]+x[1]);
end
    return nothing
end

