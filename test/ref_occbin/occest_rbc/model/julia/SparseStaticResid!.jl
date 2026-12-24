function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 3
    @assert length(residual) == 5
    @assert length(y) == 5
    @assert length(x) == 1
    @assert length(params) == 9
@inbounds begin
residual[1] = params[3]*T[1]*(1-params[2]+T[2])-T[1]-(params[3]*(1-params[2])*y[5]-y[5]);
residual[2] = exp(y[2])+exp(y[4])-(1-params[2])*exp(y[4])-T[3];
    residual[3] = (exp(y[3])) - (exp(y[4])-(1-params[2])*exp(y[4]));
residual[4] = y[5];
    residual[5] = (y[1]) - (y[1]*params[5]+x[1]);
end
    return nothing
end

