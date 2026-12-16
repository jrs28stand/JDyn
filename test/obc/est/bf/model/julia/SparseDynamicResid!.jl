function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(residual) == 5
    @assert length(y) == 15
    @assert length(x) == 2
    @assert length(params) == 9
@inbounds begin
    residual[1] = (y[6]) - (params[1]*(1-params[3])*y[11]+params[3]*y[1]-params[8]*y[7]+y[10]);
    residual[2] = (y[10]) - (params[5]*y[5]+x[1]);
    residual[3] = (y[9]) - (y[6]*(1-params[4])*params[2]+params[4]*y[3]);
residual[4] = (y[7]-(y[9]+x[2]))*(1-params[9])+params[9]*(y[7]-(params[6]+x[2]*params[7]));
residual[5] = params[9]*(y[8]-y[9])+(1-params[9])*(y[8]-y[7]);
end
    return nothing
end

