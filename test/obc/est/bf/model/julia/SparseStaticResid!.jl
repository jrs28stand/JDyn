function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(residual) == 5
    @assert length(y) == 5
    @assert length(x) == 2
    @assert length(params) == 9
@inbounds begin
    residual[1] = (y[1]) - (y[1]*params[1]*(1-params[3])+y[1]*params[3]-params[8]*y[2]+y[5]);
    residual[2] = (y[5]) - (y[5]*params[5]+x[1]);
    residual[3] = (y[4]) - (y[1]*(1-params[4])*params[2]+params[4]*y[3]);
residual[4] = y[2]-(y[4]+x[2]);
residual[5] = y[3]-y[2];
end
    return nothing
end

