function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(residual) == 6
    @assert length(y) == 6
    @assert length(x) == 3
    @assert length(params) == 9
@inbounds begin
    residual[1] = (y[1]) - (y[1]-params[3]*(y[3]-y[2])+y[4]);
    residual[2] = (y[2]) - (y[2]*params[1]+y[1]*params[2]+y[5]);
    residual[3] = (y[3]) - (y[3]*params[4]+(1-params[4])*(y[2]*params[5]+y[1]*params[6])+x[3]);
    residual[4] = (y[4]) - (y[4]*params[7]+x[1]);
    residual[5] = (y[5]) - (y[5]*params[8]+x[2]);
    residual[6] = (y[6]) - (y[1]+params[9]);
end
    return nothing
end

