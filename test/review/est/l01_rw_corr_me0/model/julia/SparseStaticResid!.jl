function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(residual) == 9
    @assert length(y) == 9
    @assert length(x) == 5
    @assert length(params) == 9
@inbounds begin
    residual[1] = (y[1]) - (y[1]-params[3]*(y[3]-y[2])+y[4]);
    residual[2] = (y[2]) - (y[2]*params[1]+y[1]*params[2]+y[5]);
    residual[3] = (y[3]) - (y[3]*params[4]+(1-params[4])*(y[2]*params[5]+y[1]*params[6])+x[3]);
    residual[4] = (y[4]) - (y[4]*params[7]+x[1]);
    residual[5] = (y[5]) - (y[5]*params[8]+x[2]);
    residual[6] = (y[7]) - (y[7]+x[4]);
    residual[7] = (y[6]) - (y[7]+y[1]+params[9]);
    residual[8] = (y[9]) - (x[5]);
    residual[9] = (y[8]) - (y[9]+y[4]*0.2+y[7]*0.1);
end
    return nothing
end

