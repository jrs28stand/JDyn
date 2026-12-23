function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(residual) == 9
    @assert length(y) == 27
    @assert length(x) == 5
    @assert length(params) == 9
@inbounds begin
    residual[1] = (y[10]) - (y[19]-params[3]*(y[12]-y[20])+y[13]);
    residual[2] = (y[11]) - (y[20]*params[1]+y[10]*params[2]+y[14]);
    residual[3] = (y[12]) - (params[4]*y[3]+(1-params[4])*(y[11]*params[5]+y[10]*params[6])+x[3]);
    residual[4] = (y[13]) - (params[7]*y[4]+x[1]);
    residual[5] = (y[14]) - (params[8]*y[5]+x[2]);
    residual[6] = (y[16]) - (y[7]+x[4]);
    residual[7] = (y[15]) - (y[16]+y[10]+params[9]);
    residual[8] = (y[18]) - (x[5]);
    residual[9] = (y[17]) - (y[9]+y[13]*0.2+y[7]*0.1);
end
    return nothing
end

