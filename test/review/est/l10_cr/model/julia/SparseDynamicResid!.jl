function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(residual) == 6
    @assert length(y) == 18
    @assert length(x) == 3
    @assert length(params) == 9
@inbounds begin
    residual[1] = (y[7]) - (y[13]-params[3]*(y[9]-y[14])+y[10]);
    residual[2] = (y[8]) - (y[14]*params[1]+y[7]*params[2]+y[11]);
    residual[3] = (y[9]) - (params[4]*y[3]+(1-params[4])*(y[8]*params[5]+y[7]*params[6])+x[3]);
    residual[4] = (y[10]) - (params[7]*y[4]+x[1]);
    residual[5] = (y[11]) - (params[8]*y[5]+x[2]);
    residual[6] = (y[12]) - (y[7]+params[9]);
end
    return nothing
end

