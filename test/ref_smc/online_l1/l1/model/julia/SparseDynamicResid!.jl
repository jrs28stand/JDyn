function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(residual) == 4
    @assert length(y) == 12
    @assert length(x) == 2
    @assert length(params) == 4
@inbounds begin
    residual[1] = (y[5]) - (y[9]-(y[7]-y[10])+y[8]);
    residual[2] = (y[6]) - (y[10]*params[2]+y[5]*params[3]);
    residual[3] = (y[7]) - (y[6]*params[4]+x[2]);
    residual[4] = (y[8]) - (params[1]*y[4]+x[1]);
end
    return nothing
end

