function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(residual) == 4
    @assert length(y) == 4
    @assert length(x) == 2
    @assert length(params) == 4
@inbounds begin
    residual[1] = (y[1]) - (y[1]-(y[3]-y[2])+y[4]);
    residual[2] = (y[2]) - (y[2]*params[2]+y[1]*params[3]);
    residual[3] = (y[3]) - (y[2]*params[4]+x[2]);
    residual[4] = (y[4]) - (y[4]*params[1]+x[1]);
end
    return nothing
end

