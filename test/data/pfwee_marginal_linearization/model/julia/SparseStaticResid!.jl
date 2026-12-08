function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 3
    @assert length(residual) == 3
    @assert length(y) == 3
    @assert length(x) == 1
    @assert length(params) == 4
@inbounds begin
    residual[1] = (1/y[1]) - (params[1]/y[1]*T[2]);
    residual[2] = (y[2]) - (T[3]+y[2]*(1-params[3])-y[1]);
    residual[3] = (y[3]) - (y[3]*params[4]+x[1]);
end
    return nothing
end

