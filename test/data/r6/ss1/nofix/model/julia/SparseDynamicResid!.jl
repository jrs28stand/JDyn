function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(residual) == 2
    @assert length(y) == 6
    @assert length(x) == 1
    @assert length(params) == 1
@inbounds begin
    residual[1] = (y[3]) - (0.9*y[6]+x[1]);
    residual[2] = (y[4]) - (y[3]^2+params[1]);
end
    return nothing
end

