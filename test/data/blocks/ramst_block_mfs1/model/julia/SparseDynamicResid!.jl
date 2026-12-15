function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 5
    @assert length(residual) == 5
    @assert length(y) == 15
    @assert length(x) == 3
    @assert length(params) == 7
@inbounds begin
residual[1] = y[6]+y[7]-params[5]*x[1]*T[1]-y[2]*(1-params[3]);
residual[2] = y[6]^(-params[2])-T[4]*T[5];
    residual[3] = (y[8]) - (params[7]*y[9]+x[2]);
    residual[4] = (y[9]) - (y[8]*params[7]+params[6]*y[4]+x[3]);
    residual[5] = (y[10]) - (x[1]);
end
    return nothing
end

