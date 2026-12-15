function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 4
    @assert length(residual) == 5
    @assert length(y) == 5
    @assert length(x) == 3
    @assert length(params) == 7
@inbounds begin
residual[1] = y[1]+y[2]-params[5]*x[1]*y[2]^params[1]-y[2]*(1-params[3]);
residual[2] = T[1]-T[1]*T[4];
    residual[3] = (y[3]) - (params[7]*y[4]+x[2]);
    residual[4] = (y[4]) - (y[3]*params[7]+y[4]*params[6]+x[3]);
    residual[5] = (y[5]) - (x[1]);
end
    return nothing
end

