function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 7
    @assert length(residual) == 16
    @assert length(y) == 16
    @assert length(x) == 3
    @assert length(params) == 26
@inbounds begin
    residual[1] = (y[4]) - (y[2]);
    residual[2] = (y[6]) - (y[4]*y[11]/y[2]);
    residual[3] = (y[3]) - (y[4]*T[1]);
    residual[4] = (y[1]) - (y[3]);
    residual[5] = (y[6]) - (y[7]);
    residual[6] = (y[5]) - (y[3]*y[13]/(y[3]*params[9]));
    residual[7] = (y[10]) - (T[2]*T[6]);
residual[8] = y[9]-y[10]*exp(y[15]);
    residual[9] = (y[12]) - (y[1]-y[1]*params[16]/y[13]);
    residual[10] = (y[7]) - (y[12]*T[7]);
    residual[11] = (1) - (y[9]*params[1]*y[14]/(y[8]*y[13]*params[10]));
    residual[12] = (y[8]*params[14]*(y[8]-1)) - (1-params[3]+y[11]*params[3]+y[8]*(y[8]-1)*params[14]*params[1]);
    residual[13] = (y[13]) - (params[9]+params[19]*x[1]);
    residual[14] = (y[14]) - ((1-params[17])*params[13]+y[14]*params[17]+params[20]*x[3]);
    residual[15] = (y[15]) - (params[21]*x[2]);
    residual[16] = (y[16]) - (y[8]*params[10]);
end
    return nothing
end

