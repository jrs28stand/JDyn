function SparseStaticResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 13
    @assert length(residual) == 24
    @assert length(y) == 24
    @assert length(x) == 3
    @assert length(params) == 26
@inbounds begin
    residual[1] = (y[23]) - ((y[23])*exp(params[25]*(y[20]-1)));
    residual[2] = (y[19]) - ((y[23])*(exp(params[25]*(y[20]-1))-1)/params[25]);
    residual[3] = (y[23]) - (y[11]*params[8]*y[13]*y[4]/(y[20]*y[18]));
    residual[4] = (y[24]) - (params[1]*(y[23]*y[20]-y[19]+y[24]*(1-params[7]))/y[13]);
    residual[5] = (1) - (y[24]*(T[1]-y[22]*params[24]*(y[22]-1))+T[4]/y[13]);
    residual[6] = (y[21]*params[15]*(y[21]-1)) - (((1-params[4])*y[6]+params[4]*y[7])*y[2]/y[4]+y[21]*(y[21]-1)*params[1]*params[15]);
    residual[7] = (y[21]) - (y[6]*y[13]*y[8]/(params[9]*y[6]));
    residual[8] = (y[18]) - ((1-params[7])*y[18]/y[13]+T[1]*y[17]);
    residual[9] = (y[22]) - (y[13]*y[17]/(params[9]*y[17]));
    residual[10] = (y[4]) - (T[5]*T[6]);
    residual[11] = (y[6]) - (y[4]*y[11]*(1-params[8])/y[2]);
    residual[12] = (y[3]) - (y[4]*T[7]-y[19]*y[18]/y[13]);
    residual[13] = (y[17]) - (y[3]-y[1]);
    residual[14] = (y[5]) - (y[13]*y[3]/(params[9]*y[3]));
    residual[15] = (y[10]) - (T[8]*T[12]);
residual[16] = y[9]-y[10]*exp(y[15]);
    residual[17] = (y[12]) - (y[1]-y[1]*params[16]/y[13]);
    residual[18] = (y[7]) - (y[12]*T[13]);
    residual[19] = (1) - (y[9]*params[1]*y[14]/(y[8]*y[13]*params[10]));
    residual[20] = (y[8]*params[14]*(y[8]-1)) - (1-params[3]+y[11]*params[3]+y[8]*(y[8]-1)*params[1]*params[14]);
    residual[21] = (y[13]) - (params[9]+params[19]*x[1]);
    residual[22] = (y[14]) - ((1-params[17])*params[13]+y[14]*params[17]+params[20]*x[3]);
    residual[23] = (y[15]) - (params[21]*x[2]);
    residual[24] = (y[16]) - (y[8]*params[10]);
end
    return nothing
end

