function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 14
    @assert length(residual) == 24
    @assert length(y) == 72
    @assert length(x) == 3
    @assert length(params) == 26
@inbounds begin
    residual[1] = (y[47]) - ((steady_state[23])*exp(params[25]*(y[44]-1)));
    residual[2] = (y[43]) - ((steady_state[23])*(exp(params[25]*(y[44]-1))-1)/params[25]);
    residual[3] = (y[47]) - (y[35]*params[8]*y[37]*y[28]/(y[44]*y[18]));
    residual[4] = (y[48]) - (params[1]*T[1]*(y[71]*y[68]-y[67]+(1-params[7])*y[72])/y[61]);
    residual[5] = (1) - (y[48]*(T[2]-y[46]*params[24]*(y[46]-1))+T[1]*y[72]*params[1]*params[24]*params[9]*T[3]*(y[70]-1)/y[61]);
    residual[6] = (y[45]*params[15]*(y[45]-1)) - (((1-params[4])*y[30]+params[4]*y[31])*y[26]/y[28]+y[69]*T[1]*params[1]*params[15]*(y[69]-1)*T[4]);
    residual[7] = (y[45]) - (y[30]*y[37]*y[32]/(params[9]*y[6]));
    residual[8] = (y[42]) - ((1-params[7])*T[5]+T[2]*y[41]);
    residual[9] = (y[46]) - (y[37]*y[41]/(params[9]*y[17]));
    residual[10] = (y[28]) - (T[6]*T[7]);
    residual[11] = (y[30]) - (y[28]*y[35]*(1-params[8])/y[26]);
    residual[12] = (y[27]) - (y[28]*T[8]-y[43]*y[18]/y[37]);
    residual[13] = (y[41]) - (y[27]-y[25]);
    residual[14] = (y[29]) - (y[37]*y[27]/(params[9]*y[3]));
    residual[15] = (y[34]) - (T[9]*T[13]);
residual[16] = (y[33]-params[12]*exp(y[39]))*params[26]+(y[33]-y[34]*exp(y[39]))*(1-params[26]);
    residual[17] = (y[36]) - (y[25]-params[16]*y[1]/y[37]);
    residual[18] = (y[31]) - (y[36]*T[14]);
    residual[19] = (1) - (y[33]*params[1]*T[1]*y[38]/(y[61]*params[10]*y[56]));
    residual[20] = (y[32]*params[14]*(y[32]-1)) - (1-params[3]+y[35]*params[3]+T[4]*y[56]*T[1]*params[1]*params[14]*(y[56]-1));
    residual[21] = (y[37]) - (params[9]+params[19]*x[1]);
    residual[22] = (y[38]) - ((1-params[17])*params[13]+params[17]*y[14]+params[20]*x[3]);
    residual[23] = (y[39]) - (params[21]*x[2]);
    residual[24] = (y[40]) - (y[32]*params[10]);
end
    return nothing
end

