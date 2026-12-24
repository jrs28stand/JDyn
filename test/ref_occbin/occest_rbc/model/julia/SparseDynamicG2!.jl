function SparseDynamicG2!(T::Vector{<: Real}, g2_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 33
    @assert length(g2_v) == 23
    @assert length(y) == 15
    @assert length(x) == 1
    @assert length(params) == 9
@inbounds begin
g2_v[1]=params[8]*T[5]*T[9]+(1-params[8])*T[5]*T[9];
g2_v[2]=params[8]*T[9]*T[16]+(1-params[8])*T[9]*T[16];
g2_v[3]=(1-params[8])*T[5]*T[25]+params[8]*T[5]*T[25];
g2_v[4]=params[8]*T[4]*T[29]+(1-params[8])*T[29];
g2_v[5]=params[8]*T[14]*T[19];
g2_v[6]=params[8]*T[14]*2*params[7]*T[2]/exp(y[4]);
g2_v[7]=params[8]*T[10]*T[30]+(1-params[8])*(1-params[2]+T[9])*T[30];
g2_v[8]=params[8]*T[16]*T[26]+(1-params[8])*T[16]*T[25];
g2_v[9]=params[8]*T[16]*T[28];
g2_v[10]=params[8]*(-T[1])*(T[17]*(exp(y[4])*2*params[7]*T[18]+exp(y[4])*2*params[7]*T[31]-(exp(y[4])*2*params[7]*T[18]+exp(y[4])*2*params[7]*T[3]))-(exp(y[4])*2*params[7]*T[18]-exp(y[4])*2*params[7]*T[3])*(T[17]+T[17]))/(T[17]*T[17]);
g2_v[11]=params[8]*(-T[1])*(exp(y[4])*2*params[7]*T[18]-exp(y[4])*2*params[7]*T[2])/T[17];
g2_v[12]=params[8]*((-T[1])*2*params[7]*T[2]/exp(y[4])+T[5]*(T[32]-(T[22]*T[23]+T[8]*2*params[7]*((-(exp(y[9])*exp(y[14])))*exp(y[9])*exp(y[9])-(-(exp(y[9])*exp(y[14])))*(exp(y[9])*exp(y[9])+exp(y[9])*exp(y[9])))/(exp(y[9])*exp(y[9])*exp(y[9])*exp(y[9]))+T[22]*T[23]+T[6]*(T[7]*T[7]*(-((-exp(y[14]))*(exp(y[9])*2*exp(y[9])+exp(y[9])*2*exp(y[9]))))-(-((-exp(y[14]))*exp(y[9])*2*exp(y[9])))*(T[7]*exp(y[9])*2*exp(y[9])+T[7]*exp(y[9])*2*exp(y[9])))/(T[7]*T[7]*T[7]*T[7]))))+(1-params[8])*T[5]*T[32];
g2_v[13]=params[8]*T[5]*(-(T[8]*T[22]+T[8]*T[22]+T[6]*T[23]+T[23]*2*params[7]*exp(y[14])/exp(y[9])));
g2_v[14]=params[8]*T[5]*(-(T[6]*T[8]+T[27]+T[27]+T[27]));
g2_v[15]=params[8]*(-T[11])+(1-params[8])*(-T[11]);
g2_v[16]=params[8]*(-T[21])+(1-params[8])*(-T[21]);
g2_v[17]=exp(y[7])*params[8]+exp(y[7])*(1-params[8]);
g2_v[18]=params[8]*(params[7]*(2*T[3]*T[31]+T[18]*2*T[18])-exp(y[4])*(1-params[2])-T[33])+(1-params[8])*((-(exp(y[4])*(1-params[2])))-T[33]);
g2_v[19]=params[8]*params[7]*(T[18]*2*T[3]+T[18]*2*T[2]);
g2_v[20]=exp(y[9])*(1-params[8])+params[8]*(exp(y[9])+params[7]*(T[2]*2*T[3]+T[2]*2*T[2]));
g2_v[21]=exp(y[8]);
g2_v[22]=exp(y[4])*(1-params[2]);
g2_v[23]=(-exp(y[9]));
end
    return nothing
end

