function SparseDynamicG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 28
    @assert length(g1_v) == 20
    @assert length(y) == 15
    @assert length(x) == 1
    @assert length(params) == 9
@inbounds begin
g1_v[1]=(-params[5]);
g1_v[2]=params[8]*(-T[1])*T[19];
g1_v[3]=params[8]*(params[7]*T[18]*2*T[3]-exp(y[4])*(1-params[2])-T[21])+(1-params[8])*((-(exp(y[4])*(1-params[2])))-T[21]);
g1_v[4]=exp(y[4])*(1-params[2]);
g1_v[5]=params[8]*(-T[11])+(1-params[8])*(-T[11]);
g1_v[6]=1;
g1_v[7]=params[8]*T[4]*T[14]+(1-params[8])*T[14];
g1_v[8]=exp(y[7])*params[8]+exp(y[7])*(1-params[8]);
g1_v[9]=exp(y[8]);
g1_v[10]=params[8]*params[9]+(1-params[8])*params[9];
g1_v[11]=params[8]*((-T[1])*2*params[7]*T[2]/exp(y[4])+T[5]*T[26])+(1-params[8])*T[5]*T[25];
g1_v[12]=params[8]*(exp(y[9])+params[7]*T[2]*2*T[3])+exp(y[9])*(1-params[8]);
g1_v[13]=(-exp(y[9]));
g1_v[14]=1;
g1_v[15]=1-params[9];
g1_v[16]=params[8]*T[5]*T[9]+(1-params[8])*T[5]*T[9];
g1_v[17]=params[8]*T[10]*T[16]+(1-params[8])*(1-params[2]+T[9])*T[16];
g1_v[18]=params[8]*T[5]*T[28];
g1_v[19]=params[8]*(-(params[3]*(1-params[2])))+(1-params[8])*(-(params[3]*(1-params[2])));
g1_v[20]=(-1);
end
    return nothing
end

