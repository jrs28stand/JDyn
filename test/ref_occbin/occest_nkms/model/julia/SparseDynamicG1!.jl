function SparseDynamicG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 26
    @assert length(g1_v) == 53
    @assert length(y) == 48
    @assert length(x) == 3
    @assert length(params) == 26
@inbounds begin
g1_v[1]=params[16]/y[29];
g1_v[2]=(-((-(y[19]*y[29]*params[9]))/(params[9]*y[3]*params[9]*y[3])));
g1_v[3]=(-(T[6]*T[22]));
g1_v[4]=(-params[17]);
g1_v[5]=1;
g1_v[6]=(-1);
g1_v[7]=(-1);
g1_v[8]=(-((-(y[20]*y[27]))/(y[18]*y[18])));
g1_v[9]=(-(y[28]*T[13]));
g1_v[10]=1;
g1_v[11]=(-1);
g1_v[12]=(-(y[29]/(params[9]*y[3])));
g1_v[13]=1;
g1_v[14]=(-(y[27]/y[18]));
g1_v[15]=(-T[1]);
g1_v[16]=(-(T[11]*T[14]));
g1_v[17]=1;
g1_v[18]=(-(T[2]*T[17]*T[18]));
g1_v[19]=1;
g1_v[20]=1;
g1_v[21]=(-1);
g1_v[22]=1;
g1_v[23]=(-(y[20]*(-(params[14]*2*(y[24]-1)/2))));
g1_v[24]=(-(T[2]*T[18]*T[4]*T[19]));
g1_v[25]=params[14]*(y[24]-1)+params[14]*y[24];
g1_v[26]=(-params[10]);
g1_v[27]=1;
g1_v[28]=(-(T[8]/(y[45]*params[10]*y[40])));
g1_v[29]=1;
g1_v[30]=(1-params[26])*(-exp(y[31]));
g1_v[31]=(-(y[20]/y[18]));
g1_v[32]=(-params[3]);
g1_v[33]=1;
g1_v[34]=(-T[7]);
g1_v[35]=(-(T[23]/(y[45]*params[10]*y[40])));
g1_v[36]=(-(T[12]*T[24]));
g1_v[37]=(-(y[19]/(params[9]*y[3])));
g1_v[38]=(-(params[16]*y[1]))/(y[29]*y[29]);
g1_v[39]=1;
g1_v[40]=(-(y[25]*params[1]*y[28]/y[44]/(y[45]*params[10]*y[40])));
g1_v[41]=1;
g1_v[42]=params[26]*(-(params[12]*exp(y[31])))+(1-params[26])*(-(y[26]*exp(y[31])));
g1_v[43]=1;
g1_v[44]=1;
g1_v[45]=(-(T[11]*T[15]));
g1_v[46]=(-((-(T[9]*y[45]*params[10]))/T[20]));
g1_v[47]=(-(T[12]*T[21]));
g1_v[48]=(-(T[25]/(y[45]*params[10]*y[40])));
g1_v[49]=(-(T[12]*T[26]));
g1_v[50]=(-((-(T[9]*params[10]*y[40]))/T[20]));
g1_v[51]=(-params[19]);
g1_v[52]=(-params[21]);
g1_v[53]=(-params[20]);
end
    return nothing
end

