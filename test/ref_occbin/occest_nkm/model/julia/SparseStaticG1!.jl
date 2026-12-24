function SparseStaticG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 15
    @assert length(g1_v) == 80
    @assert length(y) == 24
    @assert length(x) == 3
    @assert length(params) == 26
@inbounds begin
g1_v[1]=1;
g1_v[2]=(-(1-params[16]/y[13]));
g1_v[3]=(-(((1-params[4])*y[6]+params[4]*y[7])/y[4]));
g1_v[4]=(-(T[5]*get_power_deriv(y[2],1-params[8],1)));
g1_v[5]=(-((-(y[4]*y[11]*(1-params[8])))/(y[2]*y[2])));
g1_v[6]=(-(y[12]*params[2]*get_power_deriv(y[2],params[6],1)));
g1_v[7]=1;
g1_v[8]=(-1);
g1_v[9]=(-((y[13]*params[9]*y[3]-params[9]*y[13]*y[3])/(params[9]*y[3]*params[9]*y[3])));
g1_v[10]=(-(y[11]*params[8]*y[13]/(y[20]*y[18])));
g1_v[11]=(-((-(((1-params[4])*y[6]+params[4]*y[7])*y[2]))/(y[4]*y[4])));
g1_v[12]=1;
g1_v[13]=(-(y[11]*(1-params[8])/y[2]));
g1_v[14]=(-T[7]);
g1_v[15]=1;
g1_v[16]=(-(T[8]*T[9]*get_power_deriv(y[5],params[23],1)*T[14]));
g1_v[17]=(-((1-params[4])*y[2]/y[4]));
g1_v[18]=(-((y[13]*y[8]*params[9]*y[6]-params[9]*y[6]*y[13]*y[8])/(params[9]*y[6]*params[9]*y[6])));
g1_v[19]=1;
g1_v[20]=(-(params[4]*y[2]/y[4]));
g1_v[21]=1;
g1_v[22]=(-(y[13]*y[6]/(params[9]*y[6])));
g1_v[23]=(-(y[4]*(-(params[14]*2*(y[8]-1)/2))));
g1_v[24]=(-(T[8]*T[14]*T[10]*params[11]*get_power_deriv(y[8],params[22],1)));
g1_v[25]=(-((-(y[9]*params[1]*y[14]*y[13]*params[10]))/(y[8]*y[13]*params[10]*y[8]*y[13]*params[10])));
g1_v[26]=params[14]*(y[8]-1)+y[8]*params[14]-((y[8]-1)*params[1]*params[14]+y[8]*params[1]*params[14]);
g1_v[27]=(-params[10]);
g1_v[28]=1;
g1_v[29]=(-(params[1]*y[14]/(y[8]*y[13]*params[10])));
g1_v[30]=1-T[12]*get_power_deriv(y[10],params[18],1);
g1_v[31]=(-exp(y[15]));
g1_v[32]=(-(y[4]*params[8]*y[13]/(y[20]*y[18])));
g1_v[33]=(-(y[4]*(1-params[8])/y[2]));
g1_v[34]=(-params[3]);
g1_v[35]=1;
g1_v[36]=(-T[13]);
g1_v[37]=(-(y[11]*params[8]*y[4]/(y[20]*y[18])));
g1_v[38]=(-((-(params[1]*(y[23]*y[20]-y[19]+y[24]*(1-params[7]))))/(y[13]*y[13])));
g1_v[39]=(-((-T[4])/(y[13]*y[13])));
g1_v[40]=(-(y[6]*y[8]/(params[9]*y[6])));
g1_v[41]=(-((1-params[7])*(-y[18])/(y[13]*y[13])));
g1_v[42]=(-(y[17]/(params[9]*y[17])));
g1_v[43]=(-(T[6]*(-(y[20]*y[18]))/(y[13]*y[13])*T[15]));
g1_v[44]=(-(y[19]*y[18]))/(y[13]*y[13]);
g1_v[45]=(-(y[3]/(params[9]*y[3])));
g1_v[46]=(-(y[1]*params[16]))/(y[13]*y[13]);
g1_v[47]=(-((-(y[9]*params[1]*y[14]*y[8]*params[10]))/(y[8]*y[13]*params[10]*y[8]*y[13]*params[10])));
g1_v[48]=1;
g1_v[49]=(-(params[1]*y[9]/(y[8]*y[13]*params[10])));
g1_v[50]=1-params[17];
g1_v[51]=(-(y[10]*exp(y[15])));
g1_v[52]=1;
g1_v[53]=1;
g1_v[54]=(-T[1]);
g1_v[55]=(-((y[13]*params[9]*y[17]-params[9]*y[13]*y[17])/(params[9]*y[17]*params[9]*y[17])));
g1_v[56]=1;
g1_v[57]=(-((-(y[20]*y[11]*params[8]*y[13]*y[4]))/(y[20]*y[18]*y[20]*y[18])));
g1_v[58]=1-(1-params[7])*1/y[13];
g1_v[59]=(-(T[6]*T[15]*y[20]/y[13]));
g1_v[60]=y[19]/y[13];
g1_v[61]=1;
g1_v[62]=(-((-params[1])/y[13]));
g1_v[63]=y[18]/y[13];
g1_v[64]=(-((y[23])*params[25]*exp(params[25]*(y[20]-1))));
g1_v[65]=(-((y[23])*params[25]*exp(params[25]*(y[20]-1))/params[25]));
g1_v[66]=(-((-(y[11]*params[8]*y[13]*y[4]*y[18]))/(y[20]*y[18]*y[20]*y[18])));
g1_v[67]=(-(y[23]*params[1]/y[13]));
g1_v[68]=(-(T[6]*y[18]/y[13]*T[15]));
g1_v[69]=params[15]*(y[21]-1)+y[21]*params[15]-((y[21]-1)*params[1]*params[15]+y[21]*params[1]*params[15]);
g1_v[70]=1;
g1_v[71]=(-(y[4]*(-(params[15]*2*(y[21]-1)/2))));
g1_v[72]=(-(y[24]*((-(params[24]*2*(y[22]-1)/2))-(params[24]*(y[22]-1)+params[24]*y[22]))+(T[3]+(y[22]-1)*y[24]*params[1]*params[24]*params[9]*2*y[22])/y[13]));
g1_v[73]=(-(y[17]*(-(params[24]*2*(y[22]-1)/2))));
g1_v[74]=1;
g1_v[75]=1-exp(params[25]*(y[20]-1));
g1_v[76]=(-((exp(params[25]*(y[20]-1))-1)/params[25]));
g1_v[77]=1;
g1_v[78]=(-(y[20]*params[1]/y[13]));
g1_v[79]=1-params[1]*(1-params[7])/y[13];
g1_v[80]=(-(T[1]-y[22]*params[24]*(y[22]-1)+(y[22]-1)*params[1]*params[24]*params[9]*T[2]/y[13]));
end
    return nothing
end

