function SparseStaticG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 8
    @assert length(g1_v) == 39
    @assert length(y) == 16
    @assert length(x) == 3
    @assert length(params) == 26
@inbounds begin
g1_v[1]=1;
g1_v[2]=(-(1-params[16]/y[13]));
g1_v[3]=(-1);
g1_v[4]=(-((-(y[4]*y[11]))/(y[2]*y[2])));
g1_v[5]=(-(y[12]*params[2]*get_power_deriv(y[2],params[6],1)));
g1_v[6]=1;
g1_v[7]=(-1);
g1_v[8]=(-((y[13]*y[3]*params[9]-y[3]*y[13]*params[9])/(y[3]*params[9]*y[3]*params[9])));
g1_v[9]=1;
g1_v[10]=(-(y[11]/y[2]));
g1_v[11]=(-T[1]);
g1_v[12]=1;
g1_v[13]=(-(T[2]*T[3]*get_power_deriv(y[5],params[23],1)*T[8]));
g1_v[14]=1;
g1_v[15]=1;
g1_v[16]=(-1);
g1_v[17]=1;
g1_v[18]=(-(y[4]*(-(params[14]*2*(y[8]-1)/2))));
g1_v[19]=(-(T[2]*T[8]*T[4]*params[11]*get_power_deriv(y[8],params[22],1)));
g1_v[20]=(-((-(y[9]*params[1]*y[14]*y[13]*params[10]))/(y[8]*y[13]*params[10]*y[8]*y[13]*params[10])));
g1_v[21]=params[14]*(y[8]-1)+params[14]*y[8]-((y[8]-1)*params[14]*params[1]+y[8]*params[14]*params[1]);
g1_v[22]=(-params[10]);
g1_v[23]=1;
g1_v[24]=(-(params[1]*y[14]/(y[8]*y[13]*params[10])));
g1_v[25]=1-T[6]*get_power_deriv(y[10],params[18],1);
g1_v[26]=(-exp(y[15]));
g1_v[27]=(-(y[4]/y[2]));
g1_v[28]=(-params[3]);
g1_v[29]=1;
g1_v[30]=(-T[7]);
g1_v[31]=(-(y[3]/(y[3]*params[9])));
g1_v[32]=(-(y[1]*params[16]))/(y[13]*y[13]);
g1_v[33]=(-((-(y[9]*params[1]*y[14]*y[8]*params[10]))/(y[8]*y[13]*params[10]*y[8]*y[13]*params[10])));
g1_v[34]=1;
g1_v[35]=(-(y[9]*params[1]/(y[8]*y[13]*params[10])));
g1_v[36]=1-params[17];
g1_v[37]=(-(y[10]*exp(y[15])));
g1_v[38]=1;
g1_v[39]=1;
end
    return nothing
end

