function SparseDynamicG2!(T::Vector{<: Real}, g2_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 27
    @assert length(g2_v) == 54
    @assert length(y) == 48
    @assert length(x) == 3
    @assert length(params) == 26
@inbounds begin
g2_v[1]=(-((-((-(y[20]*y[27]))*(y[18]+y[18])))/(y[18]*y[18]*y[18]*y[18])));
g2_v[2]=(-((-y[27])/(y[18]*y[18])));
g2_v[3]=(-((-y[20])/(y[18]*y[18])));
g2_v[4]=(-(1/y[18]));
g2_v[5]=params[14]*2*(y[24]-1)/2;
g2_v[6]=(-(y[20]*(-params[14])));
g2_v[7]=(-((-((-(y[19]*y[29]*params[9]))*(params[9]*params[9]*y[3]+params[9]*params[9]*y[3])))/(params[9]*y[3]*params[9]*y[3]*params[9]*y[3]*params[9]*y[3])));
g2_v[8]=(-((-(y[29]*params[9]))/(params[9]*y[3]*params[9]*y[3])));
g2_v[9]=(-((-(y[19]*params[9]))/(params[9]*y[3]*params[9]*y[3])));
g2_v[10]=(-(1/(params[9]*y[3])));
g2_v[11]=(-(T[2]*(T[18]*T[3]*get_power_deriv(y[21],params[23],2)+T[17]*T[17]*T[27])));
g2_v[12]=(-(T[2]*(T[18]*T[16]*T[19]+T[17]*T[4]*T[19]*T[27])));
g2_v[13]=(-(T[17]*T[18]*T[22]));
g2_v[14]=(-(T[2]*(T[4]*T[19]*T[4]*T[19]*T[27]+T[18]*T[4]*params[11]*get_power_deriv(y[24],params[22],2))));
g2_v[15]=(-(T[18]*T[4]*T[19]*T[22]));
g2_v[16]=(-(T[6]*get_power_deriv(y[10],params[18],2)));
g2_v[17]=(1-params[26])*(-exp(y[31]));
g2_v[18]=params[26]*(-(params[12]*exp(y[31])))+(1-params[26])*(-(y[26]*exp(y[31])));
g2_v[19]=(-params[16])/(y[29]*y[29]);
g2_v[20]=(-((-(params[16]*y[1]))*(y[29]+y[29])))/(y[29]*y[29]*y[29]*y[29]);
g2_v[21]=(-(y[28]*params[2]*get_power_deriv(y[18],params[6],2)));
g2_v[22]=(-T[13]);
g2_v[23]=(-((-((-(T[9]*y[45]*params[10]))*(y[45]*params[10]*y[45]*params[10]*y[40]+y[45]*params[10]*y[45]*params[10]*y[40])))/(T[20]*T[20])));
g2_v[24]=(-((-(T[8]*y[45]*params[10]))/T[20]));
g2_v[25]=(-((-(y[45]*params[10]*T[23]))/T[20]));
g2_v[26]=(-((-(y[45]*params[10]*T[25]))/T[20]));
g2_v[27]=(-((T[20]*(-(T[9]*params[10]))-(-(T[9]*y[45]*params[10]))*(y[45]*params[10]*y[40]*params[10]*y[40]+y[45]*params[10]*y[40]*params[10]*y[40]))/(T[20]*T[20])));
g2_v[28]=(-((-(y[45]*params[10]*y[25]*params[1]*y[28]/y[44]))/T[20]));
g2_v[29]=(-(y[30]*params[1]*1/y[44]/(y[45]*params[10]*y[40])));
g2_v[30]=(-(y[30]*params[1]*(-y[28])/(y[44]*y[44])/(y[45]*params[10]*y[40])));
g2_v[31]=(-((-(T[8]*params[10]*y[40]))/T[20]));
g2_v[32]=(-(params[1]*y[28]/y[44]/(y[45]*params[10]*y[40])));
g2_v[33]=(-(y[25]*y[30]*params[1]*(-1)/(y[44]*y[44])/(y[45]*params[10]*y[40])));
g2_v[34]=(-((-(T[23]*params[10]*y[40]))/T[20]));
g2_v[35]=(-(y[25]*params[1]*1/y[44]/(y[45]*params[10]*y[40])));
g2_v[36]=(-(y[25]*y[30]*params[1]*(-((-y[28])*(y[44]+y[44])))/(y[44]*y[44]*y[44]*y[44])/(y[45]*params[10]*y[40])));
g2_v[37]=(-((-(T[25]*params[10]*y[40]))/T[20]));
g2_v[38]=(-(y[25]*params[1]*(-y[28])/(y[44]*y[44])/(y[45]*params[10]*y[40])));
g2_v[39]=(-((-((-(T[9]*params[10]*y[40]))*(y[45]*params[10]*y[40]*params[10]*y[40]+y[45]*params[10]*y[40]*params[10]*y[40])))/(T[20]*T[20])));
g2_v[40]=(-((-(params[10]*y[40]*y[25]*params[1]*y[28]/y[44]))/T[20]));
g2_v[41]=(-(T[11]*(-((-y[36])*(y[20]+y[20])))/(y[20]*y[20]*y[20]*y[20])));
g2_v[42]=(-(T[11]*(-1)/(y[20]*y[20])));
g2_v[43]=(-(T[14]*T[21]));
g2_v[44]=(-(T[14]*T[24]));
g2_v[45]=(-(T[14]*T[26]));
g2_v[46]=(-(T[15]*T[21]));
g2_v[47]=(-(T[15]*T[24]));
g2_v[48]=(-(T[15]*T[26]));
g2_v[49]=params[14]+params[14];
g2_v[50]=(-(T[12]*(T[10]+T[10])));
g2_v[51]=(-(T[12]*((y[40]-1)*params[14]*params[1]*1/y[44]+y[40]*params[14]*params[1]*1/y[44])));
g2_v[52]=(-(T[12]*((y[40]-1)*params[14]*params[1]*(-y[28])/(y[44]*y[44])+y[40]*params[14]*params[1]*(-y[28])/(y[44]*y[44]))));
g2_v[53]=(-(T[12]*y[40]*(y[40]-1)*params[14]*params[1]*(-1)/(y[44]*y[44])));
g2_v[54]=(-(T[12]*y[40]*(y[40]-1)*params[14]*params[1]*(-((-y[28])*(y[44]+y[44])))/(y[44]*y[44]*y[44]*y[44])));
end
    return nothing
end

