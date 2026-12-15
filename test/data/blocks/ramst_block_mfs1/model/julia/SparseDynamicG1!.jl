function SparseDynamicG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 9
    @assert length(g1_v) == 17
    @assert length(y) == 15
    @assert length(x) == 3
    @assert length(params) == 7
@inbounds begin
g1_v[1]=(-(params[5]*x[1]*T[7]))-(1-params[3]);
g1_v[2]=(-params[6]);
g1_v[3]=1;
g1_v[4]=get_power_deriv(y[6],(-params[2]),1);
g1_v[5]=1;
g1_v[6]=(-(T[4]*T[9]));
g1_v[7]=1;
g1_v[8]=(-params[7]);
g1_v[9]=(-params[7]);
g1_v[10]=1;
g1_v[11]=1;
g1_v[12]=(-(T[5]*T[6]));
g1_v[13]=(-(T[4]*T[2]*params[5]*params[1]*T[3]));
g1_v[14]=(-(params[5]*T[1]));
g1_v[15]=(-1);
g1_v[16]=(-1);
g1_v[17]=(-1);
end
    return nothing
end

