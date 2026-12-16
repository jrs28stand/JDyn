function SparseDynamicG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(g1_v) == 17
    @assert length(y) == 15
    @assert length(x) == 2
    @assert length(params) == 9
@inbounds begin
g1_v[1]=(-params[3]);
g1_v[2]=(-params[4]);
g1_v[3]=(-params[5]);
g1_v[4]=1;
g1_v[5]=(-((1-params[4])*params[2]));
g1_v[6]=params[8];
g1_v[7]=1;
g1_v[8]=(-(1-params[9]));
g1_v[9]=1;
g1_v[10]=1;
g1_v[11]=(-(1-params[9]));
g1_v[12]=(-params[9]);
g1_v[13]=(-1);
g1_v[14]=1;
g1_v[15]=(-(params[1]*(1-params[3])));
g1_v[16]=(-1);
g1_v[17]=params[9]*(-params[7])-(1-params[9]);
end
    return nothing
end

