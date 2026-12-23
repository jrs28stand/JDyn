function SparseDynamicG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(g1_v) == 32
    @assert length(y) == 27
    @assert length(x) == 5
    @assert length(params) == 9
@inbounds begin
g1_v[1]=(-params[4]);
g1_v[2]=(-params[7]);
g1_v[3]=(-params[8]);
g1_v[4]=(-1);
g1_v[5]=(-0.1);
g1_v[6]=(-1);
g1_v[7]=1;
g1_v[8]=(-params[2]);
g1_v[9]=(-((1-params[4])*params[6]));
g1_v[10]=(-1);
g1_v[11]=1;
g1_v[12]=(-((1-params[4])*params[5]));
g1_v[13]=params[3];
g1_v[14]=1;
g1_v[15]=(-1);
g1_v[16]=1;
g1_v[17]=(-0.2);
g1_v[18]=(-1);
g1_v[19]=1;
g1_v[20]=1;
g1_v[21]=1;
g1_v[22]=(-1);
g1_v[23]=1;
g1_v[24]=1;
g1_v[25]=(-1);
g1_v[26]=(-params[3]);
g1_v[27]=(-params[1]);
g1_v[28]=(-1);
g1_v[29]=(-1);
g1_v[30]=(-1);
g1_v[31]=(-1);
g1_v[32]=(-1);
end
    return nothing
end

