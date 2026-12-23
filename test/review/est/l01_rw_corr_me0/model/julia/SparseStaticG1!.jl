function SparseStaticG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(g1_v) == 19
    @assert length(y) == 9
    @assert length(x) == 5
    @assert length(params) == 9
@inbounds begin
g1_v[1]=(-params[2]);
g1_v[2]=(-((1-params[4])*params[6]));
g1_v[3]=(-1);
g1_v[4]=(-params[3]);
g1_v[5]=1-params[1];
g1_v[6]=(-((1-params[4])*params[5]));
g1_v[7]=params[3];
g1_v[8]=1-params[4];
g1_v[9]=(-1);
g1_v[10]=1-params[7];
g1_v[11]=(-0.2);
g1_v[12]=(-1);
g1_v[13]=1-params[8];
g1_v[14]=1;
g1_v[15]=(-1);
g1_v[16]=(-0.1);
g1_v[17]=1;
g1_v[18]=1;
g1_v[19]=(-1);
end
    return nothing
end

