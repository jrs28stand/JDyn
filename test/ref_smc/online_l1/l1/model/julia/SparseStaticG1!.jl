function SparseStaticG1!(T::Vector{<: Real}, g1_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(g1_v) == 8
    @assert length(y) == 4
    @assert length(x) == 2
    @assert length(params) == 4
@inbounds begin
g1_v[1]=(-params[3]);
g1_v[2]=(-1);
g1_v[3]=1-params[2];
g1_v[4]=(-params[4]);
g1_v[5]=1;
g1_v[6]=1;
g1_v[7]=(-1);
g1_v[8]=1-params[1];
end
    return nothing
end

