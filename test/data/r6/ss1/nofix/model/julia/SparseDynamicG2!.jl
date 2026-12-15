function SparseDynamicG2!(T::Vector{<: Real}, g2_v::Vector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 0
    @assert length(g2_v) == 1
    @assert length(y) == 6
    @assert length(x) == 1
    @assert length(params) == 1
@inbounds begin
g2_v[1]=(-2);
end
    return nothing
end

