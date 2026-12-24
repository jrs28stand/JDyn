function SparseDynamicResid!(T::Vector{<: Real}, residual::AbstractVector{<: Real}, y::Vector{<: Real}, x::Vector{<: Real}, params::Vector{<: Real}, steady_state::Vector{<: Real})
    @assert length(T) >= 12
    @assert length(residual) == 16
    @assert length(y) == 48
    @assert length(x) == 3
    @assert length(params) == 26
@inbounds begin
    residual[1] = (y[20]) - (y[18]);
    residual[2] = (y[22]) - (y[20]*y[27]/y[18]);
    residual[3] = (y[19]) - (y[20]*T[1]);
    residual[4] = (y[17]) - (y[19]);
    residual[5] = (y[22]) - (y[23]);
    residual[6] = (y[21]) - (y[19]*y[29]/(params[9]*y[3]));
    residual[7] = (y[26]) - (T[2]*T[6]);
residual[8] = (y[25]-params[12]*exp(y[31]))*params[26]+(y[25]-y[26]*exp(y[31]))*(1-params[26]);
    residual[9] = (y[28]) - (y[17]-params[16]*y[1]/y[29]);
    residual[10] = (y[23]) - (y[28]*T[7]);
    residual[11] = (1) - (T[9]/(y[45]*params[10]*y[40]));
    residual[12] = (y[24]*params[14]*(y[24]-1)) - (1-params[3]+y[27]*params[3]+T[11]*T[12]);
    residual[13] = (y[29]) - (params[9]+params[19]*x[1]);
    residual[14] = (y[30]) - ((1-params[17])*params[13]+params[17]*y[14]+params[20]*x[3]);
    residual[15] = (y[31]) - (params[21]*x[2]);
    residual[16] = (y[32]) - (y[24]*params[10]);
end
    return nothing
end

