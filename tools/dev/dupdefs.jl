# methods defined twice (same name, same argument types) in the sources of a package: the second silently replaces the first
defs=Dict{String,Vector{String}}()
ty(a)= a isa Symbol ? "Any" : a isa Expr && a.head==:(::) ? string(a.args[end]) : a isa Expr && a.head==:... ? "..."*ty(a.args[1]) : a isa Expr && a.head==:kw ? ty(a.args[1]) : string(a)
function sig(c, wh)
  while c isa Expr && c.head in (:where,:(::)); c.head==:where && append!(wh,c.args[2:end]); c=c.args[1]; end
  (c isa Expr && c.head==:call) || return String[]
  as=filter(a->!(a isa Expr && a.head==:parameters),c.args[2:end]); w=isempty(wh) ? "" : " where "*join(string.(wh),",")
  out=[string(c.args[1])*"("*join(ty.(as),",")*")"*w]
  n=length(as); while n>0 && as[n] isa Expr && as[n].head==:kw; n-=1; push!(out,string(c.args[1])*"("*join(ty.(as[1:n]),",")*")"*w); end
  out
end
function walk(a,f)
  a isa Expr || return
  if a.head in (:toplevel,:block,:module,:if,:macrocall); foreach(x->walk(x,f),a.args)
  elseif a.head==:function || (a.head==:(=) && a.args[1] isa Expr && a.args[1].head in (:call,:where,:(::)))
    for s in sig(a.args[1],Any[]); push!(get!(defs,s,String[]),f); end
  end
end
for f in filter(endswith(".jl"),readdir(ARGS[1],join=true)); walk(Meta.parseall(read(f,String);filename=f),basename(f)); end
for (k,v) in sort(collect(defs)); length(v)>1 && println(length(v),"  ",first(k,160),"  ",join(v," ")); end
