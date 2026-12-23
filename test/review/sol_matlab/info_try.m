function r=info_try(x)
try
 r=ones(2,3)*ones(2,3);
catch e
 r=e.message;
end
end
