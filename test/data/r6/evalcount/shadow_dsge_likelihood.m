function varargout = dsge_likelihood(varargin)
s = dbstack; if numel(s) >= 2, caller = s(2).name; else caller = '?'; end
fid = fopen('calls.log','a');
fprintf(fid,'%s nargout=%d x=', caller, nargout); fprintf(fid,' %.17g', varargin{1}); fprintf(fid,'\n');
fclose(fid);
[varargout{1:max(nargout,1)}] = dsge_likelihood_orig(varargin{:});
end
