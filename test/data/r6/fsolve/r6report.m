function r6report(tag, x, f, info, out)
global NFEV OUTTXT;
s = sprintf('%s info=%d it=%d suc=%d fc=%d nfev=%d x=%s f=%s\n', tag, info, out.iterations, out.successful, out.funcCount, NFEV, sprintf(' %.17g', x), sprintf(' %.17g', f));
printf('%s', s);
OUTTXT = [OUTTXT s];
end
