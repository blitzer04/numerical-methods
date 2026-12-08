function [x, trace] = root(f, bracket, method, df, tol, max_iter)
%ROOT Solve a scalar sign-changing bracket by bisection or safeguarded Newton.
% TRACE columns are the successive estimates and their absolute residuals.
% TOL is an absolute residual threshold. Exhausting MAX_ITER is an error.
  if nargin < 4, df = []; end
  if nargin < 5, tol = 1e-12; end
  if nargin < 6, max_iter = 100; end
  if numel(bracket) ~= 2 || any(~isfinite(bracket)) || bracket(1) >= bracket(2) || ...
     ~ismember(method, {'bisect', 'newton'}) || ...
     (strcmp(method, 'newton') && ~isa(df, 'function_handle')) || ...
     ~isscalar(tol) || ~isfinite(tol) || tol <= 0 || ~isscalar(max_iter) || ...
     ~isfinite(max_iter) || max_iter < 1 || max_iter ~= fix(max_iter)
    error('numlab:input', 'Invalid bracket, method, tolerance, or iteration limit.');
  end
  a = bracket(1); b = bracket(2);
  fa = f(a); fb = f(b);
  if ~isfinite(fa) || ~isfinite(fb)
    error('numlab:bracket', 'Endpoint values must be finite.');
  end
  if abs(fa) <= tol, x = a; trace = [x, abs(fa)]; return; end
  if abs(fb) <= tol, x = b; trace = [x, abs(fb)]; return; end
  if sign(fa) == sign(fb)
    error('numlab:bracket', 'The endpoints must have opposite signs.');
  end
  x = a/2 + b/2;
  trace = zeros(max_iter, 2);
  for k = 1:max_iter
    fx = f(x);
    if ~isfinite(fx), error('numlab:input', 'Nonfinite function value.'); end
    trace(k, :) = [x, abs(fx)];
    if abs(fx) <= tol, trace = trace(1:k, :); return; end
    if sign(fx) == sign(fa), a = x; fa = fx; else, b = x; end
    candidate = a/2 + b/2;
    if strcmp(method, 'newton')
      slope = df(x);
      if isfinite(slope) && slope ~= 0
        proposal = x - fx/slope;
        if proposal > a && proposal < b, candidate = proposal; end
      end
    end
    x = candidate;
  end
  error('numlab:convergence', 'Residual tolerance not reached.');
end
