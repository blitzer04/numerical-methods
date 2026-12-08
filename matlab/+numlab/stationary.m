function [x, residuals] = stationary(A, b, method, tol, max_iter)
%STATIONARY Solve A*x=b from zero by Jacobi or Gauss-Seidel splitting.
% RESIDUALS includes the initial infinity-norm residual; TOL is absolute.
% Throws on invalid input, breakdown, or exhaustion of the iteration budget.
  if nargin < 4, tol = 1e-10; end
  if nargin < 5, max_iter = 1000; end
  n = size(A, 1); b = b(:);
  if n == 0 || size(A, 2) ~= n || numel(b) ~= n || ...
     any(~isfinite(A(:))) || any(~isfinite(b)) || any(diag(A) == 0) || ...
     ~ismember(method, {'jacobi', 'gauss-seidel'}) || ...
     ~isscalar(tol) || ~isfinite(tol) || tol <= 0 || ~isscalar(max_iter) || ...
     ~isfinite(max_iter) || max_iter < 1 || max_iter ~= fix(max_iter)
    error('numlab:input', 'Invalid system, method, tolerance, or iteration count.');
  end
  x = zeros(n, 1);
  residuals = zeros(max_iter + 1, 1);
  for k = 1:max_iter+1
    r = b - A*x;
    residuals(k) = norm(r, inf);
    if residuals(k) <= tol, residuals = residuals(1:k); return; end
    if k > max_iter || ~isfinite(residuals(k)), break; end
    if strcmp(method, 'jacobi')
      x = x + r ./ diag(A);
    else
      x = x + tril(A) \ r;
    end
  end
  error('numlab:convergence', 'Residual tolerance not reached.');
end
