function run_tests
%RUN_TESTS Run portable MATLAB/Octave assertions from the repository root.
  addpath(fullfile(fileparts(mfilename('fullpath')), '..'));
  f = @(x) cosh(x) - 1.65;
  expected = acosh(1.65);
  [a, bisect] = numlab.root(f, [0, 2.1], 'bisect');
  [b, newton] = numlab.root(f, [0, 2.1], 'newton', @sinh);
  assert(max(abs([a b] - expected)) < 1e-11);
  assert(newton(end, 2) <= 1e-12 && size(newton, 1) < size(bisect, 1));
  expect_error(@() numlab.root(f, [0, 0.3], 'bisect'), 'numlab:bracket');
  expect_error(@() numlab.root(f, [0, 2.1], 'bisect', [], 1e-12, 1), 'numlab:convergence');
  fprintf('PASS root finding: accuracy, residual traces and failure cases\n');

  A = [0 2 1; 4 1 -2; 2 3 5];
  known = [1; -2; 0.5]; rhs = A * known;
  [L, U, p] = numlab.pivot_lu(A);
  assert(p(1) == 2 && norm(A(p, :) - L*U, inf) < 1e-12);
  assert(norm(U \ (L \ rhs(p)) - known, inf) < 1e-12);
  expect_error(@() numlab.pivot_lu([1 2; 2 4]), 'numlab:singular');
  fprintf('PASS pivoted LU: permutation, solve and singular matrix\n');

  A = [7 -2 1; 1 8 -2; -2 1 6]; rhs = A * known;
  for method = {'jacobi', 'gauss-seidel'}
    [x, residuals] = numlab.stationary(A, rhs, method{1});
    assert(norm(x - known, inf) < 1e-10 && residuals(end) <= 1e-10);
    assert(residuals(1) == norm(rhs, inf));
  end
  expect_error(@() numlab.stationary([1 2; 2 1], [1; 1], 'jacobi', 1e-10, 6), ...
               'numlab:convergence');
  fprintf('PASS stationary iterations: known solution and diverging system\n');

  rhs = @(t, y) [-2*y(2); 2*y(1)];
  expected = [cos(2); sin(2)];
  methods = {'euler', 'rk4'};
  for j = 1:2
    [t, coarse] = numlab.integrate(rhs, [0, 1], [1; 0], 32, methods{j});
    [~, fine] = numlab.integrate(rhs, [0, 1], [1; 0], 64, methods{j});
    assert(numel(t) == 33 && t(end) == 1);
    order = log2(norm(coarse(:, end)-expected)/norm(fine(:, end)-expected));
    assert(abs(order - (3*j-2)) < 0.1);
  end
  expect_error(@() numlab.integrate(@(t, y) [1; 2], [0, 1], 1, 16, 'rk4'), ...
               'numlab:input');
  fprintf('PASS ODE integration: endpoint, vector shape and convergence orders\n');
  fprintf('4 MATLAB/Octave test groups passed.\n');
end

function expect_error(call, identifier)
  try
    call();
  catch caught
    assert(strcmp(caught.identifier, identifier), caught.message);
    return;
  end
  error('numlab:test', 'Expected error %s.', identifier);
end
