function octave_metrics
%OCTAVE_METRICS Emit the numerical traces used by the README plots.
  addpath('matlab');
  f = @(x) cosh(x) - 1.65;
  tol = 1e-10;
  [~, bisect] = numlab.root(f, [0, 2.1], 'bisect', [], tol);
  [~, newton] = numlab.root(f, [0, 2.1], 'newton', @sinh, tol);
  emit('tolerance', tol);
  emit('bisection', bisect(:, 2));
  emit('newton', newton(:, 2));

  rhs = @(t, y) [-2*y(2); 2*y(1)];
  exact = [cos(2); sin(2)];
  n = [16 32 64 128 256];
  euler = zeros(size(n)); rk4 = zeros(size(n));
  for j = 1:numel(n)
    [~, y1] = numlab.integrate(rhs, [0, 1], [1; 0], n(j), 'euler');
    [~, y4] = numlab.integrate(rhs, [0, 1], [1; 0], n(j), 'rk4');
    euler(j) = norm(y1(:, end) - exact);
    rk4(j) = norm(y4(:, end) - exact);
  end
  emit('steps', n);
  emit('euler', euler);
  emit('rk4', rk4);
end

function emit(name, values)
  fprintf('%s', name);
  fprintf(' %.17g', values);
  fprintf('\n');
end
