function [t, states] = integrate(rhs, span, initial, steps, method)
%INTEGRATE Fixed-step Euler or classical RK4 for y'=rhs(t,y).
% STATES has one column per time node; INITIAL and slopes may be vectors.
  if numel(span) ~= 2 || any(~isfinite(span)) || span(2) <= span(1) || ...
     isempty(initial) || any(~isfinite(initial(:))) || ~isscalar(steps) || ...
     ~isfinite(steps) || steps < 1 || steps ~= fix(steps) || ...
     ~ismember(method, {'euler', 'rk4'})
    error('numlab:input', 'Invalid grid, initial state, or method.');
  end
  t = linspace(span(1), span(2), steps+1);
  h = (span(2)-span(1)) / steps;
  y = initial(:);
  states = zeros(numel(y), steps+1); states(:, 1) = y;
  for k = 1:steps
    k1 = slope(rhs, t(k), y);
    if strcmp(method, 'euler')
      y = y + h*k1;
    else
      k2 = slope(rhs, t(k)+h/2, y+h*k1/2);
      k3 = slope(rhs, t(k)+h/2, y+h*k2/2);
      k4 = slope(rhs, t(k)+h, y+h*k3);
      y = y + (h/6)*(k1+2*k2+2*k3+k4);
    end
    if any(~isfinite(y)), error('numlab:input', 'Nonfinite integration state.'); end
    states(:, k+1) = y;
  end
end

function value = slope(rhs, t, y)
  value = rhs(t, y);
  value = value(:);
  if numel(value) ~= numel(y) || any(~isfinite(value))
    error('numlab:input', 'Unexpected right-hand side dimension or value.');
  end
end
