function [L, U, p] = pivot_lu(A)
%PIVOT_LU Factor a nonsingular square matrix so A(p,:) = L*U.
% P is a permutation vector; L is unit lower-triangular. Singular or
% numerically negligible pivots relative to the matrix scale raise an error.
  [m, n] = size(A);
  if m ~= n || n == 0 || any(~isfinite(A(:)))
    error('numlab:input', 'Expected a finite, nonempty square matrix.');
  end
  U = double(A); L = eye(n); p = 1:n;
  threshold = n * eps(max(abs(U(:))));
  for j = 1:n
    [magnitude, offset] = max(abs(U(j:n, j)));
    if magnitude <= threshold, error('numlab:singular', 'Numerically singular pivot.'); end
    i = j + offset - 1;
    U([j i], :) = U([i j], :);
    L([j i], 1:j-1) = L([i j], 1:j-1);
    p([j i]) = p([i j]);
    rows = j+1:n;
    L(rows, j) = U(rows, j) / U(j, j);
    U(rows, j+1:n) = U(rows, j+1:n) - L(rows, j) * U(j, j+1:n);
    U(rows, j) = 0;
  end
end
