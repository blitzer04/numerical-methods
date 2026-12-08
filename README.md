# Numerical Methods in MATLAB and Python

Small, testable implementations of numerical methods, with figures that show where the methods converge and how approximation choices change the error. Every demonstration uses a manufactured example or a synthetic signal. No external dataset is needed.

## Methods

| Runtime | Method | What it demonstrates |
| --- | --- | --- |
| MATLAB / GNU Octave | Bisection and safeguarded Newton | Brackets, residual stopping, and Newton steps rejected outside the bracket |
| MATLAB / GNU Octave | LU with partial pivoting | Row permutations and a factorization residual |
| MATLAB / GNU Octave | Jacobi and Gauss–Seidel | Residual correction on a diagonally dominant system; failure on a divergent one |
| MATLAB / GNU Octave | Euler and classical RK4 | Step-size error against the exact solution of a planar rotation |
| Python | QR least squares | Residual orthogonality; rejects rank-deficient designs |
| Python | Barycentric interpolation | Uniform and Chebyshev nodes without a Vandermonde solve |
| Python | Truncated SVD and PCA | Rank versus reconstruction error; centered scores and explained variance |

## Usage examples

**Python:** After installing the package as shown below, fit a straight line
to three points using QR least squares:

```python
from numlab.least_squares import qr_fit

coefficients = qr_fit([[1, 0], [1, 1], [1, 2]], [1, 3, 5])
print(coefficients)  # [1. 2.] — intercept and slope
```

**MATLAB / GNU Octave:** From the repository root, approximate the positive
square root of 2 by bisection:

```matlab
addpath('matlab');
x = numlab.root(@(t) t.^2 - 2, [1, 2], 'bisect');
fprintf('%.8f\n', x);  % 1.41421356
```

## Run locally

From the repository root, use Python 3.10+ and GNU Octave 6.4+ (or MATLAB for the solver tests):

```sh
python -m pip install -e '.[dev]'
python -m pytest python/tests
octave-cli --quiet --eval "addpath('matlab/tests'); run_tests"
python scripts/readme_figures.py
python scripts/readme_figures.py --check
```

In MATLAB, run `addpath('matlab/tests'); run_tests` from the repository root. Figure generation invokes Octave for the MATLAB examples; all figures and numerical caption inputs are saved under `docs/figures/`.

The test suites check known solutions, factorization and residual identities, convergence orders, and failure cases. The examples illustrate the methods on the stated inputs; they are not performance benchmarks or general convergence guarantees.

<!-- generated:results -->

## Convergence and approximation

![Residual traces for two bracketed root solvers](docs/figures/root-convergence.png)

For the synthetic root problem, safeguarded Newton took 4 trace steps versus 30 for bisection at an absolute residual tolerance of 1e-10. Endpoint checks are not included in these counts.

![Endpoint errors for Euler and RK4](docs/figures/ode-convergence.png)

Against the analytic endpoint of a planar rotation, fitted log–log slopes were 1.02 for Euler and 4.00 for RK4.

![Maximum grid error by node placement](docs/figures/interpolation-error.png)

At 23 nodes on the synthetic signal, maximum grid error was 3.18e-02 for uniform and 2.52e-05 for Chebyshev nodes.

![Synthetic field, rank-ten approximation and reconstruction error](docs/figures/svd-reconstruction.png)

Rank 10 retained the main structure with 2.10% relative Frobenius error.
