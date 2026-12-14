# Numerical Optimization Methods (Assignments)

This repository contains my solutions for the assignments of the **Numerical Optimization Methods** course. The assignments move from one-dimensional line search methods to unconstrained multivariate optimization and nonlinear least squares, and finish with constrained optimization problems drawn from economics and finance.

Each assignment folder contains the Python code (scripts or Jupyter Notebooks) together with the written report (PDF) with the theoretical analysis and the results.

### 1️⃣ Assignment 1: Line Search Methods

The first assignment focuses on one-dimensional minimization and step-size selection:

* **Golden Section Search:** Implementation of the method with ratio ρ = (3 − √5)/2, applied to f(x) = x² + 4cos(x) and f(x) = 2e⁻ˣ + ln(x) on a given interval. Every iteration (interval endpoints, midpoint and function values) is recorded in a table with `pandas`.
* **Secant Method:** Finding the minimizer by locating the root of the first derivative, using only first-order information.
* **Newton's Method:** Using both the first and second derivative to reach the minimizer with quadratic convergence, and comparing it with the other two methods.
* **Armijo Condition & Backtracking:** For f(x) = x₁⁴ + x₁² + x₂² and a given descent direction, checking whether the Armijo (sufficient decrease) condition holds and, when it fails, computing a new step size from the minimizer of a quadratic interpolation of φ(α), with a safeguard lower bound.

### 2️⃣ Assignment 2: Conjugate Gradient & Nonlinear Least Squares

The second assignment covers multivariate unconstrained optimization:

* **Nonlinear Conjugate Gradient:** Implementation of the method with the **Fletcher–Reeves** and **Polak–Ribière** formulas for β, combined with **Armijo backtracking** for the step size. It is tested on three problems:
    * a smooth polynomial function, f(x) = (x₁ − 2)⁴ + (x₁ − 2)²x₂² + (x₂ + 1)²,
    * the **Rosenbrock function**, a classic hard test case with a narrow curved valley,
    * an exponential **data-fitting** problem, b ≈ x₁e^(−a·x₂) + x₃, on noisy synthetic data.

  The iterations, the error ‖xₖ − x*‖ and the gradient norm are reported, and the results are compared with `scipy.optimize.minimize`.
* **Gauss–Newton vs Full Newton:** Fitting a **Gaussian curve** (amplitude A, mean μ, standard deviation σ) to noisy data. The Jacobian of the residuals is derived analytically, and the second-order term S(x) of the full Newton method is approximated with finite differences. The two methods are compared in terms of convergence and fit quality, with plots made with `matplotlib`.

### 3️⃣ Assignment 3: Constrained Optimization

The third assignment applies constrained optimization to real-world style problems, combining analytical work (Lagrange multipliers, KKT conditions, concavity/convexity proofs in the report) with numerical solutions using `scipy.optimize` (**SLSQP**):

* **Consumer Utility Maximization:** Maximizing a Cobb–Douglas utility f(x, y) = x^0.6 · y^0.4 under a budget constraint. The analytical solution from the **Lagrange method** is verified numerically, and the level curves of the utility together with the budget line are visualized.
* **Budget Allocation:** Allocating a total budget among 5 channels to maximize a concave revenue function Σ cᵢ·ln(1 + xᵢ), with lower and upper bounds on each allocation. Concavity guarantees that the solution found is the unique global maximum.
* **Portfolio Optimization (Markowitz):** Minimizing portfolio variance wᵀΣw subject to the weights summing to 1, a minimum target expected return, and an upper bound of 40% per asset.

### 🛠️ Technologies Used

* **Python 3.x**
* **NumPy:** For numerical computations, vectors, matrices and linear systems.
* **SciPy (`scipy.optimize`):** For comparing results with built-in optimizers and for solving the constrained problems (SLSQP).
* **Pandas:** For presenting the iterations of each method in tables.
* **Matplotlib:** For plotting the data fits, level curves and constraints.
* **Jupyter Notebook:** For the third assignment.

### 📂 Repository Structure

```
├── Assignment_1/   # Golden Section, Secant, Newton, Armijo condition (.py + report)
├── Assignment_2/   # Conjugate Gradient, Gauss–Newton vs Full Newton (.py + report)
└── Assignment_3/   # Constrained optimization with SLSQP (.ipynb + report)
```
