#!/usr/bin/env python
# coding: utf-8

# In[1]:


# tem3214, Δέσποινα Παρασκευή Μανωλεδάκη
#---------------------------------------------------------------------------------------------------------------------------
# Exercise 2
#---------------------------------------------------------------------------------------------------------------------------
# Import Libraries
#---------------------------------------------------------------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt

#---------------------------------------------------------------------------------------------------------------------------
# Generate the data
#---------------------------------------------------------------------------------------------------------------------------

np.random.seed(42)
m = 100
t = np.linspace(0, 40, m)
A_true, m_true, sigma_true = 1.0, 20.0, 5.0
y_true = A_true * np.exp(-(t - m_true)**2 / (2 * sigma_true**2))
y_noisy = y_true + np.random.normal(0, 0.05, m)

#---------------------------------------------------------------------------------------------------------------------------
# Residuals and derivatives
#---------------------------------------------------------------------------------------------------------------------------

def R(x, t, y):
    # x = [A, mu, sigma]
    return x[0] * np.exp(-(t - x[1])**2 / (2 * x[2]**2)) - y

def Jac(x, t):
    J = np.zeros((m, 3))
    Exp = np.exp(-(t - x[1])**2 / (2 * x[2]**2))
    J[:, 0] = Exp
    J[:, 1] = x[0] * Exp * (t - x[1]) / (x[2]**2)
    J[:, 2] = x[0] * Exp * (t - x[1])**2 / (x[2]**3)
    return J

def gradient(x, t, y):
    r = R(x, t, y)
    J = Jac(x, t)
    return J.T @ r

#---------------------------------------------------------------------------------------------------------------------------
# approximate S(x) of Full Newton
#---------------------------------------------------------------------------------------------------------------------------

def compute_S(x, t, y, h = 1e-5):
    S = np.zeros((3, 3))
    r = R(x, t, y)
    for i in range(3):
        x_plus = np.copy(x)
        x_plus[i] += h
        x_minus = np.copy(x)
        x_minus[i] -= h

        J_plus = Jac(x_plus, t)
        J_minus = Jac(x_minus, t)

        # Central difference approximation of the Hessian of residuals
        dJ_dxi = (J_plus - J_minus) / (2 * h)

        for j in range(3):
            S[i, j] = np.sum(r * dJ_dxi[:, j])
    return S

#---------------------------------------------------------------------------------------------------------------------------
# FIt to Gaussian Function 
#---------------------------------------------------------------------------------------------------------------------------

def fit_gauss(method, x0, t, y, tol=1e-6, max_iter=100):
    x = np.array(x0, dtype=float)
    history = [np.copy(x)]

    def objective(xk):
        r = R(xk, t, y)
        return 0.5 * np.dot(r, r)

    for k in range(max_iter):
        r = R(x, t, y)
        J = Jac(x, t)
        g = J.T @ r  # gradient of 0.5 * ||r||^2

        if np.linalg.norm(g) < tol:
            print(f"{method} converged in {k} iterations.")
            break

        if method == "Gauss-Newton":
            A = J.T @ J

        elif method == "Full-Newton":
            S = compute_S(x, t, y)
            A = J.T @ J + S

        s = np.linalg.solve(A, -g)

        # Armijo backtracking line search
        alpha = 1.0
        eps_armijo = 1e-4
        eta = 0.5
        f0 = objective(x)
        while objective(x + alpha * s) > f0 + eps_armijo * alpha * np.dot(g, s):
            alpha *= eta
            if alpha < 1e-12: 
                break

        x = x + alpha * s
        history.append(np.copy(x))

    else:
        print(f"{method} did not converge in {max_iter} iterations.")

    return x, history
#---------------------------------------------------------------------------------------------------------------------------
# Execution and Plotting
#---------------------------------------------------------------------------------------------------------------------------
x0 = [0.8, 15.0, 4.0]

x_gn, hist_gn = fit_gauss("Gauss-Newton", x0, t, y_noisy)
x_fn, hist_fn = fit_gauss("Full-Newton", x0, t, y_noisy)

plt.figure(figsize=(10, 6))
plt.scatter(t, y_noisy, label="Noisy data", color="lightgray", zorder=1)
plt.plot(t, y_true, 'k--', label="True Gaussian", zorder=2)

gn_steps = [0, 1, 2, len(hist_gn) - 1]
gn_colors = ['red', 'orange', 'blue', 'green']

for i, step in enumerate(gn_steps):
    if step < len(hist_gn):
        xk = hist_gn[step]
        yk = xk[0] * np.exp(-(t - xk[1])**2 / (2 * xk[2]**2))
        label = f"GN iter {step}" if step < len(hist_gn) - 1 else f"GN final (iter {step})"
        plt.plot(t, yk, color=gn_colors[i], label=label)

fn_steps = [0, 1, 2, len(hist_fn) - 1]
fn_colors = ['purple', 'magenta', 'cyan', 'darkblue']

for i, step in enumerate(fn_steps):
    if step < len(hist_fn):
        xk = hist_fn[step]
        yk = xk[0] * np.exp(-(t - xk[1])**2 / (2 * xk[2]**2))
        label = f"FN iter {step}" if step < len(hist_fn) - 1 else f"FN final (iter {step})"
        plt.plot(t, yk, color=fn_colors[i], label=label)

plt.legend()
plt.title("Nonlinear Least Squares Fit to Gaussian")
plt.xlabel("t")
plt.ylabel("f(t)")
plt.grid(True)
plt.tight_layout()
plt.show()

