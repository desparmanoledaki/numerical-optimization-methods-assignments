#!/usr/bin/env python
# coding: utf-8

# In[1]:


# tem3214, Δέσποινα Παρασκευή Μανωλεδάκη
#---------------------------------------------------------------------------------------------------------------------------
# Exercise 1
#---------------------------------------------------------------------------------------------------------------------------
# Import Libraries
#---------------------------------------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd
from scipy.optimize import minimize

#---------------------------------------------------------------------------------------------------------------------------
# Armijo Backtracking 
#---------------------------------------------------------------------------------------------------------------------------
def armijo_backtrck(f, x, d, g, eps=1e-4, eta=0.1, alpha0=1.0):
    alphak = alpha0
    f0 = f(x)
    while f(x + alphak * d) > f0 + eps * alphak * np.dot(g, d):
        alphak *= eta
    return alphak

#---------------------------------------------------------------------------------------------------------------------------
# Conjugate Gradient Algorithm
#---------------------------------------------------------------------------------------------------------------------------
def conjugate_gradient(f, grad_f, x0, x_star, method='PR', tol=1e-6, max_iter=1000):

    # Step 1: Variable definition 
    x = np.array(x0, dtype=float)
    k = 0
    g = grad_f(x)
    d = -g

    # Store history for the table
    history = []

    while k < max_iter:
        norm_dist = np.linalg.norm(x - x_star) 

        # We have different dimensions in functions of queries a, b, c
        if len(x) == 2: 
            history.append([k, x[0], x[1], f(x), norm_dist])
        else:
            history.append([k, x[0], x[1], x[2], f(x), norm_dist])

        if np.linalg.norm(g) < tol:
            break

        # Step 2: Line search
        alphak = armijo_backtrck(f, x, d, g)
        x_new = x + alphak * d

        # Step 3: New gradient
        g_new = grad_f(x_new)
        if np.linalg.norm(g_new) < tol:
            x = x_new
            g = g_new
            norm_dist = np.linalg.norm(x - x_star) 
            if len(x) == 2:
                history.append([k+1, x[0], x[1], f(x), norm_dist])
            else:
                history.append([k+1, x[0], x[1], x[2], f(x), norm_dist])
            break

        # Step 4: Calculate Beta

        # Polak-Ribiere formula
        if method == 'PR': 
            betak = np.dot(g_new, (g_new - g)) / np.dot(g, g)
            # To prevent negative beta
            betak = max(0, betak) 

            # Fletcher-Reeves formula
        elif method == 'FR': 
            betak = np.dot(g_new, g_new) / np.dot(g, g)

        d = -g_new + betak * d

        # Step 5: Update
        x = x_new
        g = g_new
        k += 1

    if len(x) == 2:
        cols = ["Iteration", "x1", "x2", "f(x1,x2)", "||x(k)-x*||"]
    else:
        cols = ["Iteration", "x1", "x2", "x3", "f(x)", "||x(k)-x*||"]

    return pd.DataFrame(history, columns=cols)

#---------------------------------------------------------------------------------------------------------------------------
# Objective Functions & Gradients 
#---------------------------------------------------------------------------------------------------------------------------

# Function A
def fa(x):
    return (x[0] - 2)**4 + (x[0] - 2)**2 * x[1]**2 + (x[1] + 1)**2

def grada(x):
    df_dx1 = 4*(x[0]-2)**3 + 2*(x[0]-2)*x[1]**2
    df_dx2 = 2*(x[0]-2)**2 * x[1] + 2*(x[1]+1)
    return np.array([df_dx1, df_dx2])

# Function B 
def fb(x):
    return 100*(x[1] - x[0]**2)**2 + (1 - x[0])**2

def gradb(x):
    df_dx1 = -400*x[0]*(x[1] - x[0]**2) - 2*(1 - x[0])
    df_dx2 = 200*(x[1] - x[0]**2)
    return np.array([df_dx1, df_dx2])

# Function C
m = 100
a_i = np.array([i * (5/100) for i in range(1, m+1)]) 
np.random.seed(42)
epsilon_i = np.random.uniform(-1, 1, m)
b_i = 3 * np.exp(-a_i / 2) + 1 + epsilon_i

def fc(x):
    phi = x[0] * np.exp(-a_i * x[1]) + x[2]
    r = b_i - phi
    return np.sum(r**2)

def gradc(x):
    phi = x[0] * np.exp(-a_i * x[1]) + x[2]
    r = b_i - phi
    dphi_dx1 = np.exp(-a_i * x[1])
    dphi_dx2 = -x[0] * a_i * np.exp(-a_i * x[1])
    dphi_dx3 = np.ones(m)

    df_dx1 = 2 * np.sum(-r * dphi_dx1)
    df_dx2 = 2 * np.sum(-r * dphi_dx2)
    df_dx3 = 2 * np.sum(-r * dphi_dx3)
    return np.array([df_dx1, df_dx2, df_dx3])

#----------------------------------------------------------------------------------------------------------------
# Execution adn results
#----------------------------------------------------------------------------------------------------------------

# Choice for 8 decimal digits
pd.set_option('display.float_format', lambda x: f'{x:.8f}')

print("======= Function A: f(x1, x2) = (x1 - 2) ^4 + (x1 - 2) ^2 x2 ^3 + (x2 + 1) ^2 =======")
x0_a = [1.0, 1.0]
x_star_a = [2.0, -1.0]

print("\n------------------- Polak-Ribiere --------------------")
df_a_pr = conjugate_gradient(fa, grada, x0_a, x_star_a, method='PR')
print(df_a_pr.to_string(index=False))

print("\n------------------- Fletcher-Reeves ------------------")
df_a_fr = conjugate_gradient(fa, grada, x0_a, x_star_a, method='FR')
print(df_a_fr.to_string(index=False))

print("\n------------------- SciPy CG ---------------------")
res_a = minimize(fa, x0_a, method='CG', jac=grada, options={'gtol': 1e-6})
print(f"Iters: {res_a.nit}, Min: {res_a.x}, ||x-x*||: {np.linalg.norm(res_a.x - x_star_a):.6f}")

print("\n=========== Function B: f(x1, x2) = 100 * (x2 - x1 ^2) ^2 + (1 - x1) ^2  ===========")
x0_b = [0.0, 0.0]
x_star_b = [1.0, 1.0]

print("------------------- Polak-Ribiere --------------------")
df_b_pr = conjugate_gradient(fb, gradb, x0_b, x_star_b, method='PR')
print(df_b_pr.to_string(index=False))

print("\n--- Fletcher-Reeves ---")
df_b_fr = conjugate_gradient(fb, gradb, x0_b, x_star_b, method='FR')
print(df_b_fr.to_string(index=False))

print("\n-------------------- SciPy CG ----------------------")
res_b = minimize(fb, x0_b, method='CG', jac=gradb, options={'gtol': 1e-6})
print(f"Iters: {res_b.nit}, Min: {res_b.x}, ||x-x*||: {np.linalg.norm(res_b.x - x_star_b):.6f}")

print("\n==================================== Function C ======================================")
x0_c = [1.0, 1.0, 1.0]

# I don't have a theoretical x* and I will use SciPy result as x*

print("\n--- SciPy CG ---")
res_c = minimize(fc, x0_c, method='CG', jac=gradc, options={'gtol': 1e-6})
x_star_c = res_c.x
print(f"Iters: {res_c.nit}, Min: {res_c.x}, ||x-x*||: {np.linalg.norm(res_c.x - x_star_c):.6f}")

print("\n------------------- Polak-Ribiere --------------------")
df_c_pr = conjugate_gradient(fc, gradc, x0_c, x_star_c, method='PR')
print(df_c_pr.to_string(index=False))

print("\n------------------- Fletcher-Reeves ------------------")
df_c_fr = conjugate_gradient(fc, gradc, x0_c, x_star_c, method='FR')
print(df_c_fr.to_string(index=False))

