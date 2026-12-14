#!/usr/bin/env python
# coding: utf-8

# In[1]:


# tem3214, Δέσποινα Παρασκευή Μανωλεδάκη
#---------------------------------------------------------------------------------------------------------------------------
# Exercise 1, 2
#---------------------------------------------------------------------------------------------------------------------------
# Import libraries
#---------------------------------------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd

#---------------------------------------------------------------------------------------------------------------------------
# Define functions
#---------------------------------------------------------------------------------------------------------------------------

# f(x) and derivatives
def f1(x):
    return x**2 + 4 * np.cos(x)

def df1(x):
    return 2 * x - 4 * np.sin(x)

def d2f1(x):
    return 2 - 4 * np.cos(x)

# Golden section Method
def golden_section(f, a0, b0, rho, tol, NMAX):
    aold, bold, k = a0, b0, 0
    a = aold + rho * (bold - aold)
    b = aold + (1 - rho) * (bold - aold) 
    fa, fb = f(a), f(b)

    output = []

    while k < NMAX: 
        xk = (bold + aold) / 2

        output.append([k, aold, bold, xk, f(aold), f(xk), f(bold), f'[{aold:.4f}, {bold:.4f}]'])

        if fa < fb: 
            bold = b
            b = a       
            fb = fa
            a = aold + rho * (bold - aold)
            fa = f(a)
        else: 
            aold = a
            a = b        
            fa = fb
            b = aold + (1 - rho) * (bold - aold)
            fb = f(b)

        if (bold - aold) < tol:
            xk = (bold + aold) / 2 
            output.append([k+1, aold, bold, xk, f(aold), f(xk), f(bold), f'[{aold:.4f}, {bold:.4f}]'])
            return xk, output

        k += 1

    return xk, output

# Application phase for golden section
a0, b0 = 1, 2
rho = (3 - np.sqrt(5)) / 2
tol = 0.05
NMAX = 20

min_gs, results_gs = golden_section(f1, a0, b0, rho, tol, NMAX)

columns = ["Iteration k", "a_k", "b_k", "x_k", "f(a_k)", "f(x_k)", "f(b_k)", "Adjusted Interval"]
golden_sec_res = pd.DataFrame(results_gs, columns=columns)
print("***************************************************************************************************")
print("***************************************Exercise 1**************************************************")
print("***************************************************************************************************")      
print("==============================Golden Section=================================")
print(golden_sec_res)
print("=============================================================================")

# Define Secant Method
def secant_method(f, df1, x0, x1, tol, NMAX):
    output, k = [], 0  

    while k < NMAX:

        output.append([k, x0, f(x0), df1(x0), abs(x1 - x0)])

        if abs(x1 - x0) < tol:
            break

        df_x1 = df1(x1)
        df_x0 = df1(x0)

        if df_x1 - df_x0 == 0:
            print("You divide by 0")
            break

        xk = x1 - df_x1 * (x1 - x0) / (df_x1 - df_x0)
        x0, x1 = x1, xk
        k += 1

    output.append([k+1, x0, f(x0), df1(x0), abs(x1 - x0)])
    return x0, output

# Application phase for secant
x0_sec = 1.0
x1_sec = 1.5
min_sec, results_sec = secant_method(f1, df1, x0_sec, x1_sec, 0.05, 20)
columns_sec = ["Iteration k", "x_k", "f(x_k)", "f'(x_k)", "|x1-x0|"]
secant_results = pd.DataFrame(results_sec, columns = columns_sec)
print("=======================Secant Method========================")
print(secant_results)
print("============================================================")

# Newton's Method
def newton(df1, df2, x0, tol, NMAX):
    xold, k, output = x0, 0, []

    while k < NMAX:

        first_deriv = df1(xold)
        second_deriv = df2(xold)

        output.append([k, xold, f1(xold), df1(xold), d2f1(xold)])

        if abs(first_deriv) < tol:
            break
        if second_deriv == 0:
            print("f'' = 0")
            break

        xnew = xold - (first_deriv / second_deriv)

        xold = xnew
        k += 1

    return xold, output

# Application phase for newton
x0_new = 1.0
min_new, results_new = newton(df1, d2f1, x0_new, 0.05, 20)
columns_new = ["Iteration k", "x_k", "f(x_k)", "f'(x_k)", "f''(x_k)"]
newton_results = pd.DataFrame(results_new, columns = columns_new)
print("=======================Newton's Method========================")
print(newton_results)
print("============================================================")

print("***************************************************************************************************")
print("***************************************Exercise 2**************************************************")
print("***************************************************************************************************")      

# Define function of exercise 2
def f2(x):
    return 2 * np.exp(-x) + np.log(x)

# Application phase for golden section
a0_2, b0_2 = 2.0, 3.0
rho = (3 - np.sqrt(5)) / 2
tol = 0.05
NMAX = 20

min_gs_2, results_gs_2 = golden_section(f2, a0_2, b0_2, rho, tol, NMAX)

columns_2 = ["Iteration k", "a_k", "b_k", "x_k", "f(a_k)", "f(x_k)", "f(b_k)", "Adjusted Interval"]
golden_sec_res_2 = pd.DataFrame(results_gs_2, columns=columns_2)
print("==============================Golden Section=================================")
print(golden_sec_res_2)
print("=============================================================================")


# In[2]:


# tem3214, Δέσποινα Παρασκευή Μανωλεδάκη
#---------------------------------------------------------------------------------------------------------------------------
# Exercise 3
#---------------------------------------------------------------------------------------------------------------------------
# Import libraries
#---------------------------------------------------------------------------------------------------------------------------
import numpy as np
#---------------------------------------------------------------------------------------------------------------------------
print("================================Exercise 3=====================================")
print("===============================================================================")

# Initial values
xk = np.array([1.0, 1.0])
dk= np.array([-3.0, -1.0])
eps = 1e-3
ak = 0.1

# Function and Gradient
def f(x):
    return x[0]**4 + x[0]**2 + x[1]**2

def grad_f(x):
    return np.array([4*x[0]**3 + 2*x[0], 2*x[1]])

# Calculate φ(0), φ(1), φ'(0)
phi0 = f(xk)
phi_der0 = np.dot(grad_f(xk), dk)
phi1 = f(xk + dk)

# Check Armijo condition
armijo_cond = phi0 + eps * phi_der0
print(f"φ_κ(0) + eps * φ'_κ(0) = {armijo_cond}")
print(f"φ_κ(1)= {phi1}")
if phi1 > armijo_cond:
    print("Armijo condition is not satisfied.")
    print("We find an other a_hat")

    # Minimizer of f
    a_hat = -phi_der0 / (2 * (phi1 - phi0 - phi_der0))
    print(f"New alpha_hat = {a_hat:.4f}")

    # Lower bound
    if a_hat < 0.1:
        a_k = 0.1
        print("a_hat < 0.1, setting a_k = 0.1")
    else:
        a_k = a_hat
        print(f"Final a_k: {a_k:.4f}")





