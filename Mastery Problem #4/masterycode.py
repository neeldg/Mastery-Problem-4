import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Path / reading of csv file
df = pd.read_csv("Neel_Dutta_Gupta_michaelis_menten_data.csv")

# Values from the csv file
S = df["substrate_mM"].values             
v = df["initial_rate_uM_per_min"].values   

# The literature values
Vmax_lit = 90.0  
Km_lit   = 0.05  

# Michaelis menten equation

def michaelis_menten(S, Vmax, Km):
    return (Vmax * S) / (Km + S)

# Smoothing
S_smooth = np.linspace(0.01, 5.0, 200)
v_lit = michaelis_menten(S_smooth, Vmax_lit, Km_lit)


# Nonlinear Michaelis–Menten fit

p0 = [Vmax_lit, Km_lit] 
popt, pcov = curve_fit(michaelis_menten, S, v, p0=p0, bounds=(0, np.inf))
Vmax_fit, Km_fit = popt

# Curve prediction (this value is based fit model)
v_fit_smooth = michaelis_menten(S_smooth, Vmax_fit, Km_fit)
v_fit_points = michaelis_menten(S, Vmax_fit, Km_fit)

# R^2 for nonlinear fit
ss_res = np.sum((v - v_fit_points) ** 2)
ss_tot = np.sum((v - np.mean(v)) ** 2)
r2_nonlinear = 1 - ss_res / ss_tot

print("Nonlinear Michaelis–Menten fit")
print(f"Vmax = {Vmax_fit:.2f} μM/min")
print(f"Km   = {Km_fit:.3f} mM")
print(f"R^2  = {r2_nonlinear:.4f}")

# 4. Michaelis–Menten plot

plt.figure()
plt.title("AChE Michaelis–Menten Plot (Neel Dutta Gupta)")
plt.xlabel("[ATCh] (mM)")
plt.ylabel("Initial rate (uM TNB/min)")

# Uninhibited model
plt.plot(S_smooth, v_lit, "g--", label="Literature values)")

# Nonlinear fit
plt.plot(S_smooth, v_fit_smooth, "b-", label="Dataset values)")

# Experimental data
plt.plot(S, v, "ko", label="Experimental data")

plt.legend()
plt.tight_layout()
plt.show()


# Lineweaver–Burk analysis

x = 1.0 / S   
y = 1.0 / v   

# Linear regression
m, b = np.polyfit(x, y, 1)
y_fit_LB = m * x + b

# Conversion back Vmax, Km
Vmax_LB = 1.0 / b
Km_LB   = m / b

# R^2 for LB fit
ss_res_LB = np.sum((y - y_fit_LB) ** 2)
ss_tot_LB = np.sum((y - np.mean(y)) ** 2)
r2_LB = 1 - ss_res_LB / ss_tot_LB

print("\nLineweaver–Burk fit")
print(f"slope (Km/Vmax)    = {m:.6f}")
print(f"intercept (1/Vmax) = {b:.6f}")
print(f"Vmax = {Vmax_LB:.2f} μM/min")
print(f"Km   = {Km_LB:.3f} mM")
print(f"R^2  = {r2_LB:.4f}")

# 6. Lineweaver–Burk plot

plt.figure()
plt.title("Lineweaver–Burk Plot (Neel Dutta Gupta)")
plt.xlabel("1 / [ATCh] (1/mM)")
plt.ylabel("1 / rate (min/uM)")

# predicting uninhibited line from values
x_smooth = np.linspace(min(x)*0.9, max(x)*1.1, 200)
m_lit = Km_lit / Vmax_lit
b_lit = 1.0 / Vmax_lit
y_lit = m_lit * x_smooth + b_lit

plt.plot(x_smooth, y_lit, "g--", label="Literature")
plt.plot(x, y_fit_LB, "b-", label="Linear fit")
plt.plot(x, y, "ko", label="Experimental points")

plt.legend()
plt.tight_layout()
plt.show()
