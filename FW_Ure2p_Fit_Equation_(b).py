import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

plt.rcParams.update({
    'font.family': 'Arial',      
    'font.size': 8,            
    'axes.linewidth': 0.75,      
    'lines.linewidth': 1.0,      
    'xtick.major.width': 0.75,   
    'ytick.major.width': 0.75,
    'xtick.direction': 'in',
    'ytick.direction': 'in'
})

#This is the equation A) 2)part b) Ir(0) nanocluster formation from Murielle's email
def logistic_exact(t, N0, K, r):
    return (N0 * K) / ((K - N0) * np.exp(-r * t) + N0) 

#This is our data
time = np.array([0,0.536585,0.97561,1.5122,2,2.4878,
3.02439,3.5122,4,4.53659,5.02439,5.5122,6,6.4878,7.02439,7.46341,8,8.53659,
9.02439,9.5122,10.0488,10.5366,11.0244])

Nt = np.array([2.45902,1.96721,1.96721,2.45902,2.45902,2.95082,4.91803,
7.86885,15.7377,19.6721,27.541,33.9344,39.8361,44.2623,49.1803,53.6066,
57.0492,57.541,56.0656,60.4918,56.0656,57.0492,59.5082])


#Some guesses 
N0_guess = max(min(Nt), 1e-6)  #avoding zero
K_guess = max(Nt)
r_guess = 1.0

initial_guess = [N0_guess, K_guess, r_guess]

#The first iteration gave me unreasonable estimates so I decided to bound them right here
bounds = ([0, 0, 0], [10*K_guess, 10*K_guess, 100])

#Fitting to the model
params, _ = curve_fit(logistic_exact, time, Nt, p0=initial_guess, bounds=bounds)
N0_fit, K_fit, r_fit = params


#Plotting the graphs
t_fine = np.linspace(min(time), max(time), 500)
Nt_fit = logistic_exact(t_fine, N0_fit, K_fit, r_fit)

# Compute model predictions at data points
Nt_pred = logistic_exact(time, N0_fit, K_fit, r_fit)

# Calculate residuals and residual sum of squares
residuals = Nt - Nt_pred
rss = np.sum(residuals**2)

print("Residual sum of squares (RSS):", rss)


# Plot
fig, ax = plt.subplots(figsize=(3.33, 2.5))
ax.scatter(time, Nt, label='Data', s=10, facecolors='none', edgecolors='#658d1b')
ax.plot(t_fine, Nt_fit, color='#e57200', label='Logistic fit', linestyle='--', linewidth=1.5)

ax.set_xlabel('Time (h)', fontsize=8)
ax.set_ylabel('ThT fluorescence, a.u', fontsize=8)
ax.legend(frameon=False, fontsize=7, handlelength=2)
ax.tick_params(labelsize=7)
ax.grid(False)

plt.tight_layout()
plt.show()


'''

plt.figure(figsize=(8, 5))
plt.scatter(time, Nt, color='black', label='Data', s=10)
plt.plot(t_fine, Nt_fit, color='purple', label='Logistic Fit', linewidth=2)
plt.xlabel('Time (h)')
plt.ylabel('N(t) (M)')
plt.title('Logistic Fit Using Ure2p Protein Aggregation Equation')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("Fitted parameters:")
print(f"N0 = {N0_fit:.6f}")
print(f"K  = {K_fit:.6f}")
print(f"r  = {r_fit:.6f}")
'''