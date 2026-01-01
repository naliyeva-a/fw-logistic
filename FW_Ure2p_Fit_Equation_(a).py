import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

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

A0 = 60  # fixed value from data

def fw_model(t, k1, k2):
    exponent = (k1 + k2 * A0) * t
    numerator = k1 + k2 * A0
    denominator = k2 * A0 + k1 * np.exp(exponent)
    return A0 * (1-(numerator / denominator))

time = np.array([0,0.536585,0.97561,1.5122,2,2.4878,
3.02439,3.5122,4,4.53659,5.02439,5.5122,6,6.4878,7.02439,7.46341,8,8.53659,
9.02439,9.5122,10.0488,10.5366,11.0244])

Bt = np.array([2.45902,1.96721,1.96721,2.45902,2.45902,2.95082,4.91803,
7.86885,15.7377,19.6721,27.541,33.9344,39.8361,44.2623,49.1803,53.6066,
57.0492,57.541,56.0656,60.4918,56.0656,57.0492,59.5082])

params, _ = curve_fit(fw_model, time, Bt, p0=[0.001, 0.1], bounds=([1e-6, 1e-3], [1.0, 10.0]))
k1, k2 = params



Bt_fit = fw_model(time, k1, k2)

residuals = Bt - Bt_fit
rss = np.sum(residuals**2)

print("(RSS):", rss)

ig, ax = plt.subplots(figsize=(3.33, 2.5))  # single column size ~3.33 in wide
ax.scatter(time, Bt, color='#658d1b', label='Data', s=10, facecolors='none', edgecolors='#658d1b')
ax.plot(time, Bt_fit, color='#e57200', label='FW $[B_t]$ fit', linestyle='--', linewidth=1.5)

ax.set_xlabel('Time (h)', fontsize=8)
ax.set_ylabel('ThT fluorescence, a.u', fontsize=8)
ax.legend(frameon=False, fontsize=7, handlelength=2)
ax.tick_params(labelsize=7)


ax.grid(False)

# Tight layout to minimize white space
plt.tight_layout()
plt.show()


'''
plt.figure(figsize=(8,5))
plt.scatter(time, Bt, color='black', label='Data', s=10)
plt.plot(time, Bt_fit, color='purple', label='Fit', linewidth=2)
plt.xlabel('Time (h)')
plt.ylabel('[B](t) (M)')
plt.title('Finke-Watzky Fit Using Ure2p Protein Aggregation Equation')
plt.legend()
plt.grid(True)
plt.show()
'''
print(f"k1={k1:.6f}, k2={k2:.6f}")

