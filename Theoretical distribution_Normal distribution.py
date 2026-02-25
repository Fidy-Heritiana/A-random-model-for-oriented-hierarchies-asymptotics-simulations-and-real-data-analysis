import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Model Parameters
n = 10000          # Size n (large enough to observe convergence)
c = 1.5            # Your constant c
nb_simu = 10000    # Number of draws of K_n to plot the histogram
# 1. Calculation of Theoretical Moments
esperance = c * (n**(3/5))
variance = c * (n**(3/5))
ecart_type = np.sqrt(variance)

# 2. Simulation of K_n 
# (Here we simulate using a Poisson distribution because E[K_n] = Var[K_n], which corresponds to the model

kn_samples = np.random.poisson(esperance, nb_simu)

# 3. Normalization (Centering and Scaling)
# Zn = (Kn - E[Kn]) / sigma
zn_samples = (kn_samples - esperance) / ecart_type

# 4. Visualization
plt.figure(figsize=(10, 6))

# Histogram of the Simulated Data (Normalized to Obtain a Density)
plt.hist(zn_samples, bins=50, density=True, alpha=0.6, color='skyblue', label='Simulations of $Z_n$')

# Curve of the Theoretical Normal Distribution N(0,1)
x = np.linspace(-4, 4, 100)
plt.plot(x, norm.pdf(x, 0, 1), 'r-', lw=2, label='Theoretical Normal Distribution $\mathcal{N}(0,1)$')

#plt.title(f'Convergence of $K_n$ to the Normal Distribution (n={n})')
plt.xlabel('$Z_n = (K_n - E[K_n]) / \sigma_n$')
plt.ylabel('Density of probability')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("loi_normale.pdf", dpi=300)
plt.show()

