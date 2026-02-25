import numpy as np
import matplotlib.pyplot as plt
from math import gamma
from scipy.special import gammaincc

# =====================================================
#  Parameters of the Asymptotic Model
# =====================================================

C = 1.5                 # Constant
Ns = 10000  # Sizes to observe convergence
N_samples = 10000         # Number of simulated samples

# =====================================================
#  Asymptotic CDF Function
# =====================================================

def asymptotic_cdf(m, n):
    epsilon = n**(-2/5)
    x = m * epsilon

    # Upper Incomplete Gamma:
    # gammaincc(a,x) = Γ(a,x)/Γ(a)
    Gamma_upper = gammaincc(1.5, x) * gamma(1.5)

    return np.exp(-C * n**(3/5) * Gamma_upper)

# =====================================================
#  Numerical Inversion of the CDF (Bisection Method)
# =====================================================

def inverse_cdf(u, n, m_min=1, m_max=60000, tol=1e-6):
    lo, hi = m_min, m_max
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if asymptotic_cdf(mid, n) < u:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

# =====================================================
#  Simulation for Multiple n
# =====================================================

plt.figure()

n = Ns

epsilon = n**(-2/5)

# Sample Generation
u = np.random.rand(N_samples)
samples = np.array([inverse_cdf(ui, n) for ui in u])

    # -------------------------------
    # Theoretical Gumbel Centering
    # X_n = ε_n M_n − (3/5) log n
    # -------------------------------
X = epsilon * samples - (3/5)*np.log(n)

    # Normalized Histogram
plt.hist(X, bins=30, density=True, alpha=0.4, label=f"n = {n}")

# =====================================================
#  Theoretical Gumbel Density
# =====================================================

x_vals = np.linspace(-4, 6, 10000)
gumbel_pdf = np.exp(-(x_vals + np.exp(-x_vals)))

plt.plot(x_vals, gumbel_pdf, linewidth=2,
         label="Gumbel Density")

#plt.xlabel(r"$x = \epsilon_n M_n - \frac{3}{5}\log n$")
plt.ylabel("density")
#plt.title("Convergence of the Maximum to the Gumbel Distribution")
plt.legend()
plt.savefig("Theoretical_Maximum_Size.pdf", dpi=300)
plt.show()

u = np.random.rand(N_samples)
M_samples = np.array([inverse_cdf(ui, n) for ui in u])
H_samples = 2 * np.sqrt(pi * M_samples)
scale = n**(1/5) * np.sqrt(np.log(n))
Y = H_samples / scale
plt.figure(figsize=(7,5))

plt.hist(Y, bins=40, density=True, alpha=0.5,
         label="n=10000")
plt.ylabel("density")
plt.legend()

plt.savefig("Theoretical_Maximum_Height.pdf", dpi=300)
plt.show()
