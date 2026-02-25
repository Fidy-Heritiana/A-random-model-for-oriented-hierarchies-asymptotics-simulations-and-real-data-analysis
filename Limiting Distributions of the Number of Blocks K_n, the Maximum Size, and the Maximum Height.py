import random
import math
import numpy as np
import matplotlib.pyplot as plt

def catalan(n):
    return math.comb(2*n, n) // (n + 1)

def generer_arbre_planaire(elements):
    m = len(elements)
    if m == 1:
        return elements[0]   # leaf

    r = random.random()
    seuil = 0
    C = catalan(m - 1)

    for k in range(1, m):
        prob = catalan(k-1) * catalan(m-k-1) / C
        seuil += prob
        if r <= seuil:
            return (
                generer_arbre_planaire(elements[:k]),
                generer_arbre_planaire(elements[k:])
            )

def generer_foret_ewens_catalan(n, theta):
    tables = [[1]]
    for i in range(2, n + 1):
        if random.random() < theta / (theta + i - 1):
            tables.append([i])
        else:
            target = random.randint(1, i - 1)
            s = 0
            for t in tables:
                s += len(t)
                if target <= s:
                    t.append(i)
                    break

    foret = []
    for t in tables:
        t.sort()
        foret.append(generer_arbre_planaire(t))
    return foret

def taille(arbre):
    if isinstance(arbre, int):
        return 1
    g, d = arbre
    return taille(g) + taille(d)

def hauteur(arbre):
    if isinstance(arbre, int):
        return 0
    g, d = arbre
    return 1 + max(hauteur(g), hauteur(d))

def mesures_foret(H):
    K = len(H)
    tailles = [taille(a) for a in H]
    hauteurs = [hauteur(a) for a in H]
    return K, max(tailles), max(hauteurs)

def simulation_ewens(n, theta, M=1000):
    Ks = []
    Tmax = []
    Hmax = []

    for _ in range(M):
        H = generer_foret_ewens_catalan(n, theta)
        K, tmax, hmax = mesures_foret(H)
        Ks.append(K)
        Tmax.append(tmax)
        Hmax.append(hmax)

    return np.array(Ks), np.array(Tmax), np.array(Hmax)

def quantiles(x):
    return np.percentile(x, [5, 50, 95])

n = 75
theta = 8.401173126799346
M = 10000

Ks, Tmax, Hmax = simulation_ewens(n, theta, M)

print("K_n quantiles :", quantiles(Ks))
print("Taille max quantiles :", quantiles(Tmax))
print("Hauteur max quantiles :", quantiles(Hmax))

#Distribution of the Number of Blocks (Ewens)

plt.hist(Ks, bins=20, density=True, alpha=0.7)
plt.axvline(np.mean(Ks), linestyle="--")
#plt.title("Distribution of the Number of Blocks (Ewens)")
plt.xlabel("K_n")
plt.ylabel("density")
plt.grid(True)
plt.savefig("blocs.pdf",dpi=300)
plt.show()

#Distribution of the Maximum Block Size

plt.hist(Tmax, bins=20, density=True, alpha=0.7)
#plt.title("Distribution of the Maximum Block Size")
plt.xlabel("Maximal Size")
plt.ylabel("density")
plt.savefig("taille.pdf",dpi=300)
plt.show()

#Distribution of the Maximum Height

plt.hist(Hmax, bins=20, density=True, alpha=0.7)
#plt.title("Distribution of the Maximum Height")
plt.xlabel("Maximal Height")
plt.ylabel("density")
plt.savefig("hauteur.pdf",dpi=300)
plt.show()

#Comparison of Results: Theoretical, Simulated, and Real

K_reel = 21
Mmax_reel = 12
Hmax_reel = 7

# -----------------------------
# Parameter
# -----------------------------
theta = 8.401173126799346
n_vals = 75

C = theta**(2/5)
S = theta**(-2/5)

# -----------------------------
# Theory
# -----------------------------
K_theorique = C * (n_vals**(3/5))
Mmax_theorique = S * (n_vals**(2/5)) * math.log(n_vals)
Hmax_theorique = (n_vals**(1/5)) * math.sqrt(math.log(n_vals))

theorique = [K_theorique, Mmax_theorique, Hmax_theorique]

# -----------------------------
# Simulations (quantiles)
# -----------------------------
labels = ["$K_n$", "Maximal Height", "Maximal Size"]

reel = [K_reel, Mmax_reel, Hmax_reel]

q5  = [quantiles(Ks)[0], quantiles(Tmax)[0], quantiles(Hmax)[0]]
q50 = [quantiles(Ks)[1], quantiles(Tmax)[1], quantiles(Hmax)[1]]
q95 = [quantiles(Ks)[2], quantiles(Tmax)[2], quantiles(Hmax)[2]]

x = np.arange(3)

# -----------------------------
# Graph
# -----------------------------

# Simulation: Median + 5–95% Interval
plt.errorbar(
    x,
    q50,
    yerr=[np.array(q50)-np.array(q5),
          np.array(q95)-np.array(q50)],
    fmt='o',
    capsize=5,
    label="Simulation (5–95%)"
)
print('K_theorique', K_theorique, 'Mmax_theorique', Mmax_theorique, 'Hmax_theorique', Hmax_theorique)
# Real Data
plt.scatter(x, reel, marker='s', label="Real data")

# Théorie asymptotique
plt.scatter(x, theorique, marker='^', label="Asymptotic theory")

plt.xticks(x, labels)
plt.legend()
plt.grid()

plt.savefig("comparaison.pdf", dpi=300)
plt.show()
