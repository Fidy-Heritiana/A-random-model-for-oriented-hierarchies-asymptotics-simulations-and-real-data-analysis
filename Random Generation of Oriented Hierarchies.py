import random
import math

def catalan(n):
    return math.comb(2 * n, n) // (n + 1)

def generer_arbre_planaire(elements):
    m = len(elements)

    if m == 1:
        return elements[0]   # leaf

    r = random.random()
    seuil = 0
    c_total = catalan(m - 1)

    for k in range(1, m):
        prob = (catalan(k - 1) * catalan(m - k - 1)) / c_total
        seuil += prob

        if r <= seuil:
            gauche = elements[:k]
            droite = elements[k:]
            return (
                generer_arbre_planaire(gauche),
                generer_arbre_planaire(droite)
            )
def generer_foret_ewens_catalan(n, theta):
    # 1. Chinese Restaurant Process (Ewens)
    tables = [[1]]

    for i in range(2, n + 1):
        if random.random() < theta / (theta + i - 1):
            tables.append([i])
        else:
            target = random.randint(1, i - 1)
            cumul = 0
            for t in tables:
                cumul += len(t)
                if target <= cumul:
                    t.append(i)
                    break

    # 2. Construction of Planar Binary Trees
    foret = []
    for t in tables:
        t.sort()  # planar order of the leaves
        foret.append(generer_arbre_planaire(t))

    return foret

def taille(arbre):
    if isinstance(arbre, int):
        return 1
    gauche, droite = arbre
    return taille(gauche) + taille(droite)

def hauteur(arbre):
    if isinstance(arbre, int):
        return 0
    gauche, droite = arbre
    return 1 + max(hauteur(gauche), hauteur(droite))

debut = time.perf_counter()

H = generer_foret_ewens_catalan(75, 19.276033422422245)

fin = time.perf_counter()

print("\nNombre de blocs :", len(H))
print("Tailles :", [taille(a) for a in H])
print("Hauteur max :", max(hauteur(a) for a in H))
print("\nForêt générée :")
for arbre in H:
    print(arbre)
