# TP7 — Apprentissage contrastif et recherche d'images

## Exercice 0 — Mise en place

- PyTorch : 2.5.1+cu121
- torchvision : 0.20.1+cu121
- TensorBoard : 2.20.0
- GPU : NVIDIA H100 NVL (100 Go), compatible bf16.

La version de PyTorch est inférieure au minimum demandé (2.6), mais le test de l'environnement s'est déroulé sans erreur.

## Exercice 1 — Pré-entraînement SimCLR sans étiquettes

### Question 1 — Test de la perte NT-Xent

| Cas | Perte |
|---|---:|
| Deux vues identiques | 1,5690 |
| Vues indépendantes | 6,3559 |
| Toutes les vues égales | 6,2364 |

Pour deux vues identiques, la similarité entre les positifs est maximale, ce qui explique la faible perte. Pour des vues indépendantes, les positifs ne se distinguent pas des négatifs. Lorsque toutes les vues sont égales, toutes les similarités sont identiques et la perte vaut log(511) ≈ 6,2364.

La perte initiale de notre entraînement est de 6,900, proche de log(1023) ≈ 6,9305, car le réseau n'a pas encore appris à distinguer les positifs des négatifs.

### Question 2 — Dimensions et consommation mémoire

Pour N = 512, la matrice des logits est de taille 1024 × 1024. Chaque ancre possède un positif et 1022 négatifs.

En fp32, cette matrice occupe 1024 × 1024 × 4 octets, soit 4 Mio, environ 0,16 % du pic mémoire mesuré (2,64 Go). L'essentiel de la mémoire est utilisé par les activations du ResNet-18, les paramètres, les gradients et les états de l'optimiseur.

### Question 3 — Évolution de la perte et du k-NN

![Évolution de la perte SimCLR](loss_simclr.png)

![Évolution de la précision k-NN](knn_simclr.png)

La perte diminue de 5,4666 à 3,0817 et la précision k-NN passe de 61,77 % à l'époque 5 à 77,85 % à l'époque 30. Les deux métriques continuent de s'améliorer en fin d'entraînement.

### Question 4 — Faux négatifs

CIFAR-10 contient 10 classes équilibrées. Environ 10 % des négatifs appartiennent donc à la même classe que l'ancre, soit 102 vues parmi les 1022 négatifs.

La perte contrastive cherche à éloigner ces images alors qu'elles sont proches sémantiquement. Sans étiquettes, SimCLR ne peut pas identifier ces faux négatifs.

### Question 5 — Masquage de la diagonale

La similarité cosinus d'un embedding avec lui-même vaut 1. Sans masquage, un terme exp(1/τ) serait ajouté au dénominateur de la perte.

Ce terme augmente la perte sans apporter de gradient direct, puisque cette similarité est constante. Il modifie aussi la pondération des gradients des autres similarités.

## Exercice 2 — Évaluation des représentations

### Question 1 — Comparaison avec 100 % des étiquettes

| Encodeur | k-NN (%) | Sonde linéaire (%) |
|---|---:|---:|
| Aléatoire | 38,98 | 42,63 |
| Enseignant (10 époques) | 66,87 | 73,18 |
| Enseignant (25 époques) | 70,30 | 75,91 |
| Notre SimCLR (30 époques) | 77,86 | 80,27 |
| Enseignant (50 époques) | 72,66 | 76,98 |
| Enseignant (100 époques) | 71,39 | 77,44 |
| Enseignant (200 époques) | 75,01 | 79,62 |
| Enseignant (500 époques) | 87,55 | 88,85 |
| Supervisé (30 époques) | 92,55 | 92,49 |

La tête de classification du modèle supervisé atteint 92,48 %.

### Question 2 — Influence du nombre d'époques

![Évaluation des représentations SimCLR](eval_simclr.png)

Entre 10 et 500 époques, la précision de la sonde passe de 73,18 % à 88,85 %. Le k-NN progresse également, malgré une baisse entre 50 et 100 époques.

Notre entraînement de 30 époques dépasse le checkpoint de l'enseignant à 25 époques (80,27 % contre 75,91 %). Notre taux d'apprentissage termine sa décroissance cosinus après 30 époques, alors que celui de l'enseignant reste élevé à l'époque 25.

Le gain entre 200 et 500 époques montre qu'un entraînement court ne permet pas d'exploiter pleinement SimCLR.

### Question 3 — Comparaison des espaces h et z

| Modèle | Étiquettes | Sonde sur h (%) | Sonde sur z (%) |
|---|---:|---:|---:|
| Notre SimCLR | 100 % | 80,27 | 75,92 |
| Notre SimCLR | 10 % | 77,13 | 73,93 |
| Notre SimCLR | 1 % | 67,50 | 66,01 |
| Enseignant (500 époques) | 10 % | 87,35 | 86,41 |
| Enseignant (500 époques) | 1 % | 80,72 | 79,61 |

La sonde sur h est meilleure dans tous les cas mesurés, conformément à l'article SimCLR. La tête de projection adapte z à la perte contrastive et peut éliminer des informations utiles à la classification.

### Question 4 — Comparaison à budget égal

| Budget | SimCLR | Supervisé |
|---|---:|---:|
| Époques | 30 | 30 |
| Images traitées à l'entraînement | 2 979 840 | 1 500 000 |
| Durée mesurée | 10,5 min | 3,8 min |

À nombre d'époques égal, SimCLR traite presque deux fois plus d'images à cause des deux vues. En nombre d'images traitées, 15 époques de SimCLR correspondent donc approximativement à 30 époques supervisées.

SimCLR prend 2,76 fois plus de temps. La comparaison reste indicative, car les GPU sont différents (H100 et L4) et les durées incluent les évaluations intermédiaires.

### Question 5 — Influence de la quantité d'étiquettes

| Modèle | Étiquettes | Sonde linéaire (%) |
|---|---:|---:|
| Supervisé entraîné avec 10 % | 10 % | 66,19 |
| Enseignant (500 époques) | 10 % | 87,35 |
| Enseignant (500 époques) | 1 % | 80,72 |

Avec 10 % des étiquettes, SimCLR dépasse le supervisé de 21,16 points. Même avec seulement 1 % des étiquettes, il reste meilleur de 14,53 points que le supervisé entraîné avec 10 %.

Le pré-entraînement auto-supervisé permet donc de réduire le besoin en données annotées.

### Question 6 — Encodeur aléatoire

L'encodeur aléatoire atteint 38,98 % en k-NN et 42,63 % avec la sonde linéaire, contre 10 % pour le hasard.

Même sans apprentissage, les convolutions conservent certaines informations sur les couleurs, les textures et les structures locales que la sonde peut exploiter.

## Exercice 3 — Température et augmentations

### Question 1 — Résultats des six expériences

Les six entraînements utilisent 10 époques, un batch de 256 et la graine 0.

| Expérience | Température | k-NN (%) | Alignement | Uniformité | Perte finale |
|---|---:|---:|---:|---:|---:|
| abl-ref | 0,2 | 70,48 | 0,3574 | -3,7003 | 2,6940 |
| abl-tau005 | 0,05 | 67,14 | 0,3722 | -3,4364 | 0,7263 |
| abl-tau05 | 0,5 | 67,14 | 0,2784 | -3,2882 | 4,6801 |
| abl-tau1 | 1,0 | 62,23 | 0,2409 | -2,8030 | 5,4323 |
| abl-nocolor | 0,2 | 45,54 | 0,1593 | -3,8420 | 2,0172 |
| abl-nocrop | 0,2 | 43,16 | 0,0205 | -3,9253 | 1,6038 |

### Question 2 — Effet de la température

La température de 0,2 donne la meilleure précision k-NN (70,48 %).

Une température faible donne plus de poids aux négatifs difficiles, au risque de pénaliser davantage les faux négatifs. Une température élevée réduit l'importance relative des négatifs difficiles.

La température modifie l'échelle des logits. Les pertes ne sont donc pas directement comparables : avec τ = 0,05, la perte est de 0,7263 contre 2,6940 pour τ = 0,2, mais la précision k-NN est inférieure.

### Question 3 — Effet des augmentations

Sans distorsion de couleur, la précision baisse de 24,94 points. Le réseau peut reconnaître deux vues d'une image à partir de leurs couleurs ou de leurs histogrammes plutôt que de leur contenu.

Sans recadrage, la baisse atteint 27,32 points. Les deux vues conservent les mêmes structures spatiales, ce qui facilite leur rapprochement sans nécessiter l'apprentissage de caractéristiques sémantiques.

Dans les deux cas, l'alignement et l'uniformité s'améliorent malgré la baisse du k-NN. Ces métriques ne garantissent donc pas la qualité sémantique des représentations.

### Question 4 — Généralisation à 500 époques

Les résultats à 10 époques ne garantissent pas le même classement à 500 époques.

Il faudrait répéter les six expériences sur 500 époques dans les mêmes conditions. Les six runs actuels totalisent 18,3 minutes. En supposant un coût proportionnel au nombre d'époques, cela représenterait environ 18,3 × 50 = 915 minutes, soit 15 h 15 pour une graine.

### Question 5 — Taille du batch et accumulation de gradients

| Expérience | Batch | Accumulation | Batch effectif | Négatifs | k-NN (%) |
|---|---:|---:|---:|---:|---:|
| abl-b64 | 64 | 1 | 64 | 126 | 70,34 |
| abl-b64-acc4 | 64 | 4 | 256 | 126 | 69,36 |
| abl-ref | 256 | 1 | 256 | 510 | 70,48 |

Le batch de 64 obtient une précision proche de celle du batch de 256. L'accumulation ne l'améliore pas dans notre expérience.

InfoNCE est calculée séparément sur chaque micro-batch. Même avec une accumulation de 4, chaque ancre ne voit que 126 négatifs au lieu de 510. L'accumulation ne remplace donc pas un vrai grand batch.

Le taux d'apprentissage et le nombre de mises à jour diffèrent également entre certaines configurations. De plus, le code fourni ne traite pas séparément le dernier micro-batch des 781 micro-batchs lorsque l'accumulation vaut 4.

### Question 6 — Durée d'une époque

| Expérience | epoch_s (s) |
|---|---:|
| abl-ref | 14,3 |
| abl-tau005 | 23,9 |
| abl-tau05 | 14,5 |
| abl-tau1 | 21,5 |
| abl-nocolor | 9,2 |
| abl-nocrop | 12,5 |
| abl-b64 | 19,7 |
| abl-b64-acc4 | 24,9 |

Sans distorsion de couleur, la durée passe de 14,3 à 9,2 secondes, et sans recadrage à 12,5 secondes.

Ces augmentations sont réalisées sur le CPU par les DataLoaders. Leur suppression réduit le temps de préparation des données, ce qui suggère que le CPU peut limiter l'alimentation du GPU.

Les variations entre les runs utilisant les mêmes augmentations montrent toutefois que les conditions d'exécution influencent aussi les mesures.
