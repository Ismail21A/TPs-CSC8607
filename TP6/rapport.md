# TP6 — Accélérer un ResNet

## Exercice 0 : Mise en place

**Q1.**

```text
Machine        : arcadia-slurm-node-3
Python         : 3.10.22
torch          : 2.14.1+cu130 (CUDA 13.0)
torchvision    : 0.29.2+cu132
torchao        : 0.18.0
CPU alloués    : 4  (x86_64)
Drapeaux CPU   : avx512f, avx512_vnni, avx512_bf16
gcc            : /usr/bin/gcc
GPU            : NVIDIA H100 NVL
Mémoire GPU    : 95321 Mio au total, 94795 Mio libres
bf16 supporté  : True
Données raw    : /mnt/ssd/imagenet/2012 -> (12894, 500) images (train, val)
Données small  : /tmp/iabid/tp6/imagenet10_256 -> (12894, 500) images (train, val)
Poids ResNet-50 pré-entraînés : OK
```

Le GPU alloué est un H100 entier (95 Go), pas un MIG : sur le cluster, les H100 n'étaient pas découpées.

**Q2.** Avec 4 CPU, on peut avoir au plus 3 workers, car le processus principal garde un cœur. Le décodage des JPEG se fait sur le CPU, donc je m'attends à ce que le chargement des images devienne le goulot dès que le GPU ira vite, surtout qu'ici on a un H100 entier.

## Exercice 1 : Mesure de référence

**Q1.**

| Mesure | Débit | Pic mémoire | Temps d'une époque |
|---|---|---|---|
| ref-synth | 738,6 img/s | 5,95 Go | – |
| ref-raw | 728,1 img/s | 5,95 Go | 19,7 s |

**Q2.** Poids (94 Mo) + gradients (94 Mo) + états d'AdamW (188 Mo) = 0,38 Go. Activations : 84 Mo × 64 = 5,38 Go. Total ≈ 5,8 Go, pour 5,95 Go mesurés, soit environ 3 % d'écart. La différence vient des tampons de travail de cuDNN et des tenseurs temporaires.

**Q3.** L'appel rend la main après 22,5 ms, mais le pas ne finit qu'après 85,9 ms. Le CPU lance les noyaux puis continue, et le GPU les exécute après. Sans `synchronize()`, on ne mesure que le lancement : on trouverait 64 / 0,0225 ≈ 2 800 img/s, presque 4 fois trop.

**Q4.** 1 128 en fp32, et non 120. Le cours parle d'un MIG de 12 Go, alors que nous avons un H100 entier de 100 Go. Avec 84 Mo par image, (100 − 0,4) / 0,084 ≈ 1 180, proche de la mesure. Sur 12 Go, le même calcul donne environ 138, l'ordre de grandeur du cours.

**Q5.** ref-raw (728) est presque égal à ref-synth (739) : en fp32 le GPU est lent, et 3 workers arrivent à suivre. Mais l'époque de 19,7 s correspond à 653 img/s seulement : le débit médian cache quelques pas où le GPU attend les données. Le chargement est donc déjà presque à la limite.

## Exercice 2 : Chargement des données et profilage

**Q1.** `ex2.sh` a tourné deux fois (jobs 57523 et 57537), je donne les deux résultats.

| Configuration | Débit job 57523 (img/s) | Débit job 57537 (img/s) |
|---|---|---|
| raw-w0 | 210,7 | 159,9 |
| raw-w1 | 293,7 | 307,9 |
| raw-w2 | 669,0 | 678,7 |
| raw-w3 | 732,2 | 720,7 |
| raw-w3-nopin | 653,1 | 647,7 |
| small-w0 | 301,5 | 325,2 |
| small-w3 | 730,5 | 721,2 |

**Q2.** Le débit augmente avec le nombre de workers : environ 160 à 210 img/s avec 0 worker, 300 avec 1, 670 avec 2, et 720 à 730 avec 3, ce qui correspond au débit synthétique. À 3 workers, c'est le GPU qui limite. On ne peut pas dépasser 3 workers utiles, car le processus principal utilise déjà un des 4 CPU.

**Q3.** Sans `pin_memory`, on passe à 648 img/s au lieu de 721 (−10 %). `pin_memory` place les batchs dans une mémoire « verrouillée » que le GPU peut lire directement, ce qui rend la copie vers le GPU asynchrone. Sans cette option, il y a une copie en plus, et elle bloque le processus principal.

**Q4.** Les images small sont déjà réduites (256 px de côté) : il y a moins de pixels à décoder et les fichiers sont plus petits. Le modèle voit presque les mêmes images, puisqu'on recadre ensuite à 224 px de toute façon. Seuls les petits recadrages sont un peu plus flous.

**Q5.** $1/D_{synth}$ = 1/738,6 = 1,35 ms.
- raw : $t_d$ = 1/210,7 − 1,35 ms ≈ 3,4 ms (4,9 ms dans le second run).
- small : $t_d$ = 1/301,5 − 1,35 ms ≈ 2,0 ms (1,7 ms dans le second run).

Un worker fournit donc environ 300 img/s en raw (raw-w1 le confirme) et 500 en small. Avec 3 workers, on peut espérer environ 900 img/s en raw et 1 500 en small. Si le GPU dépasse ces débits, 3 workers ne suffiront plus.

**Q6.**

![Trace raw-w3](captures/raw-w3.png)

![Trace small-w3](captures/small-w3.png)

Les deux traces sont **limitées par le calcul** :
- la ligne `stream 7` (GPU) est pleine : le GPU travaille environ 98 % du temps ;
- l'attente du DataLoader (`__next__`) dure moins de 0,1 ms par pas ;
- le CPU est en avance sur le GPU : sur la capture small-w3, le GPU fait `ProfilerStep#4` pendant que le CPU est déjà au #5.

Les noyaux les plus longs sont les convolutions.

**Q7.** Avec la meilleure configuration (3 workers et `pin_memory`), on atteint environ 98 % du débit synthétique (raw et small à 97,6 %).

## Exercice 3 : Précision mixte, channels_last et torch.compile

**Q1.** Job 57546.

| Configuration | Débit (img/s) | min–max | Mémoire (Go) | Compilation (s) |
|---|---|---|---|---|
| fp32-synthetic | 721,2 | 720,6–722,1 | 5,95 | – |
| tf32-synthetic | 1 646,7 | 1 640,6–1 671,4 | 5,93 | – |
| bf16-synthetic | 1 999,8 | 1 999,4–1 999,9 | 3,29 | – |
| bf16-cl-synthetic | 2 517,2 | 2 504,9–2 531,4 | 3,29 | – |
| bf16-cl-compile-synthetic | 3 770,5 | 3 546,9–3 803,9 | 3,07 | 57,8 |
| bf16-cl-raw-w1 | 250,0 | 237,9–261,3 | 3,29 | – |
| bf16-cl-compile-raw-w1 | 259,7 | 251,9–278,1 | 3,07 | 4,4 |
| bf16-cl-raw-w3 | 2 561,0 | 1 857,1–2 638,2 | 3,29 | – |
| bf16-cl-compile-raw-w3 | 1 388,0 | 693,6–2 333,7 | 3,07 | 4,9 |
| bf16-cl-small-w1 | 452,1 | 435,8–480,1 | 3,29 | – |
| bf16-cl-compile-small-w1 | 509,3 | 502,7–511,4 | 3,07 | 3,2 |
| bf16-cl-small-w3 | 1 611,1 | 1 217,1–2 491,8 | 3,29 | – |
| bf16-cl-compile-small-w3 | 2 526,7 | 2 226,8–2 720,6 | 3,07 | 3,5 |

**Q2.** 721,2 contre 738,6 img/s, soit 2,4 % d'écart pour la même configuration (jobs et nœuds différents). Dans un même job, les mesures varient d'environ 0,2 % seulement. Il faut donc comparer des mesures faites dans le même job : entre deux jobs, un écart de moins de 3 % ne veut rien dire.

**Q3.** Le gain total est de ×5,2.

| Étape | Gain |
|---|---|
| fp32 → TF32 | ×2,28 |
| → bf16 | ×1,21 |
| → channels_last | ×1,26 |
| → compile | ×1,50 |

- TF32 : les convolutions passent sur les Tensor Cores.
- bf16 : les Tensor Cores vont encore plus vite, et les données sont deux fois plus petites, donc il y a moins de trafic mémoire (3,29 Go au lieu de 5,95).
- channels_last : NHWC est le format natif des Tensor Cores, donc les transpositions autour des convolutions disparaissent.
- compile : les opérations simples (BatchNorm, ReLU, addition) sont fusionnées, ce qui fait moins de noyaux et moins d'accès mémoire.

**Q4.**
- **Avec 1 worker**, raw donne 250 à 260 img/s et small 452 à 509. Le worker unique limite tout, comme prévu à l'exercice 2 (environ 300 et 500 img/s).
- **Avec 3 workers**, les médianes sont incohérentes : 2 561 img/s en raw, alors que 3 workers ne décodent pas plus de 900 img/s environ, et les écarts min–max sont très grands. Les 3 workers livrent leurs batchs presque en même temps, donc beaucoup de pas n'attendent pas, et la médiane ne voit pas l'attente. En chronométrant une époque entière (deux mesures `--epoch` que j'ai ajoutées au début de `train.sh`, job 57550), on trouve le vrai débit : **650 img/s en raw** et **1 054 img/s en small**. Le goulot est donc toujours le chargement.
- **compile** n'apporte presque rien quand le chargement limite : +4 % en raw et +13 % en small à 1 worker. L'époque raw prend même 19,8 s, comme en fp32 (19,7 s).
- **La dispersion** est d'environ ±5 % à 1 worker, contre ±0,5 % en synthétique, car le débit dépend du CPU, partagé avec les autres jobs.
- **Amdahl** : on n'accélère que la partie GPU, donc le gain total est limité par le décodage des images.

**Q5.** On est déjà sur un H100 entier. Pour 3 770 img/s, avec 220 à 300 img/s par worker en raw et 370 à 500 en small, il faudrait environ 15 workers en raw et 8 à 10 en small. Les 30 cœurs d'un nœud suffiraient pour un job. Sur un MIG (1/7 du GPU), il ne faudrait qu'environ 540 img/s : c'est pour ce cas que le TP prévoit 4 CPU.

**Q6.** 57,8 s la première fois, puis 3 à 5 s : le cache de compilation est réutilisé. Compile fait gagner 25,4 − 17,0 = 8,45 ms par pas.
- Sans cache, il faut 57,8 s / 8,45 ms ≈ 6 800 pas pour l'amortir ;
- avec le cache, environ 400 à 600 pas.

Deux époques font 402 pas : ce n'est pas rentable sans cache, à peu près à l'équilibre avec. Et si le chargement limite, on ne gagne rien du tout.

**Q7.** 2 200 en bf16 contre 1 128 en fp32, soit ×1,95, proche du ×2 du cours (les activations passent sur 2 octets). C'est un peu moins parce que les poids, les gradients et les états d'AdamW restent en fp32.

**Q8.**

| Époque | Temps | Débit | Top-1 validation |
|---|---|---|---|
| 0 | 41,9 s | 307 img/s | 0,982 |
| 1 | 11,2 s | 1 147 img/s | 0,996 |

La première époque est plus lente parce qu'elle inclut la compilation (environ 30 s). Par rapport à ref-raw, la seconde époque va 19,7 / 11,2 = **×1,76** plus vite. C'est bien moins que ×5,2, parce que c'est le chargement des images qui limite. Le gain vient surtout du passage à small.

## Exercice 4 : DDP sur deux nœuds L4

**Q1.** NCCL utilise des sockets TCP (`Using network Socket`, interface `ens18`, pas d'InfiniBand). L'all-reduce de 102 Mo prend 876,8 ms : débit algorithmique 0,12 Go/s, débit par lien 0,12 Go/s. 0,12 × 8 ≈ 0,93 Gbit/s, donc c'est un lien **Ethernet 1 Gbit/s**.

**Q2.** Job 57548.

| Mesure | Temps par pas | Débit | S | E |
|---|---|---|---|---|
| l4-x1 | 137,6 ms | 465,3 img/s | réf. | – |
| l4-x2 | 865,4 ms | 147,9 img/s | 0,32 | 0,16 |
| l4-x2-bf16hook | 462,6 ms | 276,7 img/s | 0,59 | 0,30 |
| l4-x1-accum8 | 1 042,6 ms | 491,1 img/s | réf. | – |
| l4-x2-accum8-bf16hook | 1 365,6 ms | 749,8 img/s | 1,53 | 0,76 |

**Q3.**
- $t_c$ = 876,8 × 94 / 102 ≈ 806 ms, et $t_1$ = 137,6 ms.
- Sans recouvrement, on attendrait 944 ms ; avec un recouvrement parfait, 806 ms. On mesure 865 ms, entre les deux.
- Le recouvrement a caché environ 944 − 865 = **79 ms** (pendant le backward).

**Q4.** Le pas passe de 865 à 463 ms (débit ×1,87), parce que les gradients sont envoyés en bf16 : deux fois moins de données. Le risque, c'est de perdre de la précision sur les gradients (bf16 n'a que 3 chiffres significatifs environ), ce qui peut gêner la convergence.

**Q5.** Amdahl suppose qu'on partage le même travail entre les GPU. Ici, chaque GPU garde son batch de 64 et on ajoute une communication qui n'existe pas sur un seul GPU, d'où S < 1, ce qui est impossible avec Amdahl. Prédiction pour F : $k\,t_1$ = 1 042,6 ms (mesure E), $t_c$ en bf16 ≈ 403 ms, $t_{rec}$ = 79 ms, donc 1 042,6 + 403 − 79 ≈ **1 367 ms**. La mesure donne **1 365,6 ms**.

**Q6.** Le DDP est rentable quand le calcul fait entre deux communications dépasse la communication non cachée : $k\,t_1 > t_c - t_{rec}$. Ça donne k ≥ 6 en fp32 et k ≥ 3 avec bf16. Deux leviers :
- l'accumulation, qui oblige à avoir un batch effectif plus grand et donc à réajuster le LR ;
- la compression bf16, qui coûte de la précision.

Un réseau plus rapide marcherait aussi, mais il faut acheter le matériel.

**Q7.** Avec SGD, on multiplie le LR comme le batch (×2, puis ×16), avec un warm-up. Avec AdamW, on suit plutôt la racine carrée (×1,4, puis ×4), avec un warm-up aussi.

**Q8.**
- La même graine donne les mêmes poids de départ sur tous les GPU.
- Il faut des données différentes, sinon les GPU calculent le même gradient pour rien.
- Sans `set_epoch`, les données passent dans le même ordre à chaque époque.
- Sans `no_sync`, il y a un all-reduce à chaque micro-batch (8 au lieu d'un) : le résultat reste juste, mais c'est beaucoup plus lent.

## Exercice 5 : Quantification int8 sur CPU

**Q1.** Job 57551, calib200, 4 threads.

| Variante | Taille (Mo) | Latence (ms) | Premier appel (s) | Top-1 |
|---|---|---|---|---|
| fp32-eager | 94,3 | 37,69 | 0,0 | 0,996 |
| fp32 | 94,3 | 24,39 | 22,4 | 0,996 |
| bf16 | 47,2 | 16,71 | 7,2 | 0,996 |
| int8 | 23,9 | 11,28 | 4,7 | 0,996 |

**Q2.** 94,3 / 23,9 = 3,95, donc pas exactement 4 : les échelles, les zéros et les biais restent en fp32. Le `state_dict` du modèle converti contient encore les anciens poids fp32, qui ne servent plus, ce qui surestimerait la taille. `weights_mb` ne compte que les tenseurs que le graphe utilise vraiment.

**Q3.** Compiler le fp32 donne déjà ×1,55 (37,7 → 24,4 ms). Pour voir l'effet de l'int8 seul, il faut donc comparer à compilateur égal : 24,4 → 11,3 ms, soit **×2,16**. C'est cohérent avec `avx512_vnni`, qui a des instructions int8 rapides. Sans AMX, le gain reste modéré.

**Q4.** Aucune perte en top-1 (0,996) et 100 % d'accord avec le fp32. Mais le top-1 est presque saturé (2 erreurs sur 500), donc il ne suffit pas pour juger. L'écart des logits montre que l'int8 s'éloigne plus du fp32 (0,106) que le bf16 (0,025). Avec calib10, l'accord tombe à 0,998 (une prédiction change) et l'écart vaut 0,103. La calibration sert à fixer la plage (min/max) des activations ; avec trop peu d'images, cette plage est moins représentative.

**Q5.** Passer de 1 à 4 threads donne ×3,1 en fp32 (76,4 → 24,4 ms) et ×2,6 en int8 (29,7 → 11,3 ms). Ce n'est pas proportionnel, car avec une seule image il y a peu de travail à partager entre les threads. Pour servir beaucoup de requêtes, mieux vaut 4 instances à 1 thread (environ 135 img/s en int8) qu'une seule à 4 threads (environ 89 img/s).

**Q6.** La quantification dynamique ne touche que les couches `Linear`. Dans un ResNet, presque tout le calcul est dans les convolutions, et la seule `Linear` est la dernière couche (2048 × 10).

## Rapport final

**Tableau comparatif.**

| Configuration | Matériel | Données | Débit | Mémoire | Époque |
|---|---|---|---|---|---|
| ref-synth fp32 | H100 | synthétique | 738,6 img/s | 5,95 Go | – |
| ref-raw fp32 | H100 | raw | 653 img/s (époque) | 5,95 Go | 19,7 s |
| tf32 | H100 | synthétique | 1 646,7 img/s | 5,93 Go | – |
| bf16 + channels_last | H100 | synthétique | 2 517,2 img/s | 3,29 Go | – |
| bf16 + cl + compile | H100 | synthétique | 3 770,5 img/s | 3,07 Go | – |
| bf16 + cl + compile, 3 workers | H100 | raw | 650 img/s (époque) | 3,07 Go | 19,8 s |
| train.py (meilleure config), 2ᵉ époque | H100 | small | 1 147 img/s | – | 11,2 s |
| DDP 1 × L4 | L4 | synthétique | 465,3 img/s | – | – |
| DDP 2 × L4 | 2 nœuds L4 | synthétique | 147,9 img/s | – | – |
| DDP 2 × L4, accum8 + bf16 | 2 nœuds L4 | synthétique | 749,8 img/s | – | – |
| Inférence fp32 compilé | CPU 4 threads | small | 24,4 ms/image, 94,3 Mo | – | – |
| Inférence int8 compilé | CPU 4 threads | small | 11,3 ms/image, 23,9 Mo | – | – |

**Écarts à l'idéal en DDP.**
- **Communication** : c'est presque tout l'écart. En l4-x2, 728 ms sur 865 ms sont de la communication non cachée (84 % du pas). Dans le meilleur cas (accum8 + bf16), il reste 323 ms de communication sur 1 366 ms.
- **Chargement des données** : rien, car les mesures DDP utilisent des données synthétiques.
- **Synchronisation** : négligeable, car notre modèle sans terme de synchronisation prédit les mesures à moins de 2 ms près.

**Recommandation.**
- **Entraînement** : un seul H100, en bf16 + `channels_last`, avec la copie small, 3 workers et `pin_memory`. Pas de DDP sur les L4 : même le meilleur cas (750 img/s) fait moins qu'un H100 (1 147 img/s), à cause du réseau à 1 Gbit/s. Pas de `torch.compile` non plus tant que le chargement limite : il coûte 36 à 58 s par job et ne rapporte rien ici. Pour aller plus vite, il faudrait surtout plus de CPU pour les workers.
- **Déploiement sur CPU** : la version int8 compilée, calibrée sur 200 images. Elle est 4 fois plus petite, 2,2 fois plus rapide que le fp32 compilé, et garde le même top-1.

## Annexe : tableaux de `summarize.py`

### results_bench.csv

| tag | materiel | arch | precision | channels_last | compile | donnees | workers | pin_memory | batch | img_s | img_s_min | img_s_max | pic_memoire_go | compilation_s | epoque_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref-synth | NVIDIA H100 NVL | resnet50 | fp32 | False | False | synthetic |  |  | 64 | 738.6 | 738.1 | 740.3 | 5.95 | nan | nan |
| ref-raw | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 3 | True | 64 | 728.1 | 725.2 | 732.2 | 5.95 | nan | 19.7 |
| raw-w0 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 0 | True | 64 | 210.7 | 199.0 | 222.4 | 5.95 | nan | nan |
| raw-w1 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 1 | True | 64 | 293.7 | 244.4 | 342.9 | 5.95 | nan | nan |
| raw-w2 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 2 | True | 64 | 669.0 | 604.4 | 733.6 | 5.95 | nan | nan |
| raw-w3 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 3 | True | 64 | 732.2 | 731.2 | 733.2 | 5.95 | nan | nan |
| raw-w3-nopin | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 3 | False | 64 | 653.1 | 651.9 | 654.2 | 5.95 | nan | nan |
| small-w0 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | small | 0 | True | 64 | 301.5 | 268.4 | 334.7 | 5.95 | nan | nan |
| small-w3 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | small | 3 | True | 64 | 730.5 | 729.6 | 731.5 | 5.95 | nan | nan |
| raw-w0 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 0 | True | 64 | 159.9 | 159.5 | 160.2 | 5.95 | nan | nan |
| raw-w1 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 1 | True | 64 | 307.9 | 306.4 | 309.5 | 5.95 | nan | nan |
| raw-w2 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 2 | True | 64 | 678.7 | 632.4 | 725.0 | 5.95 | nan | nan |
| raw-w3 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 3 | True | 64 | 720.7 | 719.8 | 721.7 | 5.95 | nan | nan |
| raw-w3-nopin | NVIDIA H100 NVL | resnet50 | fp32 | False | False | raw | 3 | False | 64 | 647.7 | 646.3 | 649.0 | 5.95 | nan | nan |
| small-w0 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | small | 0 | True | 64 | 325.2 | 323.4 | 327.0 | 5.95 | nan | nan |
| small-w3 | NVIDIA H100 NVL | resnet50 | fp32 | False | False | small | 3 | True | 64 | 721.2 | 719.5 | 722.9 | 5.95 | nan | nan |
| fp32-synthetic | NVIDIA H100 NVL | resnet50 | fp32 | False | False | synthetic |  |  | 64 | 721.2 | 720.6 | 722.1 | 5.95 | nan | nan |
| tf32-synthetic | NVIDIA H100 NVL | resnet50 | tf32 | False | False | synthetic |  |  | 64 | 1646.7 | 1640.6 | 1671.4 | 5.93 | nan | nan |
| bf16-synthetic | NVIDIA H100 NVL | resnet50 | bf16 | False | False | synthetic |  |  | 64 | 1999.8 | 1999.4 | 1999.9 | 3.29 | nan | nan |
| bf16-cl-synthetic | NVIDIA H100 NVL | resnet50 | bf16 | True | False | synthetic |  |  | 64 | 2517.2 | 2504.9 | 2531.4 | 3.29 | nan | nan |
| bf16-cl-compile-synthetic | NVIDIA H100 NVL | resnet50 | bf16 | True | True | synthetic |  |  | 64 | 3770.5 | 3546.9 | 3803.9 | 3.07 | 57.8 | nan |
| bf16-cl-raw-w1 | NVIDIA H100 NVL | resnet50 | bf16 | True | False | raw | 1 | True | 64 | 250.0 | 237.9 | 261.3 | 3.29 | nan | nan |
| bf16-cl-compile-raw-w1 | NVIDIA H100 NVL | resnet50 | bf16 | True | True | raw | 1 | True | 64 | 259.7 | 251.9 | 278.1 | 3.07 | 4.4 | nan |
| bf16-cl-raw-w3 | NVIDIA H100 NVL | resnet50 | bf16 | True | False | raw | 3 | True | 64 | 2561.0 | 1857.1 | 2638.2 | 3.29 | nan | nan |
| bf16-cl-compile-raw-w3 | NVIDIA H100 NVL | resnet50 | bf16 | True | True | raw | 3 | True | 64 | 1388.0 | 693.6 | 2333.7 | 3.07 | 4.9 | nan |
| bf16-cl-small-w1 | NVIDIA H100 NVL | resnet50 | bf16 | True | False | small | 1 | True | 64 | 452.1 | 435.8 | 480.1 | 3.29 | nan | nan |
| bf16-cl-compile-small-w1 | NVIDIA H100 NVL | resnet50 | bf16 | True | True | small | 1 | True | 64 | 509.3 | 502.7 | 511.4 | 3.07 | 3.2 | nan |
| bf16-cl-small-w3 | NVIDIA H100 NVL | resnet50 | bf16 | True | False | small | 3 | True | 64 | 1611.1 | 1217.1 | 2491.8 | 3.29 | nan | nan |
| bf16-cl-compile-small-w3 | NVIDIA H100 NVL | resnet50 | bf16 | True | True | small | 3 | True | 64 | 2526.7 | 2226.8 | 2720.6 | 3.07 | 3.5 | nan |
| bf16-cl-compile-raw-w3-epoch | NVIDIA H100 NVL | resnet50 | bf16 | True | True | raw | 3 | True | 64 | 3121.1 | 3121.1 | 3121.1 | 3.07 | 35.9 | 19.8 |
| bf16-cl-compile-small-w3-epoch | NVIDIA H100 NVL | resnet50 | bf16 | True | True | small | 3 | True | 64 | 1352.7 | 1352.7 | 1352.7 | 3.07 | 9.8 | 12.2 |

### results_ddp.csv

| tag | materiel | processus | noeuds | backend | precision | bf16_hook | donnees | accumulation | batch_par_processus | batch_effectif | pas_ms | img_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| l4-x1 | NVIDIA L4 | 1 | 1 | nccl | bf16 | False | synthetic | 1 | 64 | 64 | 137.6 | 465.3 |
| l4-x2 | NVIDIA L4 | 2 | 2 | nccl | bf16 | False | synthetic | 1 | 64 | 128 | 865.4 | 147.9 |
| l4-x2-bf16hook | NVIDIA L4 | 2 | 2 | nccl | bf16 | True | synthetic | 1 | 64 | 128 | 462.6 | 276.7 |
| l4-x1-accum8 | NVIDIA L4 | 1 | 1 | nccl | bf16 | False | synthetic | 8 | 64 | 512 | 1042.6 | 491.1 |
| l4-x2-accum8-bf16hook | NVIDIA L4 | 2 | 2 | nccl | bf16 | True | synthetic | 8 | 64 | 1024 | 1365.6 | 749.8 |

### results_maxbatch.csv

| tag | materiel | precision | channels_last | batch_max |
|---|---|---|---|---|
| ref-maxbatch | NVIDIA H100 NVL | fp32 | False | 1128 |
| maxbatch-bf16 | NVIDIA H100 NVL | bf16 | True | 2200 |

### results_quant.csv

| tag | variante | threads | calibration | taille_mo | latence_ms | premier_appel_s | top1_val | accord_fp32 | ecart_logits | n_val |
|---|---|---|---|---|---|---|---|---|---|---|
| calib200 | fp32-eager | 4 |  | 94.3 | 37.69 | 0.0 | 0.996 | 1.0 | 0.0 | 500 |
| calib200 | fp32 | 4 |  | 94.3 | 24.39 | 22.4 | 0.996 | 1.0 | 0.0 | 500 |
| calib200 | bf16 | 4 |  | 47.2 | 16.71 | 7.2 | 0.996 | 1.0 | 0.0245 | 500 |
| calib200 | int8 | 4 | 200 | 23.9 | 11.28 | 4.7 | 0.996 | 1.0 | 0.1061 | 500 |
| calib10 | int8 | 4 | 10 | 23.9 | 11.31 | 6.4 | 0.994 | 0.998 | 0.1028 | 500 |
| threads1 | fp32 | 1 |  | 94.3 | 76.41 | 8.6 | 0.99 | 1.0 | 0.0 | 100 |
| threads1 | int8 | 1 | 200 | 23.9 | 29.7 | 3.2 | 0.99 | 1.0 | 0.1121 | 100 |

### results_train.csv

| tag | materiel | epoque | precision | channels_last | compile | donnees | workers | epoque_s | img_s | top1_val |
|---|---|---|---|---|---|---|---|---|---|---|
| best | NVIDIA H100 NVL | 0 | bf16 | True | True | small | 3 | 41.9 | 306.8 | 0.982 |
| best | NVIDIA H100 NVL | 1 | bf16 | True | True | small | 3 | 11.2 | 1147.0 | 0.996 |
