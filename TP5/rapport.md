# TP5 — Image Captioning avec RNN et Attention sur ResNet

## Exercice 1 — Chargement des données et embeddings

Les images sont redimensionnées en 224 × 224 pour obtenir des tenseurs de même taille et pouvoir les regrouper en batchs. Cette résolution correspond également à celle utilisée lors du pré-entraînement de ResNet50 sur ImageNet. Elle permet de limiter la consommation mémoire et le coût des calculs par rapport à l'utilisation des résolutions d'origine.

Le jeu de données Flickr30k contient plusieurs légendes par image. Les images ont été réparties en 80 % pour l'entraînement et 20 % pour la validation.

## Exercice 2 — Extraction de caractéristiques et Transfer Learning

**Pourquoi geler les poids de ResNet50 ?**

Le gel des poids réduit la consommation mémoire et le temps de calcul, car il n'est plus nécessaire de calculer les gradients ni de mettre à jour les paramètres du ResNet50. Sur le plan algorithmique, cela permet de conserver les caractéristiques visuelles apprises sur ImageNet et de limiter le risque de surapprentissage pendant l'entraînement du modèle de génération de légendes.

**Dimensions du tenseur de sortie**

Pour une entrée de dimensions `(32, 3, 224, 224)`, ResNet50 sans ses deux dernières couches produit un tenseur de dimensions `(32, 2048, 7, 7)`.

Cette forme a été vérifiée expérimentalement sur le cluster. Elle correspond à 2048 canaux de caractéristiques répartis sur une grille spatiale de 7 × 7, soit 49 régions utilisables par le module d'attention.

## Exercice 3 — Module d'attention et LSTM personnalisé

Le `context_vector` représente une combinaison pondérée des caractéristiques visuelles de l'image, calculée selon l'état caché du LSTM ; il permet au décodeur de se concentrer sur différentes régions de l'image à chaque pas de temps, plutôt que de dépendre d'une représentation globale fixe comme dans un Seq2Seq classique.

Les tests ont confirmé que les poids d'attention sont normalisés sur les 49 régions de l'image et que le LSTM produit un tenseur de dimensions `(2, 20, 256)`.

## Exercice 4 — Modèle global et entraînement

Le modèle combine ResNet50 préentraîné, dont les paramètres sont gelés, des embeddings Word2Vec de dimension 300, un mécanisme d'attention spatiale et un LSTM de dimension cachée 256.

L'entraînement a été réalisé pendant 15 époques avec Adam (lr = 0,001), CrossEntropyLoss(ignore_index=0) et StepLR(step_size=5, gamma=0,1).

La loss de validation passe de 4,8479 à l'époque 1 à 4,2089 à l'époque 7, sa valeur minimale. Elle remonte ensuite légèrement pour atteindre 4,2196 à l'époque 15.

### Comparaison des prédictions

**Époque 1 :**
> man men are sitting are on the with with people in in man in other man in on on

**Époque 10 :**
> two people are sitting underwater into the pool with men are in man in other is is have be

**Référence :**
> four people are scuba diving in swimming pool two girls one bald man the third person you can only

À l'époque 1, la prédiction est peu cohérente et contient de nombreuses répétitions. À l'époque 10, le modèle identifie mieux le contexte avec les mots *underwater* et *pool*, mais la description reste approximative. Ces prédictions sont obtenues en fournissant les mots de référence au LSTM, et non par génération autonome.

### Analyse du scheduler

Le learning rate passe de 0,001 à 0,0001 après l'époque 5, puis à 0,00001 après l'époque 10. La première réduction accompagne une légère amélioration de la validation jusqu'à l'époque 7. La seconde n'apporte pas d'amélioration visible : la loss reste proche de 4,22.

### Courbes TensorBoard

**Loss d'entraînement :**

![Loss d'entraînement](Figures/loss_train_step.png)

**Loss de validation :**

![Loss de validation](Figures/TP5_loss_validation.png)

**Learning rate :**

![Learning rate](Figures/LR.png)

La loss d'entraînement continue de diminuer jusqu'à environ 3,1, alors que celle de validation atteint son minimum à l'époque 7 avant de remonter légèrement. Le modèle continue donc à mieux apprendre les données d'entraînement sans améliorer sa généralisation, ce qui suggère un début de surapprentissage.

