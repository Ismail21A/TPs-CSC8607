# TP5 — Image Captioning avec RNN et Attention sur ResNet

## Exercice 1 — Chargement des données et embeddings

Les images sont redimensionnées en 224 × 224 pour obtenir des tenseurs de même taille et pouvoir les regrouper en batchs. Cette résolution correspond également à celle utilisée lors du pré-entraînement de ResNet50 sur ImageNet. Elle permet de limiter la consommation mémoire et le coût des calculs par rapport à l'utilisation des résolutions d'origine.

## Exercice 2 — Extraction de caractéristiques et Transfer Learning

**Pourquoi geler les poids de ResNet50 ?**

Le gel des poids réduit la consommation mémoire et le temps de calcul, car il n'est plus nécessaire de calculer les gradients ni de mettre à jour les paramètres du ResNet50. Sur le plan algorithmique, cela permet de conserver les caractéristiques visuelles apprises sur ImageNet et de limiter le risque de surapprentissage pendant l'entraînement du modèle de génération de légendes.

**Dimensions du tenseur de sortie**

Pour une entrée de dimensions `(32, 3, 224, 224)`, ResNet50 sans ses deux dernières couches produit un tenseur de dimensions `(32, 2048, 7, 7)`.

Cette forme a été vérifiée expérimentalement sur le cluster. Elle correspond à 2048 canaux de caractéristiques répartis sur une grille spatiale de 7 × 7, soit 49 régions utilisables par le module d'attention.

## Exercice 3 — Module d'attention et LSTM personnalisé

Le `context_vector` représente une combinaison pondérée des caractéristiques visuelles de l'image, calculée selon l'état caché du LSTM ; il permet au décodeur de se concentrer sur différentes régions de l'image à chaque pas de temps, plutôt que de dépendre d'une représentation globale fixe comme dans un Seq2Seq classique.
