# TP5 — Image Captioning avec RNN et Attention sur ResNet

## Exercice 1 — Chargement des données et embeddings

Les images sont redimensionnées en 224 × 224 pour obtenir des tenseurs de même taille et pouvoir les regrouper en batchs. Cette résolution correspond également à celle utilisée lors du pré-entraînement de ResNet50 sur ImageNet. Elle permet de limiter la consommation mémoire et le coût des calculs par rapport à l'utilisation des résolutions d'origine.
