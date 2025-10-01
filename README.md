# POC - Veille technologique : Vision Transformer (ViT) & Attention Rollout en Computer Vision

## Introduction
Ce projet s’inscrit dans une démarche de **veille technologique** en **Computer Vision**.  
L’objectif est d’évaluer une approche récente, les **Vision Transformers (ViT)**, et de la comparer à des techniques **classiques** (SIFT) et **deep learning (VGG16)** pour le **clustering non supervisé d’images e-commerce**.  

Un intérêt majeur des ViT réside dans leur **mécanisme d’attention multi-têtes**, qui permet non seulement de capturer des relations **globales** dans l’image, mais aussi d’offrir une **interprétabilité** grâce à l’**Attention Rollout** : une méthode permettant de visualiser les zones de l’image sur lesquelles le modèle se concentre lors de l’analyse.  

![objectif](images/objectif.png)


Le dataset utilisé contient **1 500 images** issues de la plateforme **Flipkart**, regroupées en **7 méta-catégories** :  
- Home Decor  
- Baby Care  
- Home Furnishing  
- Watch  
- Computers  
- Kitchen and Dining  
- Beauty and Personal Care  

![exemple](images/exemple.png)


## Techniques utilisées

**Computer Vision**
1. **Features traditionnelles**
   - `SIFT (Scale-Invariant Feature Transform)` + `BoVW (Bag of Visual Words)`
2. **Deep Learning**
   - `CNN (Convolutional Neural Network)` basé sur `VGG16` (transfer learning)
3. **Transformers visuels**
   - `Vision Transformer (ViT)` pré-entraîné (`vit-base-patch16-224` – Hugging Face)



## Résultats clés

**Clustering (ARI)**
| Modèle Vision          | ARI    |
|------------------------|--------|
| `SIFT + BoVW`          | 0,0545 |
| `VGG16 embeddings`     | 0,451  |
| **`Vision Transformer`** | **0,671** |

**ViT surpasse largement SIFT et VGG16** grâce à sa capacité à capturer les relations globales via l’auto-attention.  

![cluster_vit](images/cluster_vit.png)


## Technologies et outils
- **Computer Vision** : `OpenCV (SIFT)`, `TensorFlow / Keras (VGG16)`, `transformers (ViT Hugging Face)`  
- **Machine Learning** : `scikit-learn (KMeans, PCA, t-SNE)`  
- **Visualisation** : `matplotlib`, `seaborn`, `plotly`  
- **Interprétabilité** : Attention Rollout (poids d’attention dans ViT)  



## Méthodologie

**1. Exploration et préparation des données**
- 1 500 images regroupées en 7 catégories.  
- Redimensionnement et normalisation des pixels.  

![distribution](images/distribution.png)

**2. Extraction de représentations**

- **Descripteurs locaux** :  
  - `SIFT` pour extraire des points-clés.  
  - Construction d’un vocabulaire visuel (`Bag of Visual Words + KMeans`).  
  - Résultat : **ARI ≈ 0,05**, performance très faible.  

- **CNN (VGG16)** :  
  - Extraction des embeddings à partir de la couche **fc2 (4096 dimensions)**.  
  - Clustering avec `KMeans`.  
  - Résultat : **ARI ≈ 0,45**, meilleure structuration que SIFT.  

- **Vision Transformer (ViT)** :  
  - Utilisation du modèle pré-entraîné `vit-base-patch16-224`.  
  - Extraction du vecteur **[CLS] (768 dimensions)** comme représentation d’image.  
  - Réduction de dimension avec **PCA**, puis clustering par `KMeans`.  
  - Résultat : **ARI ≈ 0,67**, meilleure séparation des catégories.  

![archi](images/archi_vit.png)

**3. Interprétabilité**
- **Attention Rollout** utilisé pour agréger les poids d’attention.  
- Visualisation des zones d’images mises en avant par le modèle.  
- Insight : ViT apprend à se concentrer sur des parties discriminantes des produits (ex. cadran pour les montres, packaging pour les cosmétiques).  

![attention_1](images/attention_1.png) ![attention_2](images/attention_2.png)
![attention_3](images/attention_3.png) ![attention_4](images/attention_4.png)


## Limites et pistes d’amélioration
- Dataset limité en taille (**1 500 images seulement**).  
- Pas de fine-tuning du modèle ViT (seulement extraction de features).  
- Labels utilisés uniquement pour évaluer le clustering.  

**Améliorations possibles :**
- Fine-tuning de ViT sur le dataset Flipkart.  
- Data augmentation pour enrichir la diversité des images.  
- Test d’autres méthodes de clustering (`DBSCAN`, `HDBSCAN`).  
- Comparaison avec d’autres architectures récentes (Swin Transformer, DeiT).  


## Contenu du repository

Le repository contient les éléments principaux produits dans le cadre du POC :  

- `notebook_POC.ipynb` : implémentation de l’approche Vision Transformer (ViT) pour le clustering d’images e-commerce, incluant l’analyse des embeddings et la visualisation par Attention Rollout.  
- `note_methodologique_POC.pdf` : note méthodologique (10 pages) présentant la preuve de concept, la démarche suivie et la mise en perspective avec d’autres approches (SIFT, VGG16).  
- `presentation.pdf` : support de présentation pour la soutenance (≈30 slides), synthétisant les résultats et la comparaison des approches.  
- `images/` : dossier contenant les visuels générés pour l’analyse et la présentation.  
- `README.md` : description du projet et des résultats.  

