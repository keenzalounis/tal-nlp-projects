# Rapport : analyse de sentiments avec des modèles TAL

**Projet réalisé par Kenza Lounis**

Ce rapport présente un projet de TAL/NLP construit à partir de plusieurs TP. L'objectif est de montrer une progression complète, depuis les premières baselines jusqu'aux modèles neuronaux, en expliquant à la fois le code, les résultats et les apprentissages.

## 1. Objectif du projet

L'objectif de ce projet est de construire et comparer plusieurs modèles de classification de sentiments sur des critiques de films IMDb. La tâche est une classification binaire : chaque critique doit être prédite comme positive (`1`) ou négative (`0`).

Le projet a été construit progressivement à travers plusieurs TP de TAL. Chaque TP ajoute une brique au même pipeline : prétraitement, tokenisation en sous-mots, vectorisation, entraînement d'un modèle, évaluation et analyse.

Pour un recruteur, ce projet met en avant plusieurs compétences : programmation Python, compréhension des modèles de machine learning, manipulation de données textuelles, évaluation expérimentale, analyse critique des résultats et utilisation de bibliothèques comme NumPy et PyTorch.

## 2. Données et prétraitement

Les données utilisées viennent d'un jeu IMDb préparé pour les TP. Chaque fichier est au format TSV :

```text
label<TAB>texte
```

Les labels sont :

- `1` : critique positive ;
- `0` : critique négative.

Les données sont séparées en trois parties :

- `train.tsv` : utilisé pour apprendre la tokenisation, le vocabulaire et les paramètres des modèles ;
- `dev.tsv` : utilisé pour régler les hyperparamètres et choisir les modèles ;
- `test.tsv` : utilisé pour l'évaluation finale.

Le pipeline commence par une pré-tokenisation des textes, puis applique BPE (Byte Pair Encoding). BPE est entraîné uniquement sur le train, ce qui évite d'utiliser des informations venant du dev ou du test. Ensuite, les critiques sont transformées en vecteurs de comptes sur un vocabulaire appris lui aussi uniquement sur le train.

## 3. TP1 : baselines et features BPE

Le premier TP met en place le pipeline de base :

- lecture des fichiers TSV ;
- pré-tokenisation des critiques ;
- apprentissage des fusions BPE sur le train ;
- encodage BPE des critiques train/dev/test ;
- construction d'un vocabulaire ;
- vectorisation en sacs de sous-mots ;
- évaluation avec accuracy, macro-F1 et matrice de confusion.

Deux modèles simples sont implémentés :

- une baseline majoritaire, qui prédit toujours la classe la plus fréquente ;
- une heuristique lexicale, basée sur quelques mots positifs et négatifs.

La baseline majoritaire obtient `0.333333` en macro-F1, car elle ne prédit qu'une seule classe. Le modèle lexical atteint environ `0.49` en macro-F1, ce qui est un peu mieux, mais reste limité : une petite liste de mots ne suffit pas à représenter toute la variété des critiques.

Ce TP m'a appris :

- l'importance des baselines ;
- comment éviter la fuite de données en apprenant BPE et le vocabulaire seulement sur le train ;
- pourquoi la macro-F1 est utile quand un modèle favorise une classe ;
- comment les sous-mots peuvent mieux gérer les mots rares ou inconnus.

## 4. TP2 : Naive Bayes multinomial

Le deuxième TP ajoute un vrai modèle probabiliste : Naive Bayes multinomial. Le modèle estime les probabilités des tokens dans chaque classe et utilise un lissage additif pour éviter les probabilités nulles.

Le code permet aussi de régler le paramètre de lissage `alpha` sur le jeu de développement. Les résultats montrent une nette amélioration par rapport aux baselines :

```text
DEV macro_f1: 0.616119
TEST macro_f1: 0.610738
```

Dans une autre configuration utilisée pour la comparaison du TP3, Naive Bayes atteint :

```text
DEV macro_f1: 0.636252
TEST macro_f1: 0.640245
```

Ce TP m'a appris :

- comment un modèle probabiliste exploite les comptes de tokens ;
- pourquoi le lissage est indispensable en classification de texte ;
- comment choisir un hyperparamètre avec un jeu dev ;
- qu'un modèle classique simple peut déjà dépasser largement des heuristiques manuelles.

## 5. TP3 : régression logistique

Le troisième TP ajoute une régression logistique binaire entraînée par descente de gradient batch. L'implémentation contient :

- une fonction sigmoid stable numériquement ;
- une loss d'entropie croisée binaire ;
- le calcul des gradients pour les poids et le biais ;
- une régularisation L2 optionnelle ;
- une sélection de modèle sur dev ;
- une analyse des poids appris.

Le résultat enregistré pour la régression logistique est :

```text
DEV macro_f1: 0.607968
TEST macro_f1: 0.594562
```

Dans ce run, Naive Bayes est meilleur que la régression logistique. L'analyse des poids reste intéressante : des mots comme `great`, `best` et `love` ont des poids positifs, tandis que `bad`, `worst`, `no` et `not` ont des poids négatifs.

L'analyse d'erreurs montre que beaucoup de fautes viennent de critiques avec contraste, négation, ironie ou sentiment mélangé. C'est cohérent avec les features en sac de mots/sous-mots, car elles perdent l'ordre des mots et une partie de la structure des phrases.

Ce TP m'a appris :

- comment une régression logistique transforme un score linéaire en probabilité ;
- comment fonctionnent l'entropie croisée et les gradients ;
- comment régler une régularisation L2 ;
- comment interpréter les poids d'un modèle ;
- pourquoi vérifier le cas initial `w = 0`, `b = 0` et une loss proche de `0.693` aide à déboguer.

## 6. TP5 : réseaux de neurones avec NumPy et PyTorch

Le cinquième TP introduit un réseau de neurones à une couche cachée pour la même tâche de sentiment. Deux versions sont écrites :

- une version NumPy, où le forward, le backward, les gradients et les mises à jour sont codés manuellement ;
- une version PyTorch, où le forward est défini et les gradients sont calculés automatiquement.

Le modèle utilise :

- une première couche linéaire ;
- une activation ReLU ;
- une deuxième couche linéaire ;
- une fonction de coût adaptée à la classification binaire.

Résultats NumPy :

```text
DEV macro_f1: 0.627542
TEST macro_f1: 0.623961
```

Résultats PyTorch :

```text
DEV macro_f1: 0.631184
TEST macro_f1: 0.628322
```

Le MLP PyTorch améliore légèrement le résultat de la régression logistique. Cela montre que la couche cachée peut apprendre des combinaisons non linéaires utiles entre les features. L'amélioration reste modérée, car la représentation d'entrée reste un sac de comptes : le modèle ne voit pas vraiment l'ordre des mots.

Ce TP m'a appris :

- comment se compose le forward d'un réseau de neurones ;
- comment la rétropropagation diffuse l'erreur dans les couches ;
- pourquoi les dimensions et transpositions de matrices sont délicates en NumPy ;
- pourquoi PyTorch rend le code plus court avec l'autodifférentiation ;
- comment l'initialisation, les batchs, le learning rate, la taille cachée et les epochs influencent l'apprentissage.

## 7. Progression globale

Le projet suit une progression cohérente :

1. Construire le pipeline de prétraitement et d'évaluation.
2. Établir des baselines simples.
3. Ajouter un modèle probabiliste avec Naive Bayes.
4. Ajouter un modèle discriminatif linéaire avec la régression logistique.
5. Ajouter des modèles neuronaux non linéaires avec NumPy et PyTorch.
6. Comparer les résultats et analyser les erreurs.

Cette progression montre comment un système TAL se construit étape par étape. Tous les modèles réutilisent la même base de traitement des données, ce qui rend les comparaisons plus fiables.

## 8. Ce que j'ai appris

Avec ce projet, j'ai appris à :

- préparer des données textuelles pour le machine learning ;
- entraîner une tokenisation BPE ;
- construire un vocabulaire sans fuite de données ;
- représenter des textes avec des vecteurs creux ou denses ;
- implémenter et comparer plusieurs classifieurs ;
- évaluer avec macro-F1 et matrices de confusion ;
- régler des hyperparamètres avec un jeu dev ;
- interpréter les modèles avec les poids et les erreurs ;
- comprendre la différence entre gradients manuels et autodifférentiation.

La leçon principale est que le choix du modèle compte, mais que la représentation du texte compte autant. Même un réseau de neurones reste limité face à l'ironie, la négation ou les phrases complexes si les features ignorent l'ordre des mots.

Ce projet m'a aussi permis de mieux comprendre comment présenter un travail technique : garder les résultats, expliquer les choix, comparer les modèles et documenter les limites. C'est important car un bon projet ne se résume pas au code : il faut aussi pouvoir expliquer ce qui a été fait et pourquoi.

## 9. Remarque sur le TP4

Dans le dossier local, j'ai trouvé les rendus TP1, TP2, TP3 et TP5, ainsi qu'un sujet de TP4. Je n'ai pas trouvé de dossier `rendu_tp4`. Le projet présente donc les rendus disponibles localement et considère le TP5 comme la suite neuronale des modèles précédents.