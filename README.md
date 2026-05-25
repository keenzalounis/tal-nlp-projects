# Analyse de sentiments avec des modèles TAL

**Projet réalisé par Kenza Lounis**

Ce projet regroupe plusieurs TP de TAL autour d'une même tâche : classer des critiques de films IMDb en avis positifs ou négatifs. Le travail suit une progression complète : prétraitement du texte, tokenisation en sous-mots avec BPE, vectorisation, modèles de base, Naive Bayes, régression logistique, puis réseaux de neurones avec NumPy et PyTorch.

L'objectif de ce dépôt est de présenter un projet NLP complet et progressif, avec du code Python, des résultats expérimentaux et un rapport expliquant les choix techniques. Il montre ma capacité à construire une chaîne de traitement de texte de bout en bout, à implémenter des modèles de machine learning et à analyser leurs performances.

## Ce que le projet montre

- Construction d'un pipeline TAL complet : lecture des données, prétraitement, BPE, vocabulaire, vectorisation.
- Implémentation de modèles classiques : baseline majoritaire, heuristique lexicale, Naive Bayes, régression logistique.
- Implémentation de modèles neuronaux : MLP NumPy et MLP PyTorch.
- Évaluation rigoureuse avec accuracy, macro-F1 et matrices de confusion.
- Analyse des erreurs et comparaison entre modèles.

## Structure du projet

- `tp1_baselines/` : prétraitement, BPE, vectorisation en sacs de sous-mots, baseline majoritaire et heuristique lexicale.
- `tp2_naive_bayes/` : modèle Naive Bayes multinomial avec lissage additif et réglage de `alpha`.
- `tp3_logistic_regression/` : régression logistique binaire entraînée par descente de gradient, avec régularisation L2.
- `tp5_neural_networks/` : réseau de neurones à une couche cachée, implémenté avec NumPy puis avec PyTorch.
- `docs/REPORT.md` : rapport détaillé qui explique le fil conducteur, les résultats et les compétences travaillées.

## Données

Les expériences utilisent un jeu de données IMDb préparé avec trois fichiers :

- `train.tsv`
- `dev.tsv`
- `test.tsv`

Les labels sont binaires : `1` pour un avis positif et `0` pour un avis négatif. Les données ne sont pas incluses dans ce dossier projet, car elles sont volumineuses et contiennent du texte IMDb soumis à des contraintes de distribution. Pour exécuter les scripts, il faut passer le chemin des données avec `--data`.

Exemple :

```bash
python main.py --data ../data_clean --model nb --merges 200 --vocab_size 5000
```

## Résultats principaux

La progression des modèles est visible dans les scores :

- Baseline majoritaire : environ `0.333` macro-F1.
- Baseline lexicale : autour de `0.49` macro-F1 dans le TP1.
- Naive Bayes : environ `0.61` à `0.64` macro-F1.
- Régression logistique : environ `0.608` macro-F1 sur le run TP3.
- MLP PyTorch : environ `0.631` macro-F1 sur dev et `0.628` sur test.

Ces résultats montrent une évolution logique : les modèles simples servent de référence, Naive Bayes apporte une forte amélioration, puis les réseaux de neurones permettent d'explorer des combinaisons non linéaires de features.

## Compétences travaillées

- Prétraitement et tokenisation de textes.
- Apprentissage et application de BPE.
- Construction d'un vocabulaire et vectorisation en comptes.
- Évaluation avec accuracy, macro-F1 et matrices de confusion.
- Implémentation de modèles classiques et neuronaux.
- Réglage d'hyperparamètres sur un jeu de développement.
- Analyse d'erreurs et comparaison de modèles.
