# Note sur les données

Les expériences originales utilisent le jeu de données IMDb préparé localement dans :

```text
C:\Users\TRETEC\kenza\tal\tp\data_clean
```

Les fichiers de données ne sont pas copiés dans ce dossier projet parce qu'ils contiennent du texte IMDb et sont relativement volumineux. Pour exécuter les scripts, il faut passer le chemin local du dossier de données avec `--data`.

Exemple :

```bash
python tp2_naive_bayes/main.py --data C:\Users\TRETEC\kenza\tal\tp\data_clean --model nb --merges 200 --vocab_size 5000
```

