# Detail- and context-aware text–image retrieval on SemArt (CS230, Fall 2026)

Text ↔ painting retrieval on SemArt ([arXiv 1810.09617](https://arxiv.org/abs/1810.09617)) (Garcia & Vogiatzis, 2018): given an art-historical
description, find the painting among the 1,069 test paintings, and the reverse. Every result is reported with artist
names masked in the text (the main setting) and with raw text.

This branch holds the baselines. Our own model is added on top of them in a separate pull request.

## Data

SemArt is not in this repository. Download it and keep the layout below (CSV files are tab-separated, latin-1):

```
data/SemArt/semart_{train,val,test}.csv   # 19,244 / 1,069 / 1,069 rows
data/SemArt/Images/*.jpg
```

## Baselines

| Script | Baseline | What it does |
| --- | --- | --- |
| `code/zeroshot.py` | B1, B2 | Frozen CLIP ViT-L/14. B1 truncates the description at 77 tokens; B2 encodes each sentence and averages. |
| `code/centre_train.py` | B2 + centring | Subtracts the train-set mean image and text embedding before scoring (non-transductive). |
| `code/pack_semart.py` | – | Resizes images (short side 336) for the GPU machine. |
| `code/ft_retrieval.py` | B3 | CLIP + rank-16 LoRA on q/v of both towers, symmetric InfoNCE, one 224 px view; epoch chosen on val. `--frac` trains on a subset for the learning curve. |

```
python code/zeroshot.py data/SemArt out/zeroshot
python code/centre_train.py data/SemArt out/zeroshot
python code/pack_semart.py data/SemArt data/semart336
python code/ft_retrieval.py --data data/semart336 --out out/b3 --seed 0
```

Protocol: R@1/5/10 and median rank in both directions over all 1,069 test items, ties counted against the query;
rare-artist subgroup = artists with fewer than 30 training works (676 test queries).

## AI use

Code in this repository was written with AI assistance (Claude), and was reviewed and run by the author, per the
CS230 AI policy.
