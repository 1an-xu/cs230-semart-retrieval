# Detail- and context-aware text–image retrieval on SemArt (CS230, Fall 2026)

Text ↔ painting retrieval on SemArt ([arXiv 1810.09617](https://arxiv.org/abs/1810.09617)) (Garcia & Vogiatzis, 2018): given an art-historical
description, find the painting among the 1,069 test paintings, and the reverse. Every result is reported with artist
names masked in the text (the main setting) and with raw text.

The repository holds the baselines (B1–B3), our model, the re-ranker, the analysis scripts and a summary of every
run's results.

| Test, names masked, 3 seeds | Text → image R@1 | R@10 | Image → text R@1 | R@10 |
| --- | --- | --- | --- | --- |
| B3: CLIP + LoRA, standard InfoNCE | 36.1 ± 0.6 | 72.7 ± 0.2 | 33.7 ± 0.6 | 72.7 ± 0.6 |
| E4: ours (aggregator + tiles + matching, image tower frozen) | 42.8 ± 0.5 | 78.1 ± 0.1 | 39.0 ± 1.6 | 77.6 ± 0.2 |
| E4 + image LoRA on the global view | 44.7 ± 0.8 | 79.6 ± 0.4 | 40.4 ± 0.4 | 77.7 ± 0.3 |
| E4 + re-ranker | 43.7 ± 0.9 | – | 40.6 ± 0.8 | – |

The re-ranker row uses stage-1 scores recomputed in the dump, which differ from E4's own rows by up to 0.3.

## Layout

| Folder | Contents |
| --- | --- |
| `ours/` | Our model: modules, losses, training and evaluation, tile cache, re-ranker |
| `baselines/` | B1–B3 and train-mean centring |
| `tools/` | Image packing for the GPU machine, parameter counts |
| `aws/` | GPU queue scripts; on the instance, copy `ours/`, `baselines/` and `aws/` into `~/sr` and run `nohup bash aws/run_<name>.sh > <name>.log 2>&1 &` |
| `analysis/` | Paired bootstrap, qualitative figure |
| `results/` | Each run's `test.csv`, `history.json` and `args.json` |

## Data

SemArt is not in this repository. Download it and keep the layout below (CSV files are tab-separated, latin-1):

```
data/SemArt/semart_{train,val,test}.csv   # 19,244 / 1,069 / 1,069 rows
data/SemArt/Images/*.jpg
```

## Baselines

| Script | Baseline | What it does |
| --- | --- | --- |
| `baselines/zeroshot.py` | B1, B2 | Frozen CLIP ViT-L/14. B1 truncates the description at 77 tokens; B2 encodes each sentence and averages. |
| `baselines/centre_train.py` | B2 + centring | Subtracts the train-set mean image and text embedding before scoring (non-transductive). |
| `tools/pack_semart.py` | – | Resizes images (short side 336) for the GPU machine. |
| `baselines/ft_retrieval.py` | B3 | CLIP + rank-16 LoRA on q/v of both towers, symmetric InfoNCE, one 224 px view; epoch chosen on val. `--frac` trains on a subset for the learning curve. |

```
python baselines/zeroshot.py data/SemArt out/zeroshot
python baselines/centre_train.py data/SemArt out/zeroshot
python tools/pack_semart.py data/SemArt data/semart336
python baselines/ft_retrieval.py --data data/semart336 --out out/b3 --seed 0
```

Protocol: R@1/5/10 and median rank in both directions over all 1,069 test items, ties counted against the query;
rare-artist subgroup = artists with fewer than 30 training works (676 test queries).

## Our model

| Script | What it does |
| --- | --- |
| `ours/cache_tiles.py` | Caches frozen CLIP features of 21 views per painting (global, 2 × 2, 4 × 4) from the original images. |
| `ours/models.py` | Our trained modules: LoRA, sentence aggregator, tile Transformer, sentence–tile matching head. |
| `ours/losses.py` | Losses: metadata soft targets, soft-target InfoNCE, standard symmetric InfoNCE. |
| `ours/text.py` | Artist-name masking, sentence splitting and CLIP tokenization. |
| `ours/metrics.py` | Retrieval ranks and R@K / MedR, shared with `rerank.py`. |
| `ours/train_ours.py` | Data, training and evaluation for our model (modules from `models.py`, losses from `losses.py`, text and metrics from `text.py` and `metrics.py`). `--text sent` sentence aggregator, `--image tiles` tile Transformer, `--local` sentence–tile matching, `--eps` metadata soft targets; `--img_lora`, `--hard_key`, `--local_loss`, `--local_weighted` are the later variants. `--viz` and `--dump` export the qualitative statistics and the re-ranker's stage 1. |
| `ours/rerank.py` | Two-stage re-ranker: a cross-encoder over sentence and view tokens re-scores each query's top 20 candidates. |
| `tools/param_count.py` | Parameter counts of our modules. |
| `aws/run_*.sh` | The GPU queues behind each results table, in order: `run_ours`, `run_sweep`, `run_sweep2`, `run_seeds`, `run_lc`, `run_v2`, `run_v3`, `run_v4`, `run_rr`. |
| `analysis/bootstrap.py` | Paired bootstrap over test queries (E4 vs B3, 3 seeds each). |
| `analysis/plot_examples.py` | Qualitative figure (`analysis/examples.png`). |

```
python ours/cache_tiles.py --data data/SemArt --out out/feats
python ours/train_ours.py --data data/SemArt --feats out/feats --out out/ours/E4 --text sent --image tiles --local --seed 0
python ours/train_ours.py --data data/SemArt --feats out/feats --out out/rr/E4_s0 --text sent --image tiles --local --dump out/ours/E4/seed0/best.pt
python ours/rerank.py --stage1 out/rr/E4_s0/stage1.pt --out out/rr/E4_s0/rerank
```

`results/` mirrors `out/` with each run's `test.csv`, `history.json` and `args.json`; weights, cached features and
score matrices are not included.

## AI use

Code in this repository was written with AI assistance (Claude), and was reviewed and run by the author, per the
CS230 AI policy.
