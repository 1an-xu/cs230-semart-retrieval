# Detail- and context-aware text–image retrieval on SemArt (CS230, Fall 2026)

Text ↔ painting retrieval on SemArt ([Garcia & Vogiatzis, 2018](https://arxiv.org/abs/1810.09617)): given an
art-historical description, rank the 1,069 test paintings and return the one it describes; and the reverse. Our model
adds three trained modules around CLIP ViT-L/14 (a sentence aggregator, a tile Transformer over 21 views of the
painting, and a sentence–tile matching head) and trains them with HN-NCE plus a loss on the matching score.

**Main setting:** the query is the description text; artist names in it are kept and the painting's title is not
added. R@K in both directions over all 1,069 test items, ties counted against the query; mean ± s.d. over seeds.

## Main results (SemArt test, R@1)

| Method | Seeds | Text → image | Image → text | Run folder |
| --- | --- | --- | --- | --- |
| B3: CLIP + LoRA on both towers, InfoNCE | 3 | 39.0 ± 0.1 | 37.4 ± 0.8 | `results/b3_raw` |
| E4: ours, image tower frozen, InfoNCE | 3 | 47.2 ± 0.4 | 42.2 ± 0.7 | `results/ours/E4_raw` |
| E4 + HN-NCE | 3 | 48.6 ± 0.5 | 44.2 ± 0.7 | `results/ours/E4_raw_hn` |
| E4 + HN-NCE + image LoRA (milestone model) | 3 | 50.5 ± 1.6 | 47.3 ± 0.3 | `results/ours/E4_imglora_hn_raw` |
| **+ matching-head loss (final model)** | 5 | **51.2 ± 0.8** | **48.4 ± 1.0** | `results/ours/E4_imglora_hn_raw_lllw` |

Module ablations (image tower frozen, InfoNCE, 3 seeds): truncated text + whole view `E0_raw` 36.8 / 34.9;
sentence aggregator `E1_raw` 46.5 / 41.3; tiles only `E3_raw` 38.2 / 35.5; E4 without matching `E4_nolocal_raw`
46.2 / 41.3; E4 47.2 / 42.2. Runs whose name has no `_raw` use the earlier names-masked setting.

## After the milestone

Tag `milestone` marks the code at the milestone (Nov 8, 2026). Everything after it was tested as a hypothesis about
the remaining errors; only the matching-head loss is kept in the final model.

| Hypothesis | Flags / scripts | Result (t→i / i→t) | Run folder |
| --- | --- | --- | --- |
| A direct loss on the matching score helps | `--local_loss 0.5 --local_weighted`; `aws/run_lllw.sh`, `aws/run_seeds34.sh` | 51.2 / 48.4 vs 50.5 / 47.3 (final model) | `ours/E4_imglora_hn_raw_lllw` |
| Better image features (DINOv2) | `--dino`, `ours/cache_tiles.py --backbone dinov2`; `aws/run_dino.sh` | 48.3 / 44.7 vs 48.6 / 44.2 | `ours/E4_raw_hn_dino` |
| A cross-fitted re-ranker | `--fold`, `ours/merge_stage1.py`, `ours/rerank.py`; `aws/run_crossfit.sh` | 50.7 / 47.6 vs 50.5 / 47.3 | `rr_crossfit/` |
| Caption-style LLM rewrites (Qwen2.5-7B) | `tools/rewrite_gpu.py`; `--aux_text` (distillation), `--add_rewrite`; `aws/run_rw7b.sh`, `run_aux.sh`, `run_rwinput.sh`, `run_rwb3.sh` | 47.9 / 44.2 (distillation); 49.2 / 45.1 (extra sentence); B3 + rewrites 43.4 / 41.8 | `ours/E4_raw_hn_aux`, `ours/E4_raw_hn_rw`, `b3_raw_rw` |
| Batches of model-mined confusions | `--mine 8 --hard_chunk 4` (+ `--mine_frac 0.5 --mine_sample --mine_strict`); `aws/run_mine.sh`, `run_night.sh` | 48.0 / 42.8; 49.2 / 43.3 | `ours/E4_raw_hn_mine`, `ours/E4_raw_hn_mine2` |
| VLM descriptions of the paintings (Qwen2.5-VL-7B) | `tools/vlm_caption.py`, `tools/qwen3_embed.py`; `--cap_dir --cap_token [--cap_score]`; `aws/run_vlm1.sh`, `run_vlm2a.sh`, `run_vlm2b.sh` | 50.8 / 47.0 and 50.8 / 47.8 vs 51.2 / 48.4; stopped by a pre-set validation rule | `ours/E4_final_captok`, `ours/E4_final_capboth` |

The error analysis behind these choices (blind judgements of 40 errors, frozen-CLIP probes, late fusion, VLM name
audit) is in `analysis/`; `analysis/README.md` maps each script to the number it produces.

## Layout

| Folder | Contents |
| --- | --- |
| `ours/` | Our model: modules (`models.py`), losses (`losses.py`), text processing (`text.py`), metrics (`metrics.py`), training and evaluation (`train_ours.py`), tile cache (`cache_tiles.py`), re-ranker |
| `baselines/` | B1–B3 and train-mean centring |
| `tools/` | Image packing, parameter counts, LLM rewrites, VLM captions and embeddings, error viewer |
| `aws/` | GPU queue scripts; on the instance, copy `ours/`, `baselines/`, `tools/` and `aws/` into `~/sr` and run `nohup bash aws/run_<name>.sh > <name>.log 2>&1 &` |
| `analysis/` | Bootstrap tests, error analysis, probes and late-fusion scripts (see `analysis/README.md`) |
| `results/` | Each run's `test.csv`, `history.json` and (where saved) `args.json` |

## Data

SemArt is not in this repository. Download it and keep the layout below (CSV files are tab-separated, latin-1):

```
data/SemArt/semart_{train,val,test}.csv   # 19,244 / 1,069 / 1,069 rows
data/SemArt/Images/*.jpg
```

## Running

Baselines (B1/B2 frozen CLIP, B3 CLIP + LoRA):

```
python baselines/zeroshot.py data/SemArt out/zeroshot
python tools/pack_semart.py data/SemArt data/semart336
python baselines/ft_retrieval.py --data data/semart336 --out out/b3_raw --keep_names --seed 0
```

Our model: cache the 21 views once, then train. E4 + HN-NCE, and the final model (adds image LoRA and the
matching-head loss):

```
python ours/cache_tiles.py --data data/SemArt --out out/feats
C="--data data/SemArt --feats out/feats --text sent --image tiles --local --keep_names --hn_beta 0.5"
python ours/train_ours.py $C --out out/ours/E4_raw_hn --seed 0
python ours/train_ours.py $C --img_lora --images data/semart336/Images --local_loss 0.5 --local_weighted \
    --out out/ours/E4_imglora_hn_raw_lllw --seed 0
```

Each run selects its epoch on validation (sum of R@1/5/10 in both directions) and writes `test.csv` with the test
metrics. Defaults: 15 epochs, patience 3, batch 128, AdamW (LoRA rank 16, lr 1e-4; new modules 2e-4), temperature
100. The image-LoRA runs take about 106 min per seed on one A10G; E4 + HN-NCE about 65 min.

`results/` mirrors `out/` without weights, cached features or score matrices. For `ours/E4_raw_hn_rw`, only seed 0's
`test.csv` was saved; the other two seeds' test R@1 are in the training logs (49.2 / 44.0 and 49.8 / 45.7).

## AI use

Code in this repository was written with AI assistance (Claude) and run by the author, per the CS230 AI policy. In
the error analysis, Claude also acted as the blind judge of the 40 sampled errors (`analysis/error_analysis/`).
