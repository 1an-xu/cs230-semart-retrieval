# Analysis scripts

Scripts behind the analysis numbers in the final report. Training and evaluation code lives in `ours/`, `baselines/` and `tools/`; these scripts read its outputs (score matrices, cached features) and the SemArt CSVs. All work here was done after the milestone except `bootstrap.py` and `plot_examples.py`.

| Report item | Script | Inputs |
|---|---|---|
| Paired bootstrap, E4 vs B3 (milestone) | `bootstrap.py` | test scores of both models |
| Paired bootstrap over seeds, matching-head loss and mined negatives | `bootstrap_seeds.py` | `out/ours/<run>/seed*/test_scores_raw.pt` |
| 553 errors, 75% same type; 40 sampled cases | `error_analysis/errcases.py` | test scores of E4 + HN-NCE + DINOv2 (names kept, seed 0) |
| Blind judgements: 28 of 40 informative | `error_analysis/judgments.tsv` | one row per case: pick (A/B), confidence, evidence type, note |
| Frozen-CLIP probe: caption cue 82%, whole description 50% | `error_analysis/probe.py` | `tiles_test.pt`, `semart_test.csv` |
| Description's own key sentence 61% | `error_analysis/cue_sentence.py` | same |
| Key sentence alone in the trained model (R@5 57% vs 68%) | `error_analysis/build_evaltext.py`, then `ours/train_ours.py --eval_text` | rewrites JSON |
| Example figure (Tobias, Holy Family) | `error_analysis/example_figure.py` | SemArt test images |
| Late fusion with LLM rewrites (+1.15 over the control) | `fusion/fusion_rewrite.py` | model score matrix, rewrites from `tools/rewrite_gpu.py` (or `fusion/rewrite_local.py`) |
| Late fusion with detail lists (+1.35) | `fusion/fusion_details.py` | detail lists from `tools/details_gpu.py` |
| VLM pilot, stage 1 on validation | `fusion/fusion_vlm.py` | `val_scores.pt` per seed, VLM captions from `tools/vlm_caption.py` |
| VLM name audit (0% surnames, 12–15% title overlap) | `fusion/audit_vlm.py` | VLM captions |

## The blind judgements

The 40 error cases were judged by a multimodal LLM (Claude), not by a person. For each case it read the description in `cases/caseNN.txt` and saw the true and wrong paintings side by side in random A/B order (`errcases.py` writes these composites). It recorded its pick and the evidence in `judgments.tsv` before the key (`errcases_key.json`) was revealed. The caption-style cues in `probe.py` were written after the key was revealed, so the 82% is an optimistic bound.

`case28_rows.json` maps the 28 informative cases to their rows in `semart_test.csv`.

## Running

Run each script from any directory; paths to the data are arguments (see the `Usage` line at the top of each file). On macOS, import torch before numpy or pandas, e.g. `python -c "import torch, runpy, sys; sys.argv=['probe.py', TILES, CSV]; runpy.run_path('analysis/error_analysis/probe.py', run_name='__main__')"`.
