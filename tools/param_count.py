# Parameter counts for the proposal's own modules, at the configuration stated in the proposal doc.
# Tile Transformer: 21 tile embeddings (768-d, frozen CLIP) -> Linear 768->512, + learned position (21) and scale (3)
#   embeddings + a [CLS] token, 2 pre-norm TransformerEncoder layers (d 512, 8 heads, FFN 2048), Linear 512->768.
# Sentence aggregator: up to 16 sentence embeddings (768-d) + position embedding, attention pooling with an MLP
#   scorer 768->256->1, output Linear 768->768.
# Matching head: Linear 768->256 for sentences and for tiles (late interaction), learned global/local mix + temperature.
# Text LoRA: rank 16 on q and v of the 12 CLIP text layers (width 768).
import torch
import torch.nn as nn

n = lambda m: sum(p.numel() for p in m.parameters())
d = 512
tile = nn.ModuleDict(
    {
        "in": nn.Linear(768, d),
        "enc": nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 8, 2048, batch_first=True, norm_first=True), 2
        ),
        "out": nn.Linear(d, 768),
    }
)
tile_extra = 21 * d + 3 * d + d
agg = nn.ModuleDict(
    {"score": nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 1)), "out": nn.Linear(768, 768)}
)
agg_extra = 16 * 768
match = nn.ModuleDict({"s": nn.Linear(768, 256), "t": nn.Linear(768, 256)})
match_extra = 2
lora = 12 * 2 * (16 * 768 + 768 * 16)
R = {
    "tile in-proj": n(tile["in"]),
    "tile pos/scale/CLS": tile_extra,
    "tile 2 layers": n(tile["enc"]),
    "tile out-proj": n(tile["out"]),
    "agg scorer": n(agg["score"]),
    "agg out": n(agg["out"]),
    "agg pos": agg_extra,
    "match proj": n(match),
    "match mix+temp": match_extra,
    "text LoRA": lora,
}
for k, v in R.items():
    print(f"{k:20s} {v:>12,}")
T = n(tile) + tile_extra
A = n(agg) + agg_extra
M = n(match) + match_extra
print(
    f"TOTAL tile {T:,}  agg {A:,}  match {M:,}  lora {lora:,}  ours-from-scratch {T + A + M:,}  all trainable {T + A + M + lora:,}"
)
