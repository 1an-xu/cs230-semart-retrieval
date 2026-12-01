# Qwen3-Embedding-0.6B vectors for direction B: the VLM description of every painting (document side) and every
# SemArt description used as a query (raw text, names kept; for test also names masked, as train_ours.py masks them).
# Output in <out>: cap_<split>.pt and q_<split>.pt [N, 1024] (normalised, fp16), q_test_masked.pt.
# Usage (from the repo root): qwen3_embed.py <SemArt csv dir> <captions dir with vlm_<split>.json> <out dir>
import sys, os, json, torch, pandas as pd, torch.nn.functional as F
sys.path.insert(0, "ours")
from text import mask
from transformers import AutoModel, AutoTokenizer
data, capdir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
m = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.float16).to("cuda").eval()
PRE = "Instruct: Given an art-historical description of a painting, retrieve a description of what the painting shows\nQuery: "
def enc(L, pre=""):
    E = []
    with torch.no_grad():
        for i in range(0, len(L), 64):
            b = tok([pre + t for t in L[i:i + 64]], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            E.append(F.normalize(m(**b).last_hidden_state[:, -1].float(), dim=-1).half().cpu())
    return torch.cat(E)
for s in ["train", "val", "test"]:
    d = pd.read_csv(f"{data}/semart_{s}.csv", sep="\t", encoding="latin1")
    C = json.load(open(f"{capdir}/vlm_{s}.json")); assert len(C) == len(d), (s, len(C), len(d))
    torch.save(enc(C), f"{out}/cap_{s}.pt")
    torch.save(enc(d.DESCRIPTION.astype(str).tolist(), PRE), f"{out}/q_{s}.pt")
    if s == "test":
        torch.save(enc([mask(str(t), a) for t, a in zip(d.DESCRIPTION, d.AUTHOR)], PRE), f"{out}/q_test_masked.pt")
    print(s, "done", flush=True)
open(f"{out}/DONE", "w").write("ok")
