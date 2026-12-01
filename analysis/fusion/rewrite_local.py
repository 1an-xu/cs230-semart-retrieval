# Usage: rewrite_local.py <semart_test.csv> <out.json> <n>  (Apple MPS or CPU; tools/rewrite_gpu.py is the CUDA version used for the 7B runs)
# Text-only rewrite of each SemArt test description into a short caption-style account of what is visible
# (Qwen2.5-3B-Instruct, greedy). Never sees the image. Output: JSON list aligned with semart_test.csv rows.
import sys, json, time, torch, pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
csvp, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = pd.read_csv(csvp, sep="\t", encoding="latin1")
M = "Qwen/Qwen2.5-3B-Instruct"; tk = AutoTokenizer.from_pretrained(M); tk.padding_side = "left"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float16).to(dev).eval()
SYS = ("You turn art-historical texts about a painting into a short image caption. Write one or two sentences, at most "
       "40 words, saying only what a viewer would SEE in the painting: the figures and what they do, objects, animals, "
       "setting, composition. Leave out artist names, dates, places of display, history and interpretation. If the text "
       "says nothing about what is visible, give the most likely subject in a few words. Output only the caption.")
res = json.load(open(out)) if __import__("os").path.exists(out) else []
t0 = time.time()
for i in range(len(res), min(n, len(d)), 8):
    B = d.DESCRIPTION[i:min(i + 8, n)].astype(str).tolist()
    P = [tk.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": t[:3000]}], tokenize=False, add_generation_prompt=True) for t in B]
    x = tk(P, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        y = m.generate(**x, max_new_tokens=70, do_sample=False)
    res += [tk.decode(r[x["input_ids"].shape[1]:], skip_special_tokens=True).strip() for r in y]
    json.dump(res, open(out, "w"), indent=0)
    print(f"{len(res)}/{n} ({(time.time() - t0) / 60:.1f} min)", flush=True)
