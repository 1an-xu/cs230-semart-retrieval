# Text-only list of the visible details each SemArt description mentions (one phrase per line)
# (model from argv, default Qwen2.5-7B-Instruct; greedy). Never sees the image. Output: JSON list aligned with the CSV rows.
import sys, json, time, torch, pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

csvp, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = pd.read_csv(csvp, sep="\t", encoding="latin1")
M = sys.argv[4] if len(sys.argv) > 4 else "Qwen/Qwen2.5-7B-Instruct"
BS = int(sys.argv[5]) if len(sys.argv) > 5 else 32
tk = AutoTokenizer.from_pretrained(M)
tk.padding_side = "left"
dev = "cuda"
m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).to(dev).eval()
SYS = (
    "You read an art-historical text about one painting and list the specific details it says are VISIBLE in the "
    "painting: figures and what they do, objects, animals, clothing, colours, positions (left, right, foreground, "
    "background), inscriptions. One short phrase per line, at most 8 lines, each line starting with '- '. Use only what "
    "the text states and add nothing. Leave out generic subject labels shared by many paintings (such as 'a portrait' "
    "or 'Virgin and Child') unless the text gives no detail at all, and leave out artist names, dates, places of "
    "display, history and interpretation. Names of saints or mythological figures in the scene may stay. Output only "
    "the list."
)
res = json.load(open(out)) if __import__("os").path.exists(out) else []
t0 = time.time()
for i in range(len(res), min(n, len(d)), BS):
    B = d.DESCRIPTION[i : min(i + BS, n)].astype(str).tolist()
    P = [
        tk.apply_chat_template(
            [{"role": "system", "content": SYS}, {"role": "user", "content": t[:3000]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for t in B
    ]
    x = tk(P, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        y = m.generate(**x, max_new_tokens=110, do_sample=False)
    res += [tk.decode(r[x["input_ids"].shape[1] :], skip_special_tokens=True).strip() for r in y]
    json.dump(res, open(out, "w"), indent=0)
    print(f"{len(res)}/{n} ({(time.time() - t0) / 60:.1f} min)", flush=True)
