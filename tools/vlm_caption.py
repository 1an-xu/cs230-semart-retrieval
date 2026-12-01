# VLM descriptions of SemArt paintings (direction B): Qwen2.5-VL-7B-Instruct looks at each painting and writes what is
# visible, without the title, artist, date or style. Output: JSON list aligned with the CSV rows; resumable.
# Usage: vlm_caption.py <semart csv> <image dir> <out.json> [n] [model] [batch]
import sys, os, json, time, torch, pandas as pd
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
csvp, imgdir, out = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
M = sys.argv[5] if len(sys.argv) > 5 else "Qwen/Qwen2.5-VL-7B-Instruct"
BS = int(sys.argv[6]) if len(sys.argv) > 6 else 8
PROMPT = ("Describe what is visible in this painting in two or three sentences, at most 60 words: the people and what "
          "they are doing, animals, objects, the setting and the composition, including small but distinctive details. "
          "You may name a figure only if it can be recognised from what is shown, such as a saint's attribute. Never give "
          "the title of the painting, the artist, the date, the period or the style, and do not say which famous work it "
          "is. Output only the description.")
d = pd.read_csv(csvp, sep="\t", encoding="latin1"); files = d.IMAGE_FILE.tolist()[:n]
proc = AutoProcessor.from_pretrained(M, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28); proc.tokenizer.padding_side = "left"
m = Qwen2_5_VLForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16).to("cuda").eval()
res = json.load(open(out)) if os.path.exists(out) else []
msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
chat = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
t0 = time.time()
for i in range(len(res), len(files), BS):
    ims = []
    for f in files[i:i + BS]:
        im = Image.open(f"{imgdir}/{f}"); im.draft("RGB", (1024, 1024)); ims.append(im.convert("RGB"))
    x = proc(text=[chat] * len(ims), images=ims, padding=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        y = m.generate(**x, max_new_tokens=100, do_sample=False)
    res += [proc.decode(r[x["input_ids"].shape[1]:], skip_special_tokens=True).strip() for r in y]
    json.dump(res, open(out, "w"), indent=0)
    if (i // BS) % 10 == 0:
        print(f"{len(res)}/{len(files)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
print("done", len(res), f"{(time.time() - t0) / 60:.1f} min", flush=True)
