# Usage: example_figure.py <test image dir> <out dir>. Fonts are the macOS Arial files.
# Example figures with the queries written under the paintings: what failed (x) and what worked (check).
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
from PIL import Image, ImageDraw, ImageFont
IMG = sys.argv[1]  # directory with the SemArt test images; output goes to sys.argv[2]
OUT = sys.argv[2]
K = {k["case"]: k for k in json.load(open(f"{HERE}/errcases_key.json"))}
F = "/System/Library/Fonts/Supplemental/Arial.ttf"; FB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
fm = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 24)
fh, ft, fq, fqb = ImageFont.truetype(FB, 24), ImageFont.truetype(F, 22), ImageFont.truetype(F, 21), ImageFont.truetype(FB, 21)
GREEN, RED, GREY, INK = (30, 130, 60), (190, 50, 40), (110, 110, 110), (35, 35, 35)
def ordinal(n): return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
def short(s, n=46): return s if len(s) <= n else s[: n - 1].rstrip() + "…"
def wrap(d, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= width: cur = t
        else: lines.append(cur); cur = w
    return lines + [cur]
QUERIES = {
 13: [("x", "Description's own sentence, frozen CLIP: true painting ranked 92nd", "“They reached the Tigris, where Tobias was attacked by a gigantic fish.”"),
      ("x", "Whole description: frozen CLIP ranks it 9th, our trained model 2nd", "“The story is recounted in the Book of Tobit. … Tobias was attacked by a gigantic fish …”"),
      ("ok", "Caption-style cue, frozen CLIP: true painting ranked 1st", "“Tobias with the archangel Raphael and a large fish”")],
 5:  [("x", "Description's own sentence, frozen CLIP: true painting ranked 49th", "“The Christ Child stands upright on the stone parapet, lovingly embraced by the Virgin.”"),
      ("x", "Whole description: frozen CLIP ranks it 10th, our trained model 3rd", "“… expanded into a Holy Family with the foster father Joseph. The Christ Child stands upright on the stone parapet …”"),
      ("ok", "Caption-style cue, frozen CLIP: true painting ranked 5th", "“the Holy Family with Joseph, the Virgin breastfeeding the Christ Child standing on a stone parapet”")],
 36: [("q", "Query (whole description): our model ranks the true painting 4th", "“The picture was painted for the church of the Convent of the Rosary in Madrid, along with Saint Rose of Lima.”"),
      ("n", "No rewording helps: nothing visible is named; only knowing that the Rosary is a Dominican devotion points to St Dominic.", "")],
 17: [("q", "Query (whole description): our model ranks the true painting 2nd", "“The picture shows one of the predella paintings of the Altar of the Eucharist by Sassetta.”"),
      ("n", "No rewording helps: the text names no visual content, and the top-1 is another predella panel.", "")],
 18: [("q", "Query (whole description): our model ranks the true painting 2nd", "“A few years later, during his second stay in Saxony, Bellotto depicted the demolition of this Gothic church. There exists an almost identical version in the Gemäldegalerie, Dresden.”"),
      ("n", "No rewording helps: the two versions are nearly identical.", "")]}
for c, name in [(13, "ex2_tobias"), (5, "ex2_holyfamily"), (36, "ex2_dominic"), (17, "ex2_sassetta"), (18, "ex2_bellotto")]:
    k = K[c]; H = 440
    ims = [Image.open(f"{IMG}/{f}").convert("RGB") for f in (k["true_file"], k["wrong_file"])]
    ims = [im.resize((round(im.width * H / im.height), H)) for im in ims]
    cw = [max(im.width, 420) for im in ims]; W = max(cw[0] + cw[1] + 100, 1100); top = 96
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    blocks = []
    for kind, head, q in QUERIES[c]:
        hl = wrap(tmp, head, fqb if kind != "n" else fq, W - 90); ql = wrap(tmp, q, fq, W - 90) if q else []
        blocks.append((kind, hl, ql))
    qh = sum(16 + 28 * (len(hl) + len(ql)) for _, hl, ql in blocks) + 20
    cv = Image.new("RGB", (W, top + H + 30 + qh), "white"); d = ImageDraw.Draw(cv)
    x = 20
    for j, im in enumerate(ims):
        col = GREEN if j == 0 else RED
        head = f"True painting · our rank: {ordinal(k['rank_true'])}" if j == 0 else "Our model's top-1 (wrong)"
        d.text((x, 14), head, font=fh, fill=col); d.text((x, 46), short(k["true_title"] if j == 0 else k["wrong_title"]), font=ft, fill=INK)
        d.text((x, 70), short(k["true_author"] if j == 0 else k["wrong_author"], 50), font=ft, fill=GREY)
        cv.paste(im, (x, top)); d.rectangle([x - 3, top - 3, x + im.width + 2, top + H + 2], outline=col, width=4); x += cw[j] + 60
    y = top + H + 30
    d.line([(20, y - 12), (W - 20, y - 12)], fill=(210, 210, 210), width=2)
    for kind, hl, ql in blocks:
        mark, col = {"x": ("✗", RED), "ok": ("✓", GREEN), "q": ("•", INK), "n": ("", GREY)}[kind]
        if mark: d.text((22, y - 2), mark, font=fm, fill=col)
        for ln in hl: d.text((54, y), ln, font=fqb if kind != "n" else fq, fill=col if kind in ("x", "ok") else (INK if kind == "q" else GREY)); y += 28
        for ln in ql: d.text((54, y), ln, font=fq, fill=INK); y += 28
        y += 16
    cv.save(f"{OUT}/{name}.png", optimize=True); print(name, cv.size)
