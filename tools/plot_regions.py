# Sanity-check page for detected regions: each painting with its boxes, labels and scores drawn on top.
# Usage: plot_regions.py <regions_test.json> <thumbnail dir> <out.html>
import html
import json
import os
import sys

regions, thumbs, out = sys.argv[1:4]
R = json.load(open(regions))
rel = os.path.relpath(thumbs, os.path.dirname(os.path.abspath(out)))
cards = []
for f, boxes in R.items():
    marks = "".join(
        f'<div class="b" style="left:{100 * x1:.1f}%;top:{100 * y1:.1f}%;width:{100 * (x2 - x1):.1f}%;height:{100 * (y2 - y1):.1f}%">'
        f"<span>{html.escape(lab)} {s:.2f}</span></div>"
        for x1, y1, x2, y2, s, lab in boxes
    )
    cards.append(
        f'<figure><div class="w"><img src="{rel}/{html.escape(f)}" alt="">{marks}</div>'
        f"<figcaption>{html.escape(f)} · {len(boxes)} boxes</figcaption></figure>"
    )
n = [len(v) for v in R.values()]
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Region Check</title><style>
:root {{ --bg: #f7f6f3; --ink: #1d1d1f; --muted: #6b6b70; --box: #e8590c; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg: #141416; --ink: #ececee; --muted: #9a9aa2; --box: #ff922b; }} }}
:root[data-theme="dark"] {{ --bg: #141416; --ink: #ececee; --muted: #9a9aa2; --box: #ff922b; }}
body {{ margin: 0; padding: 16px; background: var(--bg); color: var(--ink); font: 14px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 16px; }}
figure {{ margin: 0; }} .w {{ position: relative; line-height: 0; }} .w img {{ width: 100%; border-radius: 6px; }}
.b {{ position: absolute; border: 2px solid var(--box); border-radius: 3px; }}
.b span {{ position: absolute; top: 0; left: 0; background: var(--box); color: #fff; font-size: 11px; line-height: 1.3; padding: 0 3px; white-space: nowrap; }}
figcaption {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
</style></head><body><h1 style="font-size:18px;margin:0 0 4px">Region Check</h1>
<p style="color:var(--muted);margin:0 0 14px">{len(R)} test paintings · {sum(n) / max(len(n), 1):.1f} boxes per painting · {sum(x == 0 for x in n)} with none</p>
<div class="grid">{''.join(cards)}</div></body></html>"""
open(out, "w").write(page)
print("wrote", out)
