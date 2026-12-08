# Score one LLM (PAIR_MODEL env) on out/gold300.csv with the classify.py prompts.
# usage: PAIR_MODEL=<path> python eval_gold.py <name>
import sys, time
import pandas as pd
from common import OUT, make_llm
from classify import run

name = sys.argv[1]
g = pd.read_csv(OUT / "gold300.csv").fillna("")
llm = make_llm()
t0 = time.time()
level, sector = run(llm, g.title.tolist())
sec = time.time() - t0
g["p_level"], g["p_sector"] = level, sector
acc = (g.p_level == g.level).mean()
f1 = []
for c in ["macro", "sector", "company"]:
    tp = ((g.p_level == c) & (g.level == c)).sum()
    p = tp / max((g.p_level == c).sum(), 1); r = tp / max((g.level == c).sum(), 1)
    f1.append(0 if tp == 0 else 2 * p * r / (p + r))
s = g[(g.level == "sector") & (g.p_level == "sector")]
sec_acc = (s.p_sector == s.sector).mean() if len(s) else float("nan")
pred = g.p_level.value_counts().to_dict()
line = (f"| {name} | {acc:.3f} | {sum(f1)/3:.3f} | {f1[0]:.2f} / {f1[1]:.2f} / {f1[2]:.2f} | "
        f"{sec_acc:.2f} ({len(s)}) | {pred} | {len(g)/sec:.1f} |")
print(line)
with open(OUT / "model_compare.md", "a") as f:
    f.write(line + "\n")
g.to_csv(OUT / f"gold300_pred_{name}.csv", index=False)
