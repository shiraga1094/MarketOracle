import os
import pandas as pd, glob
from transformers import AutoTokenizer
n=pd.read_pickle("data/processed/news.pkl").drop_duplicates("text_id").sample(5000,random_state=0)
for m in ["yiyanghkust/finbert-tone-chinese","BAAI/bge-m3"]:
    t=AutoTokenizer.from_pretrained(m); unk=t.unk_token_id; tot=u=s=0
    for x in n.title:
        ids=t(x,add_special_tokens=False)["input_ids"]; tot+=len(ids); k=sum(i==unk for i in ids); u+=k; s+=k>0
    print(m,"UNK token share %.2f%%, titles with >=1 UNK %.1f%%"%(100*u/tot,100*s/len(n)))
t=AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone-chinese")
for x in n.title.iloc[:3]: print(x, "->", " ".join(t.tokenize(x)))
for f in glob.glob(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")) + "/**/*finbert-tone-chinese*/**/README.md",recursive=True)[:1]: print(open(f).read()[:1200])
