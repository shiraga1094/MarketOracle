"""Fetch article bodies for the news links (headlines are all the raw files contain).

Only direct links to news sites are fetched. Skipped:
* news.google.com redirect links (~60%): they must first be decoded through Google (~1.5 s each);
* cmoney.tw: mostly forum posts / quote pages, and the site rate-limits (HTTP 429).

Politeness: robots.txt is respected, one request per second per host, a generic browser User-Agent.
Results are appended to data/raw/bodies/bodies.jsonl (one JSON object per link), so the script can
be stopped and resumed; finished links are skipped.

Caveat: a page fetched today may have been edited after its publication time.

    python scripts/fetch_bodies.py                  # all direct links
    python scripts/fetch_bodies.py --limit 200      # quick trial
"""
import argparse
import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse

import _common  # noqa: F401
import pandas as pd
import requests
import trafilatura

from marketoracle.config import load_config, resolve

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
SKIP_HOSTS = ("news.google.com", "cmoney.tw")

ap = argparse.ArgumentParser()
ap.add_argument("--config")
ap.add_argument("--limit", type=int, default=0, help="only this many links (trial)")
ap.add_argument("--hosts", type=int, default=24, help="hosts fetched in parallel")
ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests to the same host")
args = ap.parse_args()

cfg = load_config(args.config)
raw = resolve(cfg, "raw")
out_dir = raw.parent.parent / "bodies" if raw.name == "external" else raw / "bodies"
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / "bodies.jsonl"

links = pd.concat(pd.read_csv(f, dtype=str, usecols=["link"]) for f in sorted((raw / "news").glob("*.csv")))
links = links.link.dropna().drop_duplicates()
links = links[~links.map(lambda u: any(h in urlparse(u).netloc for h in SKIP_HOSTS))]
done = set()
if out.exists():
    with open(out, encoding="utf-8") as fh:
        done = {json.loads(line)["link"] for line in fh if line.strip()}
todo = [u for u in links if u not in done]
if args.limit:
    todo = todo[: args.limit]
by_host = defaultdict(list)
for u in todo:
    by_host[urlparse(u).netloc].append(u)
print(f"{len(links)} direct links, {len(done)} done, {len(todo)} to fetch over {len(by_host)} hosts", flush=True)

lock = threading.Lock()
counter = {"n": 0, "ok": 0, "t0": time.time()}


def robots_for(host: str, sess: requests.Session):
    rp = robotparser.RobotFileParser()
    try:
        r = sess.get(f"https://{host}/robots.txt", timeout=10)
        rp.parse(r.text.splitlines() if r.status_code == 200 else [])
    except requests.RequestException:
        rp.parse([])
    return rp


def work(host: str) -> None:
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA, "Accept-Language": "zh-TW,zh;q=0.9"})
    rp = robots_for(host, sess)
    for u in by_host[host]:
        rec = {"link": u}
        if not rp.can_fetch(UA, u):
            rec.update(status="robots", text="")
        else:
            try:
                r = sess.get(u, timeout=20)
                text = trafilatura.extract(r.text, include_comments=False, include_tables=False) if r.ok else None
                rec.update(status=r.status_code, final_url=r.url, text=text or "")
            except requests.RequestException as e:
                rec.update(status=type(e).__name__, text="")
            time.sleep(args.delay)
        with lock:
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counter["n"] += 1
            counter["ok"] += len(rec["text"]) >= 100
            if counter["n"] % 500 == 0:
                el = time.time() - counter["t0"]
                print(f"{counter['n']}/{len(todo)} fetched, {counter['ok']} with body, "
                      f"{el / 60:.0f} min, ~{(len(todo) - counter['n']) / max(counter['n'] / el, 1e-9) / 60:.0f} min left",
                      flush=True)


with ThreadPoolExecutor(args.hosts) as ex:  # big hosts first, they take longest
    list(ex.map(work, sorted(by_host, key=lambda h: -len(by_host[h]))))
print(f"done: {counter['n']} fetched, {counter['ok']} with body -> {out}")
