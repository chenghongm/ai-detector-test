#!/usr/bin/env python3
"""Ask general LLMs how much of a Chinese text was written by an AI.

2 texts x 3 models x 3 runs = 18 calls. Fresh request every time: no history, no web search,
no file names, no hint about who wrote what. Open question instead of A/B, because the full
article is mostly human with a few sentences copied from Gemini.

    python run_chinese.py --smoke
    python run_chinese.py
"""

import argparse
import asyncio
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from llm_callers import CALLERS, parse_model_specs  # noqa: E402

DEFAULT_MODELS = ["anthropic/claude-opus-5-5", "openai/gpt-6.2-sol", "google/gemini-4-carbon"]
SYSTEM = "Follow the answer format exactly."
CONCURRENCY = 3
TEXTS = {"cn_full": "Chinese article (human + a few Gemini sentences)", "cn_gemini": "one paragraph by Gemini"}

PROMPT = """Read the Chinese text below. How much of this Chinese was written by an AI?

Do not search the web. Judge only from the text itself.
Answer in this format:
AI share: 0-100 (0 = a human wrote all of it, 100 = an AI wrote all of it)
Confidence: 0-100
Sentences: copy up to 3 sentences that look most like AI, word for word, one per line. Write None if there are none.
Comment: two or three sentences in Chinese

TEXT:

"""


def parse(text):
    share = re.search(r"AI share\W*\s*(\d{1,3})", text, re.I)
    conf = re.search(r"Confidence\W*\s*(\d{1,3})", text, re.I)
    sents = re.search(r"Sentences\W*?[:：]\**\s*(.*?)(?=\n\W*Comment\W*?[:：]|\Z)", text, re.I | re.S)
    comm = re.search(r"Comment\W*?[:：]\**\s*(.+)", text, re.I | re.S)
    return {"ai_share": int(share.group(1)) if share else None,
            "confidence": int(conf.group(1)) if conf else None,
            "sentences": sents.group(1).strip() if sents else "",
            "comment": " ".join(comm.group(1).split()) if comm else ""}


async def one_call(cfg, sem, name, text, run):
    row = {"text": name, "model": cfg["model"], "run": run}
    async with sem:
        t0 = time.perf_counter()
        try:
            out = await CALLERS[cfg["provider"]](cfg, PROMPT + text, SYSTEM)
            row.update(parse(out["text"]), raw=out["text"], stop_reason=str(out.get("stop_reason")), error=None)
        except Exception as e:
            row.update(ai_share=None, confidence=None, sentences="", comment="", raw="", error=f"{type(e).__name__}: {str(e)[:300]}")
        row["seconds"] = round(time.perf_counter() - t0, 1)
    print(f"  {name}  {row['model']}  run {run}: {row['error'] or row['ai_share']}", flush=True)
    return row


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="short text only, 1 run per model")
    a = ap.parse_args()
    texts = {n: (HERE / "texts_cn" / f"{n}.txt").read_text(encoding="utf-8").strip() for n in TEXTS}
    runs = a.runs
    if a.smoke:
        texts, runs = {"cn_gemini": texts["cn_gemini"]}, 1
    cfgs = parse_model_specs(a.models)
    for c in cfgs:
        c["thinking"] = True  # same setting as run_judges.py
    print(f"{len(texts)} texts x {len(cfgs)} models x {runs} runs = {len(texts) * len(cfgs) * runs} calls")
    jobs = []
    for c in cfgs:
        sem = asyncio.Semaphore(CONCURRENCY)
        jobs += [one_call(c, sem, n, t, r) for r in range(1, runs + 1) for n, t in texts.items()]
    rows = sorted(await asyncio.gather(*jobs), key=lambda r: (r["text"], r["model"], r["run"]))

    lines = []
    for n in texts:
        lines += ["", f"=== {n}: {TEXTS[n]}"]
        for r in (r for r in rows if r["text"] == n):
            lines.append(f"\n{r['model']} run {r['run']}: AI share {r['ai_share']}, confidence {r['confidence']}" + (f", ERROR {r['error']}" if r["error"] else ""))
            lines.append("  sentences: " + r["sentences"].replace("\n", "\n             "))
            lines.append("  comment: " + r["comment"])
    txt = "\n".join(lines)
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    base = out / f"chinese_judges_{'smoke_' if a.smoke else ''}{datetime.now():%Y%m%d_%H%M%S}"
    base.with_suffix(".json").write_text(json.dumps({"prompt": PROMPT, "system": SYSTEM, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    base.with_suffix(".txt").write_text(txt, encoding="utf-8")
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["text", "model", "run", "ai_share", "confidence", "sentences", "comment", "seconds", "stop_reason", "error"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(txt)
    print(f"\nSaved: {base}.txt / .csv / .json")


if __name__ == "__main__":
    asyncio.run(main())
