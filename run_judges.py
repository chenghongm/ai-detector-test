#!/usr/bin/env python3
"""Can a general LLM tell AI-written English from human-written English?

Every call is a fresh request: no history,
no web search, no file names, no answer key. The key is only used after all answers are in.
API callers are in llm_callers.py.

    python run_judges.py --smoke    # 1 text, 1 run, 3 calls
    python run_judges.py            # all texts, 3 runs each
    python run_judges.py --texts text_10 text_11 text_12 text_13    # 4 new texts, 36 calls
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
CONCURRENCY = 3  # per model
HINT = "B = an AI or a machine translator wrote it"
NO_HINT = "B = an AI wrote it"


def parse_answer(text: str):
    ans = re.search(r"answer\W*\s*([AB])\b", text, re.I)
    conf = re.search(r"confidence\W*\s*(\d{1,3})", text, re.I)
    reason = re.search(r"reason\W*\s*(.+)", text, re.I | re.S)
    return (ans.group(1).upper() if ans else None,
            int(conf.group(1)) if conf else None,
            " ".join(reason.group(1).split()) if reason else "")


async def one_call(cfg, sem, text_id, prompt, run):
    row = {"model": cfg["model"], "text": text_id, "run": run}
    async with sem:
        t0 = time.perf_counter()
        try:
            out = await CALLERS[cfg["provider"]](cfg, prompt, SYSTEM)
            row["answer"], row["confidence"], row["reason"] = parse_answer(out["text"])
            row.update(raw=out["text"], stop_reason=str(out.get("stop_reason")), input_tokens=out.get("input_tokens"),
                       output_tokens=out.get("output_tokens"), error=None)
        except Exception as e:
            row.update(answer=None, confidence=None, reason="", raw="", error=f"{type(e).__name__}: {str(e)[:300]}")
        row["seconds"] = round(time.perf_counter() - t0, 1)
    print(f"  {row['model']}  {text_id}  run {run}: {row['error'] or row['answer'] or 'NO ANSWER'}", flush=True)
    return row


def report(rows, key, models, runs) -> str:
    lines = ["", "Votes for 'AI or machine' out of the valid runs. * = majority is wrong", ""]
    order = sorted(key, key=lambda t: key[t])
    lines.append(f"{'file':<28}{'truth':<8}" + "".join(f"{m[:22]:<24}" for m in models))
    score = {m: {"ai": [0, 0], "human": [0, 0], "calls": [0, 0]} for m in models}
    for t in order:
        truth = "human" if re.match(r"[5-9]_", key[t]) else "ai"
        cells = ""
        for m in models:
            got = [r["answer"] for r in rows if r["text"] == t and r["model"] == m and r["answer"]]
            b = got.count("B")
            if not got:
                cells += f"{'-':<24}"
                continue
            score[m]["calls"][0] += b if truth == "ai" else len(got) - b
            score[m]["calls"][1] += len(got)
            right = (b * 2 > len(got)) if truth == "ai" else (b * 2 < len(got))
            score[m][truth][0] += right
            score[m][truth][1] += 1
            cells += f"{f'{b}/{len(got)}' + ('' if right else ' *'):<24}"
        lines.append(f"{key[t]:<28}{truth:<8}{cells}")
    lines.append("")
    for m in models:
        s = score[m]
        bad = sum(1 for r in rows if r["model"] == m and not r["answer"])
        lines.append(f"{m}: caught AI {s['ai'][0]}/{s['ai'][1]}, human judged right {s['human'][0]}/{s['human'][1]}, "
                     f"single calls right {s['calls'][0]}/{s['calls'][1]}, no valid answer {bad}")
    return "\n".join(lines)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="1 text, 1 run per model")
    ap.add_argument("--texts", nargs="+", help="only these texts, e.g. text_10 text_11")
    ap.add_argument("--no-hint", action="store_true", help="do not mention machine translation in option B")
    a = ap.parse_args()

    texts = {p.stem: p.read_text(encoding="utf-8") for p in sorted((HERE / "texts").glob("text_*.txt"))}
    if a.texts:
        texts = {t: texts[t] for t in a.texts}
    if a.no_hint:
        assert all(p.count(HINT) == 1 for p in texts.values())
        texts = {t: p.replace(HINT, NO_HINT) for t, p in texts.items()}
    runs = a.runs
    if a.smoke:
        texts, runs = dict(list(texts.items())[:1]), 1
    cfgs = parse_model_specs(a.models)
    for c in cfgs:
        c["thinking"] = True  # same setting for all three: thinking on, default effort
    names = [c["model"] for c in cfgs]
    print(f"{len(texts)} texts x {len(cfgs)} models x {runs} runs = {len(texts) * len(cfgs) * runs} calls")

    jobs = []
    for c in cfgs:
        sem = asyncio.Semaphore(CONCURRENCY)
        jobs += [one_call(c, sem, t, p, r) for r in range(1, runs + 1) for t, p in texts.items()]
    rows = await asyncio.gather(*jobs)

    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    base = out / f"detector_judges_{'nohint_' if a.no_hint else ''}{'smoke_' if a.smoke else ''}{datetime.now():%Y%m%d_%H%M%S}"
    key = {t: f for t, f in json.loads((HERE / "answer_key.json").read_text()).items() if t in texts}
    for r in rows:
        r["file"] = key[r["text"]]
    base.with_suffix(".json").write_text(json.dumps({"models": names, "option_b": NO_HINT if a.no_hint else HINT, "system": SYSTEM, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    cols = ["file", "text", "model", "run", "answer", "confidence", "reason", "seconds", "input_tokens", "output_tokens", "stop_reason", "error"]
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["file"], r["model"], r["run"])))
    txt = report(rows, key, names, runs)
    base.with_suffix(".txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"\nSaved: {base}.txt / .csv / .json")


if __name__ == "__main__":
    asyncio.run(main())
