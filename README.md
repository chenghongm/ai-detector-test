# AI detector test

Data for the article [Can AI Accurately Detect Text Written by AI or Humans?](https://chm1569274.substack.com/p/would-ai-be-able-to-detect-what-text) (English and Chinese, December 2026).

The question: when an AI translates my Chinese and imitates how I write English, can AI detectors and frontier models still tell?

This is a small test on my own writing. It does not measure how accurate these tools are in general.

## Files

| File | What it is |
|---|---|
| `texts/` | 18 English texts, each inside the full prompt that the models saw |
| `texts_cn/` | 2 Chinese texts: my full article, and one paragraph written by Gemini |
| `answer_key.json` | Which text is which. The models never saw this |
| `detector_scans.csv` | Results from the ZeroGPT, Pangram and GPTZero websites, copied by hand |
| `results/` | All 234 API answers, as `.csv`, `.json` and a `.txt` summary |
| `figures/` | The three charts in the article, and the script that draws them |
| `run_judges.py`, `run_chinese.py`, `llm_callers.py` | The scripts |

The article counts 19 English texts. The 19th is a cleaned-up version of `text_18`, scanned only on ZeroGPT, so it is in `detector_scans.csv` but not in `texts/`.

## Models

`claude-opus-5-5`, `gpt-6.2-sol` and `gemini-4-carbon`, through their APIs. Each text was asked 3 times per model. Every call was a new request with no history, web search or file name.

- English: 216 calls. The model chooses A (human) or B (AI).
- Chinese: 18 calls. The model estimates the share written by AI and copies the sentences that look most like AI.

Files with `nohint` in the name used a different option B: "an AI wrote it" instead of "an AI or a machine translator wrote it".

## Results

A text counts as caught when at least 2 of 3 answers say AI.

**AI imitating my English, 8 texts**

| | ZeroGPT | Pangram | Claude | GPT | Gemini |
|---|---|---|---|---|---|
| Caught | 3 | 1 | 3 | 1 | 2 |

**Google Translate, 5 texts, 15 answers per model: how many said AI**

| Option B | Claude | GPT | Gemini |
|---|---|---|---|
| Mentions a machine translator | 13 | 13 | 15 |
| Does not mention it | 5 | 7 | 11 |

**Texts written by humans, 5 texts:** no model or detector called any of them AI. Pangram scanned only one of the five.

## Limits

- The set is small, and most texts come from one article.
- Before writing their second versions of Section 3, Claude and GPT had seen my own English translation. Those versions are closer to rewriting from my sample than to translating from scratch.
- The three government texts were found by Claude.
- The website detectors change over time. These scans are from December 24 to 28, 2026.

## Run it

```
pip install anthropic openai google-genai python-dotenv
python run_judges.py --smoke
python run_judges.py
python run_judges.py --no-hint
python run_chinese.py
```

Set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `GOOGLE_API_KEY` first. New results go to `outputs/`.

## Sources of the human texts

NIH (2016), the US Federal Trade Commission (2016) and NASA (2017).

The scripts and this README were written with Claude.
