"""API callers used by run_judges.py and run_chinese.py (Anthropic, OpenAI, Google).

Set ANTHROPIC_API_KEY, OPENAI_API_KEY and GOOGLE_API_KEY in the environment or in a .env file.
"""

import asyncio
import os
from typing import Dict

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import anthropic
import openai
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

MAX_OUTPUT_TOKENS = 8000
ALWAYS_THINKING_MODEL_PREFIXES = ("claude-opus-5-5", "claude-fable-", "claude-mythos-")
KEY_NAMES = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google": "GOOGLE_API_KEY"}


def parse_model_specs(model_list):
    """['anthropic/claude-opus-5-5', ...] -> config dicts"""
    cfgs = []
    for spec in model_list:
        provider, model = spec.split("/", 1)
        cfgs.append({"provider": provider, "model": model, "api_key_env": os.getenv(KEY_NAMES[provider], "")})
    return cfgs


async def call_anthropic(model_cfg: dict, prompt: str, system: str) -> dict:
    raw_key = model_cfg.get("api_key_env") or ""
    api_key = raw_key.strip().strip("'\"").strip()
    if not api_key:
        raise ValueError(f"Missing API key for Anthropic model '{model_cfg['model']}'. Set ANTHROPIC_API_KEY in .env.")
    client = anthropic.AsyncAnthropic(api_key=api_key, timeout=60.0)
    model_name = model_cfg["model"]
    if model_cfg.get("thinking") or model_name.startswith(ALWAYS_THINKING_MODEL_PREFIXES):
        # Thinking on (or can't be turned off on this model); request a summary so it can be recorded.
        thinking = {"type": "adaptive", "display": "summarized"}
    else:
        thinking = {"type": "disabled"}
    max_retries = 3
    for attempt in range(max_retries):
        try:
            msg = await client.messages.create(
                model=model_name,
                max_tokens=MAX_OUTPUT_TOKENS,
                thinking=thinking,
                system=system,
                messages=[*model_cfg.get("history", []), {"role": "user", "content": prompt}],
            )
            parts = [block.text for block in msg.content if block.type == "text"]
            thoughts = [block.thinking for block in msg.content if block.type == "thinking" and block.thinking]
            return {
                # Anthropic reports one output count that includes thinking.
                "input_tokens": getattr(getattr(msg, "usage", None), "input_tokens", None),
                "output_tokens": getattr(getattr(msg, "usage", None), "output_tokens", None),
                "text": "\n".join(parts),
                "stop_reason": msg.stop_reason,
                "thinking": "\n".join(thoughts) or None,
            }
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            await asyncio.sleep(2 ** attempt)


OPENAI_MIN_EFFORT: Dict[str, str] = {}


_EFFORT_FALLBACK = {"none": "minimal", "minimal": "low"}


async def call_openai(model_cfg: dict, prompt: str, system: str) -> dict:
    raw_key = model_cfg.get("api_key_env") or ""
    api_key = raw_key.strip().strip("'\"").strip()
    if not api_key:
        key_name = model_cfg.get("api_key_name", "OPENAI_API_KEY")
        raise ValueError(f"Missing API key for model '{model_cfg['model']}'. Set {key_name} in .env.")
    client = openai.AsyncOpenAI(api_key=api_key, base_url=model_cfg.get("base_url"), timeout=60.0)
    max_retries = 3
    model_name = model_cfg["model"]
    
    is_reasoning_model = model_name.lower().startswith(("o1", "o3"))
    messages = []
    if system and not is_reasoning_model:
        messages.append({"role": "system", "content": system})
    elif system and is_reasoning_model:
        prompt = f"System Instruction: {system}\n\nUser Prompt: {prompt}"
        
    messages.extend(model_cfg.get("history", []))
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "model": model_name,
        "messages": messages,
    }
    supports_effort = model_name.lower().startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))
    if supports_effort:
        # on -> "medium" (OpenAI's documented default); off -> lowest level this model accepts.
        kwargs["reasoning_effort"] = (model_cfg.get("effort") or "medium") if model_cfg.get("thinking") else OPENAI_MIN_EFFORT.get(model_name, "none")

    for attempt in range(max_retries + 2):
        try:
            resp = await client.chat.completions.create(
                **kwargs,
                max_completion_tokens=MAX_OUTPUT_TOKENS,
            )

            choice = resp.choices[0]
            usage = getattr(resp, "usage", None)
            details = getattr(usage, "completion_tokens_details", None) if usage else None
            return {
                "reasoning_effort": kwargs.get("reasoning_effort"),
                "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
                "input_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                "output_tokens": getattr(usage, "completion_tokens", None) if usage else None,
                "text": choice.message.content or "",
                "stop_reason": choice.finish_reason,
                # Chat Completions doesn't return OpenAI reasoning; some compatible endpoints expose reasoning_content.
                "thinking": getattr(choice.message, "reasoning_content", None) or None,
            }
        except Exception as e:
            effort = kwargs.get("reasoning_effort")
            if effort in _EFFORT_FALLBACK and "reasoning_effort" in str(e).lower():
                # This model rejects the level (e.g. gpt-6.1-sol has no none/minimal): step up once, remember it.
                kwargs["reasoning_effort"] = OPENAI_MIN_EFFORT[model_name] = _EFFORT_FALLBACK[effort]
                continue
            if attempt == max_retries - 1:
                raise e
            await asyncio.sleep(2 ** attempt)


GEMINI_THINKING_LEVEL: Dict[str, str] = {}


def _gemini_contents(model_cfg: dict, prompt: str):
    """Gemini uses role 'model' for the assistant and a parts list per turn."""
    hist = model_cfg.get("history") or []
    if not hist:
        return prompt
    turns = [{"role": "model" if h["role"] == "assistant" else "user", "parts": [{"text": h["content"]}]} for h in hist]
    return turns + [{"role": "user", "parts": [{"text": prompt}]}]


async def call_google(model_cfg: dict, prompt: str, system: str) -> dict:
    raw_key = model_cfg.get("api_key_env") or ""
    api_key = raw_key.strip().strip("'\"").strip()
    if not api_key:
        api_key = os.getenv("GOOGLE_API_KEY", "").strip().strip("'\"").strip()
    if not api_key:
        raise ValueError(f"Missing API key for Google model '{model_cfg['model']}'. Set GOOGLE_API_KEY in .env.")
    client = genai.Client(api_key=api_key)

    model_name = model_cfg["model"].strip()
    if model_name.startswith("models/"):
        model_name = model_name[7:]

    max_retries = 3
    for attempt in range(max_retries):
        # Gemini 2.x turns thinking off with budget 0. Gemini 3+ can't turn it off: use the lowest
        # level the model accepts (MINIMAL, or LOW on models that reject MINIMAL).
        if model_cfg.get("thinking"):
            # Model's default thinking level, with thought summaries returned.
            if model_cfg.get("effort") and not model_name.startswith("gemini-2"):
                thinking = genai_types.ThinkingConfig(thinking_level=model_cfg["effort"].upper(), include_thoughts=True)
            else:
                thinking = genai_types.ThinkingConfig(include_thoughts=True)
        elif model_name.startswith("gemini-2"):
            thinking = genai_types.ThinkingConfig(thinking_budget=0)
        else:
            level = GEMINI_THINKING_LEVEL.get(model_name, "MINIMAL")
            thinking = genai_types.ThinkingConfig(thinking_level=level, include_thoughts=True)
        config = genai_types.GenerateContentConfig(
            system_instruction=system or None,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            thinking_config=thinking,
        )
        try:
            try:
                resp = await client.aio.models.generate_content(model=model_name, contents=_gemini_contents(model_cfg, prompt), config=config)
            except genai_errors.ClientError as level_err:
                if "Thinking level MINIMAL is not supported" not in str(level_err):
                    raise
                GEMINI_THINKING_LEVEL[model_name] = "LOW"
                config.thinking_config = genai_types.ThinkingConfig(thinking_level="LOW", include_thoughts=True)
                resp = await client.aio.models.generate_content(model=model_name, contents=_gemini_contents(model_cfg, prompt), config=config)
            cand = resp.candidates[0] if resp.candidates else None
            parts = (cand.content.parts or []) if cand and cand.content else []
            thoughts = [p.text for p in parts if p.thought and p.text]
            um = getattr(resp, "usage_metadata", None)
            return {
                "reasoning_tokens": getattr(um, "thoughts_token_count", None) if um else None,
                "input_tokens": getattr(um, "prompt_token_count", None) if um else None,
                "output_tokens": getattr(um, "candidates_token_count", None) if um else None,
                "text": "".join(p.text for p in parts if p.text and not p.thought),
                "stop_reason": cand.finish_reason.name if cand and cand.finish_reason else None,
                "thinking": "\n".join(thoughts) or None,
            }
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            await asyncio.sleep(2 ** attempt)


CALLERS = {"anthropic": call_anthropic, "openai": call_openai, "google": call_google}
