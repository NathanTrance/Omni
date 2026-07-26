"""
Audio captioning via Alibaba Cloud MaaS — Qwen Omni (OpenAI-compatible).

Before running:
    pip install openai pandas

Env vars:
    DASHSCOPE_API_KEY    your MaaS API key
    QWEN_BASE_URL        e.g. https://ws-dx81rv5vdvs80k9c.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
    QWEN_MODEL           default: qwen3-omni-flash (only one that supports thinking)
    QWEN_THINKING        set to "1" / "true" to enable thinking mode (qwen3-omni-flash only)
"""

import base64
import json
import os
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI, RateLimitError

# ── Config ──────────────────────────────────────────────────────────────────
BASE_URL  = os.getenv("QWEN_BASE_URL", "")
API_KEY   = os.getenv("DASHSCOPE_API_KEY", "")
MODEL     = os.getenv("QWEN_MODEL", "qwen3-omni-flash")
THINKING  = os.getenv("QWEN_THINKING", "").lower() in ("1", "true", "yes")
DELAY     = float(os.getenv("QWEN_DELAY", "3"))

if not BASE_URL:
    raise RuntimeError("Set QWEN_BASE_URL env var (your MaaS workspace URL)")
if not API_KEY:
    raise RuntimeError("Set DASHSCOPE_API_KEY env var")

AUDIO_DIR  = Path("data/audios")
CSV_PATH   = Path("data/selected_samples.csv")
COL_ANSWER = f"{MODEL}-caption"
COL_REASON = f"{MODEL}-caption-reasoning" if THINKING else None


# ── Helpers ─────────────────────────────────────────────────────────────────
def caption(client: OpenAI, audio_path: Path, max_retries: int = 5) -> tuple[str, str | None]:
    """Send a local WAV to Qwen Omni and return (answer_text, reasoning_text|None)."""
    audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    data_uri = f"data:;base64,{audio_b64}"

    kwargs: dict = dict(
        model=MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "input_audio",
                 "input_audio": {"data": data_uri, "format": "wav"}},
                {"type": "text", "text": "Hãy mô tả âm thanh này."},
            ],
        }],
        modalities=["text"],
        stream=True,
    )
    if THINKING:
        kwargs["extra_body"] = {"enable_thinking": True}

    stream = None
    for attempt in range(max_retries):
        try:
            stream = client.chat.completions.create(**kwargs)
            break
        except RateLimitError:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"  rate-limited, retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
                continue
            raise
    if stream is None:
        raise RuntimeError("All retries exhausted")

    answer_parts = []
    reason_parts = []
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.content:
            answer_parts.append(delta.content)
        if THINKING and getattr(delta, "reasoning_content", None):
            reason_parts.append(delta.reasoning_content)

    return "".join(answer_parts), ("".join(reason_parts) if THINKING else None)


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    df = pd.read_csv(CSV_PATH)
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    print(f"Endpoint:  {BASE_URL}")
    print(f"Model:     {MODEL}")
    print(f"Thinking:  {'ON' if THINKING else 'OFF'}")
    print(f"Column(s): {COL_ANSWER}" + (f" + {COL_REASON}" if THINKING else "") + "\n")

    idx = 0
    total = len(df)
    for _, row in df.iterrows():
        code = row["code"]
        audio_path = AUDIO_DIR / f"{code}.wav"
        if not audio_path.exists():
            print(f"[SKIP] missing: {audio_path}")
            continue

        if pd.notna(row.get(COL_ANSWER)):
            print(f"[SKIP] already captioned: {code}")
            continue

        idx += 1
        print(f"[{idx}/{total}] {code}  ({row['duration']:.1f}s)")
        try:
            answer, reasoning = caption(client, audio_path)
        except Exception as exc:
            answer, reasoning = f"ERROR: {exc}", None

        df.at[row.name, COL_ANSWER] = answer
        if THINKING and COL_REASON:
            df.at[row.name, COL_REASON] = reasoning
        print(f"  -> {answer[:200]}")
        df.to_csv(CSV_PATH, index=False)
        time.sleep(DELAY)

    print(f"\nDone. {len(df)} rows saved to {CSV_PATH}")


if __name__ == "__main__":
    main()
