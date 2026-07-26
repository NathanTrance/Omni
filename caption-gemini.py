"""
Audio captioning via Google Gemini (google-genai SDK).

Before running:
    pip install google-genai pandas

Env vars:
    GEMINI_API_KEY       your API key from https://aistudio.google.com/apikey
    GEMINI_MODEL         default: gemini-2.5-flash
    GEMINI_THINKING      set to "1" / "true" to enable thinking mode
    GEMINI_DELAY         seconds between calls, default: 3
"""

import json
import os
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types
from google.genai.errors import ClientError

# ── Config ──────────────────────────────────────────────────────────────────
API_KEY  = os.getenv("GEMINI_API_KEY", "")
MODEL    = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
THINKING = os.getenv("GEMINI_THINKING", "").lower() in ("1", "true", "yes")
DELAY    = float(os.getenv("GEMINI_DELAY", "3"))

if not API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY env var")

AUDIO_DIR  = Path("data/audios")
CSV_PATH   = Path("data/selected_samples.csv")
COL_ANSWER = f"{MODEL}-caption"
COL_REASON = f"{MODEL}-caption-reasoning" if THINKING else None


# ── Helpers ─────────────────────────────────────────────────────────────────
def caption(client: genai.Client, audio_path: Path, max_retries: int = 5) -> tuple[str, str | None]:
    """Send a local WAV to Gemini and return (answer_text, reasoning_text|None)."""
    audio_bytes = audio_path.read_bytes()
    audio_part = types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")

    config_kwargs = {}
    if THINKING:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_budget=4096
        )

    response = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[
                    audio_part,
                    "Hãy mô tả âm thanh này.",
                ],
                config=types.GenerateContentConfig(**config_kwargs),
            )
            break
        except ClientError as exc:
            if exc.code == 429 and attempt < max_retries - 1:
                wait = 2 ** attempt  # 1, 2, 4, 8, 16 seconds
                print(f"  rate-limited, retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
                continue
            raise exc
    if response is None:
        raise RuntimeError("All retries exhausted")

    answer = response.text or ""

    reasoning = None
    if THINKING and response.candidates:
        parts = response.candidates[0].content.parts if response.candidates[0].content else []
        thought_texts = [
            p.text for p in parts
            if p.text and getattr(p, "thought", False)
        ]
        reasoning = "\n".join(thought_texts) if thought_texts else None

    return answer, reasoning


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    df = pd.read_csv(CSV_PATH)
    client = genai.Client(api_key=API_KEY)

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
