"""
Structured audio captioning — runs all Qwen Omni models with a system prompt
asking for JSON output (giới_tính, độ_tuổi, vùng_miền, emotion, etc.).

    pip install openai pandas
    set DASHSCOPE_API_KEY=...
    set QWEN_BASE_URL=...
    python caption-qwen-structured.py

Each model writes to column: {model}-structured-caption
"""

import base64
import json
import os
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI, RateLimitError

# ── Config ──────────────────────────────────────────────────────────────────
BASE_URL = os.getenv("QWEN_BASE_URL", "")
API_KEY  = os.getenv("DASHSCOPE_API_KEY", "")
DELAY    = float(os.getenv("QWEN_DELAY", "3"))

if not BASE_URL:
    raise RuntimeError("Set QWEN_BASE_URL env var")
if not API_KEY:
    raise RuntimeError("Set DASHSCOPE_API_KEY env var")

QWEN_MODELS = [
    "qwen3.5-omni-plus",
    "qwen3.5-omni-flash",
    "qwen3-omni-flash",
    "qwen-omni-turbo",
    "qwen2.5-omni-7b",
]

AUDIO_DIR = Path("data/audios")
CSV_PATH  = Path("data/selected_samples.csv")

SYSTEM_PROMPT = (
    "Bạn là một chuyên gia phân tích âm thanh. "
    "Hãy lắng nghe đoạn audio và mô tả một cách toàn diện bằng tiếng Việt. "
    "Hãy suy nghĩ và phân tích tự do, không cần theo format cố định. "
    "Hãy đề cập đến các khía cạnh sau nếu có thể nhận ra từ audio:\n"
    "- Nội dung: người nói đang nói gì? Chủ đề, bối cảnh của cuộc hội thoại.\n"
    "- Bối cảnh âm thanh: có tiếng ồn nền không? Âm thanh môi trường? Không gian trong nhà hay ngoài trời?\n"
    "- Giới tính người nói: nam hay nữ?\n"
    "- Độ tuổi ước tính: trẻ em, thanh niên, trung niên, hay người già?\n"
    "- Vùng miền giọng nói: Bắc, Trung, hay Nam?\n"
    "- Phong cách nói: hội thoại đời thường, kể chuyện, thuyết trình, tranh luận...\n"
    "- Chất lượng âm thanh: rõ ràng hay có tạp âm? Giọng có bị ngắt quãng không?\n"
    "- Cảm xúc: hãy giải thích tại sao bạn nghĩ người nói đang có cảm xúc đó, "
    "dựa trên những dấu hiệu trong giọng nói (tốc độ, cao độ, âm lượng, ngắt nghỉ...). "
    "Sau đó kết luận cảm xúc chính và cảm xúc phụ (nếu có).\n\n"
    "Hãy viết thành một đoạn mô tả mạch lạc, tự nhiên, không dùng bullet points."
)


# ── Helpers ─────────────────────────────────────────────────────────────────
def caption(client: OpenAI, model: str, audio_path: Path, max_retries: int = 5) -> str:
    """Send audio to a Qwen model with structured prompt, return raw text."""
    audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    data_uri = f"data:;base64,{audio_b64}"

    stream = None
    for attempt in range(max_retries):
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio",
                             "input_audio": {"data": data_uri, "format": "wav"}},
                            {"type": "text", "text": "Hãy mô tả âm thanh này."},
                        ],
                    },
                ],
                modalities=["text"],
                stream=True,
            )
            break
        except RateLimitError:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"  rate-limited, retrying in {wait}s")
                time.sleep(wait)
                continue
            raise
    if stream is None:
        raise RuntimeError("All retries exhausted")

    parts = []
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            parts.append(chunk.choices[0].delta.content)
    return "".join(parts)


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    df = pd.read_csv(CSV_PATH)
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    print(f"Endpoint: {BASE_URL}\n")

    for model in QWEN_MODELS:
        col = f"{model}-caption-full"
        if col not in df.columns:
            df[col] = ""

        remaining = sum(1 for _, r in df.iterrows()
                        if not pd.notna(r.get(col)) or not str(r.get(col)).strip())
        if remaining == 0:
            print(f"[DONE] {model} — all rows already have '{col}'")
            continue

        print(f"\n{'='*60}")
        print(f"Model:  {model}")
        print(f"Column: {col}")
        print(f"To do:  {remaining}/{len(df)}")
        print(f"{'='*60}")

        idx = 0
        for _, row in df.iterrows():
            code = row["code"]
            audio_path = AUDIO_DIR / f"{code}.wav"
            if not audio_path.exists():
                print(f"  [SKIP] missing: {audio_path}")
                continue

            if col in df.columns and pd.notna(row.get(col)) and str(row.get(col)).strip():
                continue

            idx += 1
            print(f"  [{idx}/{remaining}] {code}  ({row['duration']:.1f}s)")
            try:
                text = caption(client, model, audio_path)
            except Exception as exc:
                text = f"ERROR: {exc}"

            df.at[row.name, col] = text
            print(f"    -> {text[:200]}")
            df.to_csv(CSV_PATH, index=False)
            time.sleep(DELAY)

    print(f"\nDone. All models processed -> {CSV_PATH}")


if __name__ == "__main__":
    main()
