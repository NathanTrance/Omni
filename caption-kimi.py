"""
Kimi-Audio-7B-Instruct captioning — paste into a Kaggle notebook (GPU T4 x2 or better).

  model: https://huggingface.co/moonshotai/Kimi-Audio-7B-Instruct

Usage (in a Kaggle cell):
  >>> text = caption("my_audio.wav")
  >>> print(text)

Or batch:
  >>> for path in ["a.wav", "b.wav"]:
  >>>     print(f"{path}: {caption(path)}")
"""

# ── 1. Install dependencies (run once in a Kaggle cell) ────────────────────
# !pip install git+https://github.com/MoonshotAI/Kimi-Audio.git soundfile

# ── 2. Imports ─────────────────────────────────────────────────────────────
import os
import soundfile as sf
import torch
from kimia_infer.api.kimia import KimiAudio

# ── 3. Load model (run once) ───────────────────────────────────────────────
MODEL_ID = "moonshotai/Kimi-Audio-7B-Instruct"
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading {MODEL_ID} on {DEVICE} ...")
model = KimiAudio(model_path=MODEL_ID, load_detokenizer=True)
print("Model loaded.\n")

# ── 4. Sampling params (text-only output) ──────────────────────────────────
sampling_params = {
    "text_temperature": 0.0,          # greedy for captioning
    "text_top_k": 5,
    "text_repetition_penalty": 1.0,
    "text_repetition_window_size": 16,
    # audio params (unused in text-only mode but required)
    "audio_temperature": 0.8,
    "audio_top_k": 10,
    "audio_repetition_penalty": 1.0,
    "audio_repetition_window_size": 64,
}

# ── 5. Caption function ────────────────────────────────────────────────────
CAPTION_PROMPT = (
    "Hãy lắng nghe đoạn audio và mô tả một cách toàn diện bằng tiếng Việt. "
    "Đề cập đến: nội dung người nói đang nói gì, bối cảnh, giới tính, độ tuổi, "
    "vùng miền giọng nói, phong cách nói, chất lượng âm thanh, "
    "và giải thích cảm xúc của người nói dựa trên giọng nói."
)

def caption(audio_path: str, prompt: str = CAPTION_PROMPT) -> str:
    """
    Run Kimi-Audio captioning on a single audio file.
    Returns the model's text response.
    """
    messages = [
        {"role": "user", "message_type": "text", "content": prompt},
        {"role": "user", "message_type": "audio", "content": audio_path},
    ]
    _, text = model.generate(messages, **sampling_params, output_type="text")
    return text.strip()


# ── 6. Quick test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        path = sys.argv[1]
        print(f"Captioning: {path}")
        result = caption(path)
        print(result)
    else:
        print("Usage: python kimiaudio_caption.py <audio.wav>")
        print("Or call caption('audio.wav') from a notebook cell.")
