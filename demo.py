"""Demo viewer — serves audio + ground truth + all model captions side by side.

    pip install flask pandas
    python demo.py
    # open http://localhost:5000

New caption columns in the CSV are picked up automatically on refresh.
"""

import json
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, send_file

app = Flask(__name__)

CSV_PATH  = Path("data/tung_qwen.csv")
AUDIO_DIR = Path("data/audios")

GT_FIELDS = ["giới tính", "độ tuổi", "vùng miền giọng nói",
             "phân loại phong cách", "cảm xúc chính", "cảm xúc phụ"]


def load_data():
    df = pd.read_csv(CSV_PATH)
    caption_cols = [c for c in df.columns if "-caption" in c]

    # Sort: group related columns (bare next to -full, -reasoning variants)
    def _sort_key(name: str):
        for suffix in ("-full", "-reasoning"):
            if name.endswith(suffix):
                return (name[: -len(suffix)], 1)
        return (name, 0)

    model_names = sorted(
        [c.replace("-caption", "") for c in caption_cols],
        key=_sort_key,
    )

    samples = []
    for _, row in df.iterrows():
        code = row["code"]

        gt = {}
        for json_col in ["content", "transcript_content"]:
            val = row.get(json_col)
            if pd.notna(val):
                try:
                    gt.update(json.loads(str(val)))
                except (json.JSONDecodeError, TypeError):
                    pass

        models = {}
        for col, name in zip(caption_cols, model_names):
            val = row.get(col)
            if pd.notna(val) and str(val).strip():
                models[name] = str(val)

        samples.append({
            "code": code,
            "audio_url": f"/audio/{code}.wav",
            "gt": {k: gt.get(k, "") for k in GT_FIELDS},
            "models": models,
        })

    return {"all_models": model_names, "samples": samples}


@app.route("/")
def index():
    return render_template("demo.html")


@app.route("/samples")
def samples():
    return jsonify(load_data())


@app.route("/audio/<filename>")
def audio(filename):
    path = AUDIO_DIR / filename
    if not path.exists():
        return "not found", 404
    return send_file(path, mimetype="audio/wav")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
