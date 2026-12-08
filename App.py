
from flask import Flask, request, jsonify
from flask_cors import CORS
from faster_whisper import WhisperModel
import os
import tempfile

app = Flask(__name__)
CORS(app)

model = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8"
)

@app.route("/")
def home():
    return "Mesin transkripsi aktif!"

@app.route("/transcribe", methods=["POST"])
def transcribe():
    if "file" not in request.files:
        return jsonify({"error": "File tidak ditemukan"}), 400

    uploaded = request.files["file"]

    suffix = os.path.splitext(uploaded.filename)[1] or ".mp3"

    temp = tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False
    )
    temp.close()

    try:
        uploaded.save(temp.name)

        segments, info = model.transcribe(
            temp.name,
            language="id"
        )

        text = " ".join(segment.text.strip() for segment in segments)

        return jsonify({
            "text": text,
            "language": info.language
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if os.path.exists(temp.name):
            os.remove(temp.name)

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000))
    )
