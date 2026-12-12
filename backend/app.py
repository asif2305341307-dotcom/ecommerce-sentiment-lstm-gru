"""
E-commerce Review Sentiment API  (LSTM vs GRU)
------------------------------------------------
Run locally :  python backend/app.py            -> http://127.0.0.1:5000
Run in Colab:  see colab/Colab_Backend.ipynb     (this single file is all Colab needs)

Models are the ones trained in the notebook:
    ecommerce_lstm_model.keras, ecommerce_gru_model.keras, ecommerce_tokenizer.json
Drop them into backend/models/ (any file name containing "lstm" / "gru" / "token")
or upload them from the web UI (Connect page).
"""
import json
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", BASE / "models")).resolve()
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", BASE.parent / "frontend")).resolve()
API_TOKEN = os.environ.get("API_TOKEN", "").strip()      # optional; set when exposed publicly (Colab)
MAX_UPLOAD_MB = 300
MAX_TEXTS_PER_REQUEST = 500
DEFAULT_MAX_LEN = 200                                      # MAX_LEN used in the notebook

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# ----------------------------------------------------------------- preprocessing
def clean_text(text):
    """Identical to clean_text() in the notebook."""
    text = str(text).lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class KerasLikeTokenizer:
    """Re-implements Tokenizer.texts_to_sequences from the saved tokenizer JSON,
    so inference does not depend on a particular Keras version."""

    def __init__(self, json_text):
        cfg = json.loads(json_text)["config"]
        wi = cfg["word_index"]
        self.word_index = json.loads(wi) if isinstance(wi, str) else wi
        self.num_words = cfg.get("num_words")
        self.oov_token = cfg.get("oov_token")
        self.oov_index = self.word_index.get(self.oov_token) if self.oov_token else None

    def encode(self, cleaned_words):
        out = []
        for w in cleaned_words:
            i = self.word_index.get(w)
            if i is not None and (not self.num_words or i < self.num_words):
                out.append(i)
            elif self.oov_index is not None:
                out.append(self.oov_index)
        return out


def pad_post(seq, maxlen):
    seq = seq[:maxlen]                       # truncating="post"
    return seq + [0] * (maxlen - len(seq))   # padding="post"


# ----------------------------------------------------------------- model store
class Store:
    def __init__(self):
        self.lock = threading.RLock()
        self.models = {}          # "LSTM"/"GRU" -> keras model
        self.tokenizer = None
        self.max_len = DEFAULT_MAX_LEN
        self.tf_error = None
        self.errors = {}
        self.files = {}
        self._tf = None

    def tf(self):
        if self._tf is None and self.tf_error is None:
            try:
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
                import tensorflow as tf   # noqa
                self._tf = tf
            except Exception as e:        # TensorFlow not installed
                self.tf_error = f"TensorFlow could not be imported: {e}"
        return self._tf

    @staticmethod
    def _find(patterns, exts):
        if not MODEL_DIR.exists():
            return None
        for p in sorted(MODEL_DIR.iterdir()):
            n = p.name.lower()
            if p.suffix.lower() in exts and any(k in n for k in patterns):
                return p
        return None

    def load(self):
        with self.lock:
            self.models, self.errors, self.files = {}, {}, {}
            tok = self._find(["token"], {".json"})
            if tok:
                try:
                    self.tokenizer = KerasLikeTokenizer(tok.read_text(encoding="utf-8"))
                    self.files["tokenizer"] = tok.name
                except Exception as e:
                    self.tokenizer = None
                    self.errors["tokenizer"] = f"Invalid tokenizer file: {e}"
            else:
                self.tokenizer = None
            tf = self.tf()
            if tf is None:
                return
            for kind in ("LSTM", "GRU"):
                f = self._find([kind.lower()], {".keras", ".h5"})
                if not f:
                    continue
                try:
                    m = tf.keras.models.load_model(f, compile=False)
                    self.models[kind] = m
                    self.files[kind] = f.name
                    shape = m.input_shape
                    if isinstance(shape, (list, tuple)) and len(shape) > 1 and shape[1]:
                        self.max_len = int(shape[1])
                except Exception as e:
                    self.errors[kind] = f"Could not load {f.name}: {e}"

    def ready(self):
        return bool(self.models) and self.tokenizer is not None

    def predict_probs(self, kind, batch):
        import numpy as np
        m = self.models[kind]
        x = np.asarray(batch, dtype="int32")
        return m.predict(x, batch_size=256, verbose=0).ravel().tolist()


store = Store()


# ----------------------------------------------------------------- helpers
@app.after_request
def cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-API-Key"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Cache-Control"] = "no-store" if request.path.startswith("/api/") else "no-cache"
    return resp


@app.before_request
def guard():
    if request.method == "OPTIONS":
        return ("", 204)
    if API_TOKEN and request.path.startswith("/api/") and request.path != "/api/health":
        if request.headers.get("X-API-Key", "") != API_TOKEN:
            return jsonify(error="This backend needs an access key. Add it under Connect → Backend."), 401


def err(msg, code=400):
    return jsonify(error=msg), code


def require_ready():
    if not store.ready():
        missing = []
        if store.tf_error:
            return err(store.tf_error + " Run: pip install tensorflow", 503)
        if not store.models:
            missing.append("LSTM/GRU model files")
        if store.tokenizer is None:
            missing.append("tokenizer JSON")
        return err("Not ready. Missing: " + ", ".join(missing) + ". Open Connect to add them.", 503)
    return None


def encode(text):
    words = clean_text(text).split(" ") if clean_text(text) else []
    words = words[: store.max_len]
    return words, pad_post(store.tokenizer.encode(words), store.max_len)


def verdict(p):
    pos = p >= 0.5
    return {
        "label": "Positive" if pos else "Negative",
        "positive_probability": round(p, 6),
        "confidence": round(p if pos else 1 - p, 6),
    }


# ----------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    store.tf()
    return jsonify(
        status="ready" if store.ready() else "needs_files",
        tensorflow=store._tf is not None,
        tensorflow_version=getattr(store._tf, "__version__", None),
        tensorflow_error=store.tf_error,
        models={k: k in store.models for k in ("LSTM", "GRU")},
        tokenizer=store.tokenizer is not None,
        files=store.files,
        errors=store.errors,
        max_len=store.max_len,
        auth_required=bool(API_TOKEN),
    )


@app.post("/api/predict")
def predict():
    bad = require_ready()
    if bad:
        return bad
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if not text:
        return err("Write or paste a review first.")
    if len(text) > 10000:
        return err("Review is too long (limit 10,000 characters).")
    words, seq = encode(text)
    if not words:
        return err("The review has no letters or digits after cleaning.")
    out = {"tokens": len(words), "truncated": len(clean_text(text).split(" ")) > store.max_len, "models": {}}
    with store.lock:
        for kind in store.models:
            t0 = time.perf_counter()
            p = store.predict_probs(kind, [seq])[0]
            out["models"][kind] = {**verdict(p), "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
    labels = {v["label"] for v in out["models"].values()}
    out["agree"] = len(labels) == 1 if len(out["models"]) > 1 else None
    return jsonify(out)


@app.post("/api/explain")
def explain():
    """Word importance by occlusion: drop one word at a time and measure how
    much P(positive) changes. Positive score = word pushes toward Positive."""
    bad = require_ready()
    if bad:
        return bad
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    kind = str(data.get("model", "LSTM")).upper()
    if kind not in store.models:
        return err(f"{kind} model is not loaded.")
    words, seq = encode(text)
    if not words:
        return err("Nothing to explain.")
    with store.lock:
        base_ids = store.tokenizer.encode(words)
        variants = [pad_post(base_ids, store.max_len)]
        # words that are dropped by the tokenizer would not appear in base_ids; map word->id positions
        ids_per_word = [store.tokenizer.encode([w]) for w in words]
        pos = 0
        spans = []
        for ids in ids_per_word:
            spans.append((pos, pos + len(ids)))
            pos += len(ids)
        for a, b in spans:
            variants.append(pad_post(base_ids[:a] + base_ids[b:], store.max_len))
        probs = store.predict_probs(kind, variants)
    base = probs[0]
    scores = [round(base - p, 5) for p in probs[1:]]
    return jsonify(model=kind, base=verdict(base), words=[{"word": w, "score": s} for w, s in zip(words, scores)])


@app.post("/api/batch")
def batch():
    bad = require_ready()
    if bad:
        return bad
    data = request.get_json(silent=True) or {}
    texts = data.get("texts")
    if not isinstance(texts, list) or not texts:
        return err("Send a list of reviews in 'texts'.")
    if len(texts) > MAX_TEXTS_PER_REQUEST:
        return err(f"Send at most {MAX_TEXTS_PER_REQUEST} reviews per request.")
    rows, seqs, idx = [{} for _ in texts], [], []
    for i, t in enumerate(texts):
        words, seq = encode(str(t))
        if not words:
            rows[i] = {"error": "empty after cleaning"}
        else:
            seqs.append(seq)
            idx.append(i)
    with store.lock:
        for kind in store.models:
            probs = store.predict_probs(kind, seqs) if seqs else []
            for i, p in zip(idx, probs):
                rows[i][kind] = verdict(p)
    return jsonify(results=rows)


@app.post("/api/models/upload")
def upload():
    """Accepts any of: lstm, gru (.keras/.h5) and tokenizer (.json). Files are validated
    before they replace anything."""
    spec = {"lstm": ({".keras", ".h5"}, "lstm_model"), "gru": ({".keras", ".h5"}, "gru_model"),
            "tokenizer": ({".json"}, "tokenizer")}
    saved = []
    tmp = Path(tempfile.mkdtemp())
    try:
        for field, (exts, stem) in spec.items():
            f = request.files.get(field)
            if not f or not f.filename:
                continue
            ext = Path(f.filename).suffix.lower()
            if ext not in exts:
                return err(f"'{f.filename}' must be {' or '.join(sorted(exts))} for {field}.")
            dest = tmp / (stem + ext)
            f.save(dest)
            if field == "tokenizer":
                try:
                    KerasLikeTokenizer(dest.read_text(encoding="utf-8"))
                except Exception:
                    return err("That JSON is not a Keras tokenizer file (ecommerce_tokenizer.json from the notebook).")
            saved.append((field, dest, stem + ext))
        if not saved:
            return err("Choose at least one file.")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with store.lock:
            for field, src, name in saved:
                # remove older files for the same slot so the loader never picks a stale one
                for old in MODEL_DIR.iterdir():
                    key = "token" if field == "tokenizer" else field
                    if key in old.name.lower() and old.suffix.lower() in spec[field][0]:
                        old.unlink()
                shutil.move(str(src), MODEL_DIR / name)
            store.load()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return health()


# ----------------------------------------------------------------- frontend
@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/<path:path>")
def static_files(path):
    if path.startswith("api/"):
        return err("Not found", 404)
    return send_from_directory(FRONTEND_DIR, path)


if __name__ == "__main__":
    store.load()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  Sentiment API ready on http://{host}:{port}")
    print(f"  Models folder: {MODEL_DIR}")
    print(f"  Loaded: {list(store.models) or 'none yet'} | tokenizer: {'yes' if store.tokenizer else 'no'}\n")
    app.run(host=host, port=port, debug=False, threaded=True)
