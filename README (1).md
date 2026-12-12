# Polarity: LSTM vs GRU review sentiment app

Web app for the DS-424 project *E-commerce Review Sentiment Analysis Using LSTM and GRU*.
Flask backend (loads your Colab-trained models) + a single-page frontend.

```
sentiment-app/
├─ backend/app.py            Flask API + serves the frontend
├─ backend/models/           put the 3 trained files here
├─ frontend/                 index.html, css/, js/ (study numbers live in js/data.js)
└─ colab/Colab_Backend.ipynb run the backend inside Colab (optional)
```

## 1. Get the model files from Colab
After your notebook finishes (cell 12 saves them), download from the Colab *Files* panel:

- `ecommerce_lstm_model.keras`
- `ecommerce_gru_model.keras`
- `ecommerce_tokenizer.json`

(or run `files.download(...)` for each, see the Connect page.)

## 2. Run locally in VS Code
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python backend/app.py
```
Open **http://127.0.0.1:5000**.

Add the model files either by copying them into `backend/models/` and restarting, or in the app: **Connect → Add model files → Load into backend**.

Using VS Code *Live Server* instead? Open `frontend/index.html` with it, then in **Connect** set the address to `http://127.0.0.1:5000` (the backend must still be running).

> TensorFlow on Windows needs Python 3.10–3.12. If a model fails to load with a version error, run `pip install -U tensorflow` (Colab saves with the newest Keras 3).

## 3. Or run the backend in Colab
1. Open `colab/Colab_Backend.ipynb` in Colab (GPU not needed).
2. Run the cells: upload `backend/app.py`, upload the 3 model files (or run it in the same runtime that trained them).
3. It prints a public `https://….trycloudflare.com` link and an access key.
4. In the app: **Connect → Address** = that link, **Access key** = the key → *Save and test connection*.

The link stops working when the Colab runtime stops.

## Pages
| Page | What it does |
|---|---|
| Analyze | One review → LSTM and GRU verdicts, confidence, and word-level explanation (occlusion) |
| Batch | CSV/TXT/pasted reviews → both models on every row, disagreement filter, CSV download |
| Study | Your real results: metrics, curves, confusion matrices, McNemar, architecture, limitations |
| Connect | Backend address, model upload, Colab instructions |

## API
`GET /api/health` · `POST /api/predict {text}` · `POST /api/explain {text, model}` · `POST /api/batch {texts:[…]}` · `POST /api/models/upload` (multipart: `lstm`, `gru`, `tokenizer`)

Preprocessing in `backend/app.py` is identical to the notebook (`clean_text`, 20,000-word tokenizer, 200-token post-padding), and the tokenizer logic was checked to match Keras exactly.

## If you retrain
Update the numbers in `frontend/js/data.js` from your new notebook output so the Study page stays truthful.
