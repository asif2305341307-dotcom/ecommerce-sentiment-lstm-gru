# E-commerce Review Sentiment Analysis Using LSTM and GRU

A deep learning lab project (DS-424, Machine Learning Driven Data Analysis II, Daffodil International University) that compares **bidirectional LSTM** and **bidirectional GRU** networks for classifying Amazon product reviews as positive or negative. The repository includes a web app, **Polarity**, to try both trained models on your own reviews.

**Authors:** Md Asif Hossen, Tasfia Tasnim Nidi

---

## Problem

Online stores collect far more customer reviews than anyone can read. The goal is to label each review as positive or negative from its text alone, and to answer one question: **which recurrent network, LSTM or GRU, classifies better, and at what training cost?**

## Dataset

[Amazon Polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) (review title + content, label 0 = negative, 1 = positive).

| Split | Reviews | Notes |
|---|---|---|
| Train | 16,000 | 80% of a 20,000-review seeded sample, stratified |
| Validation | 4,000 | 20% of the same sample |
| Test | 5,000 | separate seeded sample, never used for fitting or model selection |

## Method

1. **Clean:** lowercase, remove HTML break tags, keep only letters, digits and apostrophes.
2. **Tokenize:** 20,000-word vocabulary with an out-of-vocabulary token, fitted on training text only.
3. **Pad:** 200 tokens, post-padding and post-truncation, padding masked in the embedding layer.
4. **Model:** Embedding (64) → Bidirectional LSTM or GRU (64 units each way) → Dense (64, ReLU) → Dropout (0.4) → Dense (1, sigmoid).
5. **Train:** Adam (lr 0.001), binary cross-entropy, batch 64, up to 8 epochs, early stopping on validation loss (patience 3, best weights restored). Seed 42 for both models.
6. **Evaluate:** accuracy, precision, recall, F1, confusion matrices, training time, and an exact McNemar test on the paired predictions.

The two models differ only in the recurrent layer (LSTM 1,354,369 parameters, GRU 1,338,241).

## Results (5,000 held-out test reviews)

| Model | Accuracy | Precision | Recall | F1-score | Training time |
|---|---|---|---|---|---|
| LSTM | **0.8766** | **0.8601** | 0.9038 | **0.8814** | 35.2 s |
| GRU | 0.8674 | 0.8354 | **0.9200** | 0.8756 | **22.1 s** |

- LSTM is slightly more accurate and precise; GRU has higher positive-class recall and trains about 13 s faster.
- Both models make more false positives (negative reviews called positive) than false negatives. LSTM: 373 vs 244. GRU: 460 vs 203.
- McNemar exact test: LSTM-only correct 155, GRU-only correct 109, **p = 0.0055**, so the accuracy gap is statistically significant on this test set.
- Both models reached their best validation loss at epoch 1 and then overfit, so the reported results come from the epoch-1 weights.

### Limitations

- One training run per model; the ranking should be confirmed with several seeds.
- A 20,000-review subset of a single dataset, with binary labels only (no neutral class).
- Reviews are truncated to 200 tokens.
- No hyperparameter tuning; training time was measured once on a shared Colab GPU and is indicative only.

## Web app (Polarity)

| Page | What it does |
|---|---|
| Analyze | Paste a review, see the LSTM and GRU verdicts side by side with confidence, plus word-level shading showing which words drove each prediction |
| Batch | Score a CSV or text file (up to 1,000 reviews) with both models, filter rows where they disagree, download results as CSV |
| Study | The experiment results above: metrics, training curves, confusion matrices, McNemar test, architecture, limitations |
| Connect | Set the backend address, upload model files, or run the backend inside Google Colab |

<!-- Add a screenshot: save it as docs/screenshot.png and uncomment the next line -->
<!-- ![Polarity app](docs/screenshot.png) -->

## Repository structure

```
.
├─ backend/
│  ├─ app.py                  Flask API (also serves the frontend)
│  └─ models/                 trained model files go here
├─ frontend/
│  ├─ index.html
│  ├─ css/styles.css
│  ├─ js/app.js               UI logic
│  ├─ js/data.js              experiment numbers shown on the Study page
│  └─ vendor/chart.umd.js     Chart.js (bundled, works offline)
├─ colab/
│  └─ Colab_Backend.ipynb     run the backend inside Google Colab
├─ requirements.txt
└─ README.md
```

## Run it locally

**1. Get the trained models.** Run the training notebook in Google Colab, then download these three files from the Colab Files panel:

- `ecommerce_lstm_model.keras`
- `ecommerce_gru_model.keras`
- `ecommerce_tokenizer.json`

**2. Install and start the backend.**

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python backend/app.py
```

**3. Open** <http://127.0.0.1:5000>.

**4. Add the model files** either by copying the three files into `backend/models/` and restarting, or in the app under **Connect → Add model files → Load into backend**.

Notes:

- TensorFlow on Windows needs Python 3.10–3.12. If a model fails to load with a version error, run `pip install -U tensorflow`.
- Using VS Code Live Server instead? Open `frontend/index.html` with it, then set the backend address to `http://127.0.0.1:5000` in **Connect** (the backend must still be running).

## Run the backend in Google Colab (optional)

1. Open `colab/Colab_Backend.ipynb` in Colab.
2. Run the first cell and upload `backend/app.py` and the three model files.
3. Run the second cell. It prints a public link and an access key.
4. In the app, open **Connect**, paste both, and choose **Save and test connection**.

The link stops working when the Colab runtime stops.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | backend and model status |
| `POST /api/predict` | `{ "text": "..." }` → LSTM and GRU verdicts |
| `POST /api/explain` | `{ "text": "...", "model": "LSTM" }` → per-word influence (occlusion) |
| `POST /api/batch` | `{ "texts": [...] }` → verdicts for up to 500 reviews per request |
| `POST /api/models/upload` | multipart fields `lstm`, `gru`, `tokenizer` |

Preprocessing in `backend/app.py` matches the notebook exactly (`clean_text`, 20,000-word tokenizer, 200-token post-padding).

## If you retrain

Update the numbers in `frontend/js/data.js` from the new notebook output so the Study page stays accurate.

## References

1. S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, 1997.
2. K. Cho et al., "Learning phrase representations using RNN encoder–decoder for statistical machine translation," EMNLP, 2014.
3. X. Zhang, J. Zhao, and Y. LeCun, "Character-level convolutional networks for text classification," NeurIPS, 2015.
4. M. Schuster and K. K. Paliwal, "Bidirectional recurrent neural networks," *IEEE Trans. Signal Processing*, 1997.
5. D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," ICLR, 2015.
6. N. Srivastava et al., "Dropout: A simple way to prevent neural networks from overfitting," *JMLR*, 2014.
