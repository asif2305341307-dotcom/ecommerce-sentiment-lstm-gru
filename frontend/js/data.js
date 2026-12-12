/* Real numbers from the notebook run (Ecommerce_LSTM_GRU_Sentiment_Analysis) and the IEEE report.
   Nothing here is estimated. If you retrain, update this file from your new notebook output. */
window.STUDY = {
  title: "E-commerce Review Sentiment Analysis Using LSTM and GRU",
  authors: ["Md Asif Hossen", "Tasfia Tasnim Nidi"],
  course: "DS-424 · Machine Learning Driven Data Analysis II",
  university: "Daffodil International University",
  data: { dataset: "Amazon Polarity", train: 16000, val: 4000, test: 5000, sampledTrain: 20000, vocab: 20000, maxLen: 200 },
  metrics: {
    LSTM: { accuracy: 0.8766, precision: 0.8601, recall: 0.9038, f1: 0.8814, time: 35.2049, params: 1354369 },
    GRU:  { accuracy: 0.8674, precision: 0.8354, recall: 0.9200, f1: 0.8756, time: 22.1363, params: 1338241 }
  },
  perClass: {
    LSTM: { Negative: [0.90, 0.85, 0.87], Positive: [0.86, 0.90, 0.88] },
    GRU:  { Negative: [0.91, 0.81, 0.86], Positive: [0.84, 0.92, 0.88] }
  },
  confusion: {            // [[TN, FP],[FN, TP]]
    LSTM: [[2090, 373], [244, 2293]],
    GRU:  [[2003, 460], [203, 2334]]
  },
  history: {
    LSTM: { acc: [0.8216, 0.9396, 0.9715, 0.9796], val_acc: [0.8900, 0.8810, 0.8758, 0.8432],
            loss: [0.3840, 0.1675, 0.0910, 0.0621], val_loss: [0.2612, 0.2910, 0.3415, 0.5590] },
    GRU:  { acc: [0.8171, 0.9358, 0.9682, 0.9754], val_acc: [0.8842, 0.8810, 0.8313, 0.8432],
            loss: [0.3960, 0.1738, 0.0989, 0.0670], val_loss: [0.2759, 0.2995, 0.4464, 0.5082] }
  },
  mcnemar: { lstmOnly: 155, gruOnly: 109, p: 0.0055 },
  layers: [
    ["Embedding (20,000 × 64)", 1280000, 1280000],
    ["Bidirectional LSTM / GRU (64 units each way)", 66048, 49920],
    ["Dense (64, ReLU)", 8256, 8256],
    ["Dropout (0.4)", 0, 0],
    ["Dense (1, sigmoid)", 65, 65]
  ],
  pipeline: [
    ["Load", "Amazon Polarity, 20,000 train + 5,000 test reviews"],
    ["Clean", "lowercase, strip tags, keep letters, digits, apostrophes"],
    ["Tokenize", "20,000-word vocabulary, fitted on training text only"],
    ["Pad", "200 tokens, post-padding, masked in the embedding"],
    ["Train", "Adam 0.001, batch 64, early stopping on validation loss"],
    ["Evaluate", "accuracy, precision, recall, F1, McNemar on 5,000 held-out reviews"]
  ],
  limitations: [
    "One training run per model: the ranking should be confirmed with several seeds.",
    "A 20,000-review subset of one dataset, with binary labels only (no neutral class).",
    "Reviews are cut at 200 tokens, so sentiment late in a long review can be lost.",
    "Both models were best after epoch 1 and then overfit; reported results come from the epoch-1 weights.",
    "Training time was measured once on a shared Colab GPU and is indicative only."
  ]
};
