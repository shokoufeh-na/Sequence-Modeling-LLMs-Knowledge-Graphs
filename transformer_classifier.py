import datetime as dt
import math
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import tensorflow as tf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Prevent TensorFlow from allocating GPU memory needed by PyTorch
tf.config.set_visible_devices([], "GPU")

# Set seeds for reproducibility
SEED = 42
tf.random.set_seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------
# 1. Data Preparation (Identical to lstm_classifier.py)
# ---------------------------------------------------------
def prepare_data(news_path: str, impacts_path: str):
  news_df = pd.read_csv(news_path)
  impacts_df = pd.read_csv(impacts_path)

  # 1. Count headlines per row and find top 10 tickers
  news_df["headline_count"] = (
      news_df["headline"].astype(str).str.count("\x1f") + 1
  )

  top_10_symbols = (
      news_df.groupby("symbol")["headline_count"]
      .sum()
      .sort_values(ascending=False)
      .head(10)
      .index.tolist()
  )

  # 2. Filter using the list of ticker strings
  news_df = news_df[news_df["symbol"].isin(top_10_symbols)].copy()

  # 3. Split on '\x1f'
  news_df["date"] = news_df["date"].astype(str).str.split("\x1f")
  news_df["headline"] = news_df["headline"].astype(str).str.split("\x1f")

  valid_mask = news_df["date"].str.len() == news_df["headline"].str.len()
  news_df = news_df[valid_mask].explode(["date", "headline"], ignore_index=True)

  # 4. Parse "YYYY-MM-DD HH:MM:SS"
  clean_dt = pd.to_datetime(news_df["date"].str.strip().str.slice(0, 19))
  news_df["raw_date"] = clean_dt.dt.strftime("%Y-%m-%d")
  news_df["time"] = clean_dt.dt.time

  # 5. Apply after-4:00 PM shift
  after_4pm = clean_dt.dt.time >= dt.time(16, 0)
  adjusted_dt = clean_dt.where(~after_4pm, clean_dt + pd.Timedelta(days=1))

  # 6. Roll weekends and holidays forward to the next business day as YYYY-MM-DD string
  us_bd = CustomBusinessDay(calendar=USFederalHolidayCalendar())
  news_df["date"] = (
      adjusted_dt.dt.normalize().apply(us_bd.rollforward).dt.strftime("%Y-%m-%d")
  )

  news_df["headline"] = news_df["headline"].str.strip()

  # 7. Combine multiple headlines for the same company on the same effective trading date
  grouped_news = news_df.groupby(["symbol", "date"], as_index=False).agg(
      {"headline": lambda x: " . ".join(x.dropna().astype(str))}
  )

  # Ensure impacts_df["date"] is also clean YYYY-MM-DD strings before merging
  impacts_df["date"] = impacts_df["date"].astype(str).str.strip().str.slice(0, 10)

  # 8. Merge with historical impacts
  merged_df = pd.merge(
      grouped_news, impacts_df, on=["symbol", "date"], how="inner"
  )
  merged_df = merged_df.dropna(subset=["headline", "IIS"]).copy()

  # 9. Map labels [-3, -2, -1, 0, 1, 2, 3] -> [0, 1, 2, 3, 4, 5, 6]
  merged_df["label"] = merged_df["IIS"].astype(int) + 3

  # 10. Chronological split based on unique sorted dates (70% / 15% / 15%)
  merged_df = merged_df.sort_values("date").reset_index(drop=True)
  unique_dates = sorted(merged_df["date"].unique())
  train_cutoff = unique_dates[int(0.70 * len(unique_dates))]
  val_cutoff = unique_dates[int(0.85 * len(unique_dates))]

  train_df = merged_df[merged_df["date"] <= train_cutoff].reset_index(drop=True)
  val_df = merged_df[
      (merged_df["date"] > train_cutoff) & (merged_df["date"] <= val_cutoff)
  ].reset_index(drop=True)
  test_df = merged_df[merged_df["date"] > val_cutoff].reset_index(drop=True)

  return train_df, val_df, test_df, top_10_symbols


# ---------------------------------------------------------
# 2. Text Preprocessing, Vectorization & Dataset
# ---------------------------------------------------------
def custom_standardization(text_tensor: tf.Tensor) -> tf.Tensor:
  lowercase = tf.strings.lower(text_tensor)
  return tf.strings.regex_replace(lowercase, r"[^a-z0-9\s\.\-\$\%]", " ")


def build_vectorizer(
    texts: list[str],
    max_vocab_size: int = 20000,
    max_len: int = 128,
) -> tf.keras.layers.TextVectorization:
  vectorizer = tf.keras.layers.TextVectorization(
      max_tokens=max_vocab_size,
      standardize=custom_standardization,
      split="whitespace",
      output_mode="int",
      output_sequence_length=max_len,
  )
  vectorizer.adapt(texts)
  return vectorizer


class TransformerNewsDataset(Dataset):

  def __init__(
      self,
      df: pd.DataFrame,
      vectorizer: tf.keras.layers.TextVectorization,
  ):
    seqs_np = vectorizer(df["headline"].tolist()).numpy()
    self.sequences = torch.tensor(seqs_np, dtype=torch.long)
    self.labels = torch.tensor(df["label"].values, dtype=torch.long)

  def __len__(self):
    return len(self.labels)

  def __getitem__(self, idx):
    return self.sequences[idx], self.labels[idx]


# ---------------------------------------------------------
# 3. Sinusoidal Positional Encoding & PyTorch Transformer Encoder
# ---------------------------------------------------------
class SinusoidalPositionalEncoding(nn.Module):

  def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.2):
    super().__init__()
    self.dropout = nn.Dropout(p=dropout)

    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    self.register_buffer("pe", pe.unsqueeze(0))  # Shape: (1, max_len, d_model)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = x + self.pe[:, : x.size(1), :]
    return self.dropout(x)


class TransformerClassifier(nn.Module):

  def __init__(
      self,
      vocab_size: int,
      d_model: int = 128,
      nhead: int = 4,
      dim_feedforward: int = 256,
      num_layers: int = 2,
      num_classes: int = 7,
      max_len: int = 128,
      dropout: float = 0.2,
  ):
    super().__init__()
    self.d_model = d_model
    self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
    self.pos_encoder = SinusoidalPositionalEncoding(
        d_model=d_model, max_len=max_len, dropout=dropout
    )

    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        batch_first=True,
        activation="gelu",
    )
    self.transformer_encoder = nn.TransformerEncoder(
        encoder_layer, num_layers=num_layers
    )

    self.classifier = nn.Sequential(
        nn.LayerNorm(d_model),
        nn.Dropout(dropout),
        nn.Linear(d_model, num_classes),
    )

  def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
    # True where token is PAD (index 0) so self-attention ignores padding
    src_key_padding_mask = input_ids == 0

    # Scale embeddings by sqrt(d_model) per Vaswani et al. (2017)
    x = self.embedding(input_ids) * math.sqrt(self.d_model)
    x = self.pos_encoder(x)

    encoded = self.transformer_encoder(
        x, src_key_padding_mask=src_key_padding_mask
    )

    # Masked mean pooling over non-padding token representations
    non_pad_mask = (~src_key_padding_mask).unsqueeze(-1).float()
    summed = (encoded * non_pad_mask).sum(dim=1)
    counts = non_pad_mask.sum(dim=1).clamp(min=1e-9)
    pooled = summed / counts

    return self.classifier(pooled)


# ---------------------------------------------------------
# 4. Training & Evaluation Loops
# ---------------------------------------------------------
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module):
  model.eval()
  total_loss = 0.0
  all_preds, all_labels = [], []

  with torch.no_grad():
    for seqs, labels in loader:
      seqs, labels = seqs.to(device), labels.to(device)
      logits = model(seqs)
      loss = criterion(logits, labels)
      total_loss += loss.item() * labels.size(0)

      preds = torch.argmax(logits, dim=1)
      all_preds.extend(preds.cpu().numpy())
      all_labels.extend(labels.cpu().numpy())

  avg_loss = total_loss / len(loader.dataset)
  acc = accuracy_score(all_labels, all_preds)
  macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
      all_labels, all_preds, average="macro", zero_division=0
  )
  cm = confusion_matrix(all_labels, all_preds, labels=list(range(7)))

  return avg_loss, acc, macro_p, macro_r, macro_f1, cm, all_preds, all_labels


def train_model(
    news_path="news.csv",
    impacts_path="historical_impacts_values-version2.csv",
    epochs=10,
    batch_size=64,
    lr=5e-4,
    max_len=128,
    max_vocab_size=20000,
):
  train_df, val_df, test_df, top_10 = prepare_data(news_path, impacts_path)
  print(f"Top 10 companies: {top_10}")

  # Build and adapt TextVectorization on training data only
  vectorizer = build_vectorizer(
      train_df["headline"].tolist(),
      max_vocab_size=max_vocab_size,
      max_len=max_len,
  )
  vocab_size = vectorizer.vocabulary_size()
  print(f"Vocabulary size: {vocab_size}")

  train_dataset = TransformerNewsDataset(train_df, vectorizer)
  val_dataset = TransformerNewsDataset(val_df, vectorizer)
  test_dataset = TransformerNewsDataset(test_df, vectorizer)

  train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
  val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
  test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

  model = TransformerClassifier(
      vocab_size=vocab_size,
      d_model=128,
      nhead=4,
      dim_feedforward=256,
      num_layers=2,
      num_classes=7,
      max_len=max_len,
      dropout=0.2,
  ).to(device)

  criterion = nn.CrossEntropyLoss()
  optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

  best_val_f1 = -1.0
  for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0

    for seqs, labels in train_loader:
      seqs, labels = seqs.to(device), labels.to(device)
      optimizer.zero_grad()
      logits = model(seqs)
      loss = criterion(logits, labels)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
      optimizer.step()
      train_loss += loss.item() * labels.size(0)

    train_loss /= len(train_loader.dataset)
    val_loss, val_acc, val_p, val_r, val_f1, _, _, _ = evaluate(
        model, val_loader, criterion
    )
    print(
        f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val"
        f" Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1:"
        f" {val_f1:.4f}"
    )

    if val_f1 > best_val_f1:
      best_val_f1 = val_f1
      torch.save(model.state_dict(), "best_transformer_model.pt")

  # Final evaluation on test set
  model.load_state_dict(torch.load("best_transformer_model.pt"))
  test_loss, test_acc, test_p, test_r, test_f1, test_cm, test_preds, test_labels = (
      evaluate(model, test_loader, criterion)
  )

  print("\n--- Transformer Test Evaluation ---")
  print(f"Test Loss:       {test_loss:.4f}")
  print(f"Accuracy:        {test_acc:.4f}")
  print(f"Macro-Precision: {test_p:.4f}")
  print(f"Macro-Recall:    {test_r:.4f}")
  print(f"Macro-F1:        {test_f1:.4f}")
  print("\nClassification Report:")
  print(
      classification_report(
          test_labels,
          test_preds,
          target_names=["-3", "-2", "-1", "0", "+1", "+2", "+3"],
          zero_division=0,
      )
  )
  print("Confusion Matrix (rows=true [-3..+3], cols=pred [-3..+3]):")
  print(test_cm)


if __name__ == "__main__":
  train_model()
