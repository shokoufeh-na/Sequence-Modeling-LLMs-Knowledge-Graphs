# ============================================================
# rag_classifier.py
# Part 2.2: RAG-based Financial News Classification
# Vector DB: FAISS | Embeddings: all-MiniLM-L6-v2 | LLM: gpt-oss
# ============================================================

import os

os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import re
import time
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from openai import OpenAI
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import faiss

load_dotenv(override=True)

# ------------------------------------------------------------
# 1. Configuration (Matches Part 1 & Part 2.1)
# ------------------------------------------------------------

client = OpenAI(
    base_url="https://ellm.nrp-nautilus.io/v1",
      
)

MODEL_NAME = "gpt-oss"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

NEWS_PATH = "news.csv"
IMPACTS_PATH = "historical_impacts_values-version2.csv"
OUTPUT_PRED_CSV = "rag_predictions.csv"

TOP_K = 5              # Number of historical headlines to retrieve per target
SEARCH_POOL = 50       # Candidate pool before date/duplicate filtering
MAX_WORKERS = 16       # Parallel API workers
SAVE_EVERY = 100       # Auto-save checkpoint interval
VALID_SCORES = {-3, -2, -1, 0, 1, 2, 3}


# ------------------------------------------------------------
# 2. Data Preparation (Exact Match to Part 1 & Part 2.1)
# ------------------------------------------------------------


def prepare_data(news_path: str, impacts_path: str):
    news_df = pd.read_csv(news_path)
    impacts_df = pd.read_csv(impacts_path)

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

    news_df = news_df[news_df["symbol"].isin(top_10_symbols)].copy()
    news_df["date"] = news_df["date"].astype(str).str.split("\x1f")
    news_df["headline"] = news_df["headline"].astype(str).str.split("\x1f")

    valid_mask = news_df["date"].str.len() == news_df["headline"].str.len()
    news_df = news_df[valid_mask].explode(["date", "headline"], ignore_index=True)

    clean_dt = pd.to_datetime(news_df["date"].str.strip().str.slice(0, 19))
    after_4pm = clean_dt.dt.time >= dt.time(16, 0)
    adjusted_dt = clean_dt.where(~after_4pm, clean_dt + pd.Timedelta(days=1))

    us_bd = CustomBusinessDay(calendar=USFederalHolidayCalendar())
    news_df["date"] = (
        adjusted_dt.dt.normalize().apply(us_bd.rollforward).dt.strftime("%Y-%m-%d")
    )
    news_df["headline"] = news_df["headline"].str.strip()

    grouped_news = news_df.groupby(["symbol", "date"], as_index=False).agg(
        {"headline": lambda x: " . ".join(x.dropna().astype(str))}
    )

    impacts_df["date"] = impacts_df["date"].astype(str).str.strip().str.slice(0, 10)
    merged_df = pd.merge(
        grouped_news, impacts_df, on=["symbol", "date"], how="inner"
    )
    merged_df = merged_df.dropna(subset=["headline", "IIS"]).copy()
    merged_df["IIS"] = merged_df["IIS"].astype(int)

    # Sort chronologically and assign unique doc_id across full top-10 corpus
    merged_df = merged_df.sort_values(["date", "symbol"]).reset_index(drop=True)
    merged_df["doc_id"] = np.arange(len(merged_df))

    unique_dates = sorted(merged_df["date"].unique())
    train_cutoff = unique_dates[int(0.70 * len(unique_dates))]
    val_cutoff = unique_dates[int(0.85 * len(unique_dates))]

    test_df = merged_df[merged_df["date"] > val_cutoff].reset_index(drop=True)
    return merged_df, test_df, top_10_symbols


# ------------------------------------------------------------
# 3. Build FAISS Vector Database & Strict Causal Retriever
# ------------------------------------------------------------


def build_vector_index(corpus_df: pd.DataFrame):
    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = corpus_df["headline"].astype(str).tolist()
    print(f"Generating embeddings for {len(texts)} company-day headlines...")
    embeddings = embedder.encode(
        texts,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True,  # L2-normalized -> Inner Product == Cosine Similarity
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"FAISS IndexFlatIP built with {index.ntotal} vectors (dim={dim}).")
    return index, embeddings


def retrieve_historical_context(
    target_doc_id: int,
    corpus_df: pd.DataFrame,
    index: faiss.IndexFlatIP,
    embeddings: np.ndarray,
    top_k: int = TOP_K,
) -> list[dict]:
    """
    Retrieves up to top_k semantically similar headlines published STRICTLY BEFORE
    target_date across all 10 companies, excluding self and exact duplicates.
    """
    target_row = corpus_df.iloc[target_doc_id]
    target_date = target_row["date"]
    target_norm = " ".join(str(target_row["headline"]).lower().split())

    query_vec = embeddings[target_doc_id : target_doc_id + 1]

    # Search progressively larger pools if early dates need deeper filtering
    for pool_size in [SEARCH_POOL, 250, 1000, len(corpus_df)]:
        k_search = min(pool_size, len(corpus_df))
        scores, indices = index.search(query_vec, k_search)

        retrieved = []
        seen_texts = {target_norm}

        for score, cand_id in zip(scores[0], indices[0]):
            if cand_id < 0 or cand_id == target_doc_id:
                continue

            cand_row = corpus_df.iloc[int(cand_id)]

            # Strictly prior date only (no same-day, no future dates)
            if cand_row["date"] >= target_date:
                continue

            cand_norm = " ".join(str(cand_row["headline"]).lower().split())
            if cand_norm in seen_texts:
                continue

            seen_texts.add(cand_norm)
            retrieved.append(
                {
                    "date": cand_row["date"],
                    "symbol": cand_row["symbol"],
                    "headline": str(cand_row["headline"])[:500],
                    "similarity": float(score),
                }
            )

            if len(retrieved) >= top_k:
                return retrieved

        if k_search == len(corpus_df):
            return retrieved

    return []


# ------------------------------------------------------------
# 4. RAG Prompt & LLM Classification (No Retrieved IIS Labels!)
# ------------------------------------------------------------

SYSTEM_PROMPT = """Predict the 3-day abnormal stock market reaction to the TARGET financial news headline using Assignment 3's Information Impact Score (IIS) integer scale [-3, +3] based on Z-score of 3-day Cumulative Abnormal Return:
-3: Extremely negative (Z <= -3; severe miss, major blow)
-2: Strongly negative (-3 < Z <= -2; notable cut/downgrade)
-1: Moderately negative (-2 < Z <= -1; mild miss/negative news)
 0: Neutral/normal (-1 < Z < 1; routine/expected news; most standard headlines fall here)
+1: Moderately positive (1 <= Z < 2; slight beat/routine upgrade)
+2: Strongly positive (2 <= Z < 3; strong beat/raised guidance)
+3: Extremely positive (Z >= 3; blockbuster surprise/major M&A)

You are also given semantically similar historical headlines from prior trading dates as background market context (without their market scores). Use them only to understand broader industry/company context and whether the target news is truly unusual or routine.

Respond ONLY with JSON: {"iis_score": <integer -3 to 3>}"""


def build_rag_prompt(symbol: str, headline: str, retrieved: list[dict]) -> str:
    short_target = str(headline)[:1500]
    if retrieved:
        context_lines = [
            f"{i + 1}. [{item['date']} | {item['symbol']}] {item['headline']}"
            for i, item in enumerate(retrieved)
        ]
        context_block = "\n".join(context_lines)
    else:
        context_block = "None (no prior historical headlines available)."

    return (
        f"Historical Similar Headlines (Context):\n{context_block}\n\n"
        f"Target Company Symbol: {symbol}\n"
        f"Target Headline(s): {short_target}"
    )


def parse_iis_response(raw_text: str) -> int:
    raw_text = str(raw_text).strip()
    try:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE)
        data = json.loads(cleaned)
        if isinstance(data, dict) and "iis_score" in data:
            val = int(round(float(data["iis_score"])))
            if val in VALID_SCORES:
                return val
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    match = re.search(r"(-?[0-3])\b", raw_text)
    if match:
        val = int(match.group(1))
        if val in VALID_SCORES:
            return val

    return 0


def classify_rag_worker(
    idx: int, symbol: str, headline: str, retrieved: list[dict], max_retries: int = 3
):
    user_prompt = build_rag_prompt(symbol, headline, retrieved)

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=256,
                reasoning_effort="low",
            )
            msg = response.choices[0].message
            content = msg.content or getattr(msg, "reasoning_content", "") or ""
            return idx, parse_iis_response(content)
        except Exception as e:
            if "reasoning_effort" in str(e).lower():
                try:
                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.0,
                        max_tokens=256,
                    )
                    msg = response.choices[0].message
                    content = msg.content or getattr(msg, "reasoning_content", "") or ""
                    return idx, parse_iis_response(content)
                except Exception:
                    pass

            if attempt == max_retries - 1:
                print(f"[Warning] Row {idx} ({symbol}) failed: {e}")
                return idx, None
            time.sleep(1.0 * (attempt + 1))

    return idx, None


# ------------------------------------------------------------
# 5. Main Execution, Retrieval Precompute & Evaluation
# ------------------------------------------------------------


def main():
    corpus_df, test_df, top_10 = prepare_data(NEWS_PATH, IMPACTS_PATH)
    total = len(test_df)
    print(f"Top 10 companies: {top_10}")
    print(f"Total retrieval corpus size: {len(corpus_df)} | Test observations: {total}")

    # Build FAISS index over all top-10 company-day headlines
    index, embeddings = build_vector_index(corpus_df)

    # Pre-retrieve historical context for every test headline
    print(f"Retrieving top-{TOP_K} strictly prior historical headlines per test row...")
    all_retrieved = []
    empty_context_count = 0

    for idx in range(total):
        doc_id = int(test_df.loc[idx, "doc_id"])
        ctx = retrieve_historical_context(doc_id, corpus_df, index, embeddings, TOP_K)
        if len(ctx) == 0:
            empty_context_count += 1
        all_retrieved.append(ctx)

    print(
        f"Retrieval complete. Rows with 0 prior historical headlines: "
        f"{empty_context_count}/{total}"
    )

    # Resume from checkpoint if present
    if os.path.exists(OUTPUT_PRED_CSV):
        saved_df = pd.read_csv(OUTPUT_PRED_CSV)
        if len(saved_df) == total and "predicted_IIS" in saved_df.columns:
            predictions = saved_df["predicted_IIS"].tolist()
            print("Resuming from existing RAG checkpoint...")
        else:
            predictions = [None] * total
    else:
        predictions = [None] * total

    pending_indices = [i for i, p in enumerate(predictions) if pd.isna(p)]
    print(f"Remaining test rows to classify: {len(pending_indices)}")

    start_time = time.time()
    completed = total - len(pending_indices)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                classify_rag_worker,
                idx,
                str(test_df.loc[idx, "symbol"]),
                str(test_df.loc[idx, "headline"]),
                all_retrieved[idx],
            ): idx
            for idx in pending_indices
        }

        for future in as_completed(futures):
            idx, pred = future.result()
            predictions[idx] = pred
            completed += 1

            if completed % SAVE_EVERY == 0 or completed == total:
                elapsed = time.time() - start_time
                rate = (completed - (total - len(pending_indices))) / max(elapsed, 0.1)
                eta_min = ((total - completed) / max(rate, 0.01)) / 60
                print(
                    f"Completed {completed}/{total} ({completed/total*100:.1f}%) "
                    f"| Speed: {rate:.1f} rows/s | ETA: {eta_min:.1f} min"
                )
                test_df["num_retrieved"] = [len(c) for c in all_retrieved]
                test_df["predicted_IIS"] = predictions
                test_df[
                    ["date", "symbol", "headline", "num_retrieved", "IIS", "predicted_IIS"]
                ].to_csv(OUTPUT_PRED_CSV, index=False)

    # Fill any rare failed calls with 0 only at final scoring if needed
    final_preds = [0 if pd.isna(p) else int(p) for p in predictions]
    test_df["num_retrieved"] = [len(c) for c in all_retrieved]
    test_df["predicted_IIS"] = final_preds
    test_df[
        ["date", "symbol", "headline", "num_retrieved", "IIS", "predicted_IIS"]
    ].to_csv(OUTPUT_PRED_CSV, index=False)
    print(f"\nSaved all {total} RAG predictions to {OUTPUT_PRED_CSV}")

    # Evaluate using exact Part 1 & Part 2.1 metrics
    labels = [-3, -2, -1, 0, 1, 2, 3]
    label_names = ["-3", "-2", "-1", "0", "+1", "+2", "+3"]

    y_true = test_df["IIS"].to_numpy()
    y_pred = test_df["predicted_IIS"].to_numpy()

    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("\n--- RAG-Based LLM Test Evaluation ---")
    print(f"Accuracy:        {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro-Precision: {macro_p:.4f}")
    print(f"Macro-Recall:    {macro_r:.4f}")
    print(f"Macro-F1:        {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true, y_pred, labels=labels, target_names=label_names, zero_division=0
        )
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"True {l}" for l in label_names],
        columns=[f"Pred {l}" for l in label_names],
    )
    print("Confusion Matrix:")
    print(cm_df)


if __name__ == "__main__":
    main()
