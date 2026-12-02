

# ============================================================
# llm_classifier.py
# Part 2.1: Fast Parallel LLM-only Classification (NRP Nautilus gpt-oss)
# ============================================================

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import os
import re
import time
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from openai import OpenAI
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from openai import OpenAI

load_dotenv(override=True)

# ------------------------------------------------------------
# 1. NRP Nautilus Client & Speed Settings
# ------------------------------------------------------------

client = OpenAI(

    base_url="https://ellm.nrp-nautilus.io/v1",

)

MODEL_NAME = "gpt-oss"
NEWS_PATH = "news.csv"
IMPACTS_PATH = "historical_impacts_values-version2.csv"
OUTPUT_PRED_CSV = "llm_only_predictions.csv"

MAX_WORKERS = 16       # Parallel requests (increase to 20-24 if server allows)
SAVE_EVERY = 100       # Auto-save checkpoint every 100 predictions
VALID_SCORES = {-3, -2, -1, 0, 1, 2, 3}


# ------------------------------------------------------------
# 2. Data Preparation (Exact Match to Part 1 Test Split)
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


# ------------------------------------------------------------
# 3. Prompt & Fast Response Parsing
# ------------------------------------------------------------

SYSTEM_PROMPT = """Predict the 3-day abnormal stock market reaction to financial news using Assignment 3's Information Impact Score (IIS) integer scale [-3, +3] based on Z-score of 3-day Cumulative Abnormal Return:
-3: Extremely negative (Z <= -3; severe miss, major blow)
-2: Strongly negative (-3 < Z <= -2; notable cut/downgrade)
-1: Moderately negative (-2 < Z <= -1; mild miss/negative news)
 0: Neutral/normal (-1 < Z < 1; routine/expected news)
+1: Moderately positive (1 <= Z < 2; slight beat/routine upgrade)
+2: Strongly positive (2 <= Z < 3; strong beat/raised guidance)
+3: Extremely positive (Z >= 3; blockbuster surprise/major M&A)

Respond ONLY with JSON: {"iis_score": <integer -3 to 3>}"""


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


def classify_worker(idx: int, symbol: str, headline: str, max_retries: int = 3):
    # Truncate extremely long concatenated headlines to prevent token bloat
    short_headline = headline[:1500]
    user_prompt = f"Symbol: {symbol}\nHeadline(s): {short_headline}"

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
            # Fallback if server rejects reasoning_effort parameter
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
                return idx, 0
            time.sleep(1.0 * (attempt + 1))

    return idx, 0


# ------------------------------------------------------------
# 4. Main Execution with Parallelism, Resume & Evaluation
# ------------------------------------------------------------


def main():
    _, _, test_df, top_10 = prepare_data(NEWS_PATH, IMPACTS_PATH)
    total = len(test_df)
    print(f"Top 10 companies: {top_10}")

    # Resume from checkpoint if OUTPUT_PRED_CSV already exists
    if os.path.exists(OUTPUT_PRED_CSV):
        saved_df = pd.read_csv(OUTPUT_PRED_CSV)
        if len(saved_df) == total and "predicted_IIS" in saved_df.columns:
            predictions = saved_df["predicted_IIS"].tolist()
            print("Resuming from existing checkpoint file...")
        else:
            predictions = [None] * total
    else:
        predictions = [None] * total

    pending_indices = [i for i, p in enumerate(predictions) if pd.isna(p)]
    print(f"Total test rows: {total} | Remaining to classify: {len(pending_indices)}")

    start_time = time.time()
    completed = total - len(pending_indices)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                classify_worker,
                idx,
                str(test_df.loc[idx, "symbol"]),
                str(test_df.loc[idx, "headline"]),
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
                test_df["predicted_IIS"] = predictions
                test_df[["date", "symbol", "headline", "IIS", "predicted_IIS"]].to_csv(
                    OUTPUT_PRED_CSV, index=False
                )

    test_df["predicted_IIS"] = [int(p) for p in predictions]
    test_df[["date", "symbol", "headline", "IIS", "predicted_IIS"]].to_csv(
        OUTPUT_PRED_CSV, index=False
    )
    print(f"\nSaved all {total} predictions to {OUTPUT_PRED_CSV}")

    # Evaluate using exact Part 1 metrics
    labels = [-3, -2, -1, 0, 1, 2, 3]
    label_names = ["-3", "-2", "-1", "0", "+1", "+2", "+3"]

    y_true = test_df["IIS"].to_numpy()
    y_pred = test_df["predicted_IIS"].to_numpy()

    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("\n--- LLM-Only Test Evaluation ---")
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
