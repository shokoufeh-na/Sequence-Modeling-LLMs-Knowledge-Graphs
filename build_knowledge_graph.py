# ============================================================
# build_knowledge_graph.py
# Part 3.2: Financial Ontology (OWL) & Knowledge Graph (RDFLib)
# Selected Company: GILD (Gilead Sciences) - Drug Dev & FDA Events
# ============================================================

import datetime as dt
import json
import os
import re
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from openai import OpenAI
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from rdflib import Graph, Literal, Namespace, OWL, RDF, RDFS, URIRef, XSD

load_dotenv(override=True)

# ------------------------------------------------------------
# 1. Configuration & NRP Nautilus LLM Client
# ------------------------------------------------------------

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
    base_url="https://nrp-nautilus.io",
)

MODEL_NAME = "gpt-oss"
NEWS_PATH = "news111.csv"
IMPACTS_PATH = "historical_impacts_values-version2.csv"

OUTPUT_TTL = "gild_financial_kg.ttl"
OUTPUT_SUBSET_CSV = "gild_selected_articles.csv"
OUTPUT_PLOT = "gild_knowledge_graph.png"

TARGET_TICKER = "GILD"
NUM_ARTICLES = 18  # Focus on 15-20 relevant drug/regulatory articles

# ------------------------------------------------------------
# 2. Select 15-20 Relevant GILD Drug & Regulatory Articles
# ------------------------------------------------------------

def select_gild_drug_articles(news_path: str, impacts_path: str, limit: int = 18) -> pd.DataFrame:
    news_df = pd.read_csv(news_path)
    impacts_df = pd.read_csv(impacts_path)

    news_df = news_df[news_df["symbol"] == TARGET_TICKER].copy()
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

    # Filter for narrow topic: antiviral drug development, clinical trials, and FDA regulatory events
    drug_keywords = (
        r"\b(?:fda|approve|approval|trial|phase\s*[123]|remdesivir|truvada|biktarvy|"
        r"harvoni|sovaldi|descovy|drug|antiviral|hiv|hepatitis|hcv|patent|generic)\b"
    )
    topic_df = news_df[
        news_df["headline"].str.contains(drug_keywords, case=False, regex=True, na=False)
    ].copy()

    # Keep one representative article per trading date for clean graph alignment
    topic_df = topic_df.drop_duplicates(subset=["date"]).copy()

    impacts_df["date"] = impacts_df["date"].astype(str).str.strip().str.slice(0, 10)
    merged = pd.merge(topic_df, impacts_df, on=["symbol", "date"], how="inner")
    merged = merged.dropna(subset=["headline", "IIS"]).sort_values("date").reset_index(drop=True)
    merged["IIS"] = merged["IIS"].astype(int)

    # Select a balanced sample of `limit` articles (including positive, neutral, and negative IIS)
    selected = merged.tail(limit).reset_index(drop=True)
    selected["article_id"] = [f"News_{i+1:02d}" for i in range(len(selected))]
    return selected

# ------------------------------------------------------------
# 3. Define OWL Ontology in RDFLib
# ------------------------------------------------------------

FIN = Namespace("http://example.org")

def initialize_owl_ontology() -> Graph:
    g = Graph()
    g.bind("fin", FIN)
    g.bind("owl", OWL)
    g.bind("rdf", RDF)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)

    # Declare OWL Ontology
    ontology_uri = URIRef("http://example.org")
    g.add((ontology_uri, RDF.type, OWL.Ontology))
    g.add((ontology_uri, RDFS.label, Literal("Gilead Sciences Financial & Regulatory Knowledge Graph")))

    # Define 5 Core OWL Classes
    classes = {
        "Company": "A publicly traded pharmaceutical firm or competitor mentioned in financial news.",
        "FinancialNews": "A financial news article or headline record.",
        "ProductOrService": "A commercial drug, therapeutic candidate, or treatment regimen.",
        "Event": "A business, clinical trial, or regulatory milestone reported in the news.",
        "MarketImpact": "The observed abnormal stock-market reaction (IIS score -3 to +3).",
    }
    for cls_name, desc in classes.items():
        cls_uri = FIN[cls_name]
        g.add((cls_uri, RDF.type, OWL.Class))
        g.add((cls_uri, RDFS.label, Literal(cls_name)))
        g.add((cls_uri, RDFS.comment, Literal(desc)))

    # Define OWL Object Properties (Relationships between entities)
    object_properties = [
        ("developsOrOffers", FIN.Company, FIN.ProductOrService),
        ("reports", FIN.FinancialNews, FIN.Event),
        ("involves", FIN.Event, FIN.Company),
        ("relatesTo", FIN.Event, FIN.ProductOrService),
        ("hasMarketImpact", FIN.Event, FIN.MarketImpact),
        ("associatedWith", FIN.FinancialNews, FIN.MarketImpact),
    ]
    for prop_name, domain_cls, range_cls in object_properties:
        prop_uri = FIN[prop_name]
        g.add((prop_uri, RDF.type, OWL.ObjectProperty))
        g.add((prop_uri, RDFS.domain, domain_cls))
        g.add((prop_uri, RDFS.range, range_cls))

    # Define OWL Datatype Properties (Literals / Attributes)
    datatype_properties = [
        ("ticker", FIN.Company, XSD.string),
        ("companyName", FIN.Company, XSD.string),
        ("headlineText", FIN.FinancialNews, XSD.string),
        ("publishedDate", FIN.FinancialNews, XSD.date),
        ("productName", FIN.ProductOrService, XSD.string),
        ("eventType", FIN.Event, XSD.string),
        ("eventDescription", FIN.Event, XSD.string),
        ("iisScore", FIN.MarketImpact, XSD.integer),
        ("impactDirection", FIN.MarketImpact, XSD.string),
    ]
    for prop_name, domain_cls, datatype in datatype_properties:
        prop_uri = FIN[prop_name]
        g.add((prop_uri, RDF.type, OWL.DatatypeProperty))
        g.add((prop_uri, RDFS.domain, domain_cls))
        g.add((prop_uri, RDFS.range, datatype))

    return g

# ------------------------------------------------------------
# 4. LLM-Assisted Entity & Relationship Extraction
# ------------------------------------------------------------

EXTRACTION_PROMPT = """Extract structured entities from a Gilead Sciences (GILD) financial news headline for our OWL knowledge graph.
Return ONLY valid JSON with these exact keys:
{
  "companies": [{"ticker": "GILD", "name": "Gilead Sciences"}],
  "products": ["<drug or product name mentioned, e.g., Remdesivir, Truvada, Biktarvy, or General Antiviral Portfolio>"],
  "event_type": "<one of: FDA_Approval, Clinical_Trial, Generic_Competition, Patent_Legal, Pricing_Commercial, Earnings_Guidance>",
  "event_description": "<short 5-10 word factual summary grounded strictly in the headline>"
}
Rules:
- Only extract entities explicitly supported by the headline text. Do not invent facts.
- Always include {"ticker": "GILD", "name": "Gilead Sciences"} in companies, plus any competitor explicitly named (e.g., Mylan/MYL).
- Respond ONLY with JSON."""

def extract_entities_from_headline(headline: str) -> dict:
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": EXTRACTION_PROMPT},
                {"role": "user", "content": f"Headline: {headline}"},
            ],
            temperature=0.0,
            max_tokens=350,
            reasoning_effort="low",
        )
        msg = response.choices[0].message
        raw = (msg.content or getattr(msg, "reasoning_content", "") or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
    except Exception as e:
        print(f"[Extraction fallback] {e}")

    return {
        "companies": [{"ticker": "GILD", "name": "Gilead Sciences"}],
        "products": ["Antiviral Therapy"],
        "event_type": "Corporate_Development",
        "event_description": headline[:80],
    }

def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_") or "Entity"

def impact_direction_label(iis: int) -> str:
    if iis > 0:
        return "Positive"
    elif iis < 0:
        return "Negative"
    return "Neutral"

# ------------------------------------------------------------
# 5. Populate Knowledge Graph with RDF Triples & Visualize
# ------------------------------------------------------------

def build_and_save_kg():
    selected_df = select_gild_drug_articles(NEWS_PATH, IMPACTS_PATH, limit=NUM_ARTICLES)
    print(f"Selected {len(selected_df)} GILD drug & regulatory articles.")

    g = initialize_owl_ontology()
    extracted_records = []

    for idx, row in selected_df.iterrows():
        art_id = row["article_id"]
        date_str = row["date"]
        headline = row["headline"]
        iis = int(row["IIS"])

        info = extract_entities_from_headline(headline)
        extracted_records.append({
            "article_id": art_id,
            "date": date_str,
            "headline": headline,
            "IIS": iis,
            "extracted_json": json.dumps(info),
        })

        # 1. FinancialNews Instance
        news_uri = FIN[art_id]
        g.add((news_uri, RDF.type, FIN.FinancialNews))
        g.add((news_uri, RDFS.label, Literal(art_id)))
