# ============================================================
# build_knowledge_graph.py
# Part 3.2: Financial Ontology (OWL) & Knowledge Graph (RDFLib)
# Selected Company: GILD (Gilead Sciences) - Drug Dev & FDA Events
# ============================================================

import datetime as dt
import json
from json.tool import main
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
    
    base_url="https://ellm.nrp-nautilus.io/v1",
)

MODEL_NAME = "gpt-oss"
NEWS_PATH = "news.csv"
IMPACTS_PATH = "historical_impacts_values-version2.csv"

OUTPUT_TTL = "gild_financial_kg.ttl"
OUTPUT_SUBSET_CSV = "gild_selected_articles.csv"
OUTPUT_PLOT = "gild_knowledge_graph.png"

TARGET_TICKER = "GILD"
NUM_ARTICLES = 18

# ------------------------------------------------------------
# 2. Select 15-20 Relevant GILD Drug & Regulatory Articles
# ------------------------------------------------------------

def select_gild_drug_articles(news_path: str, impacts_path: str, limit: int = 18) -> pd.DataFrame:
    print("Loading datasets and selecting GILD drug/regulatory articles...")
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

    drug_keywords = (
        r"\b(?:fda|approve|approval|trial|phase\s*[123]|remdesivir|truvada|biktarvy|"
        r"harvoni|sovaldi|descovy|drug|antiviral|hiv|hepatitis|hcv|patent|generic)\b"
    )
    topic_df = news_df[
        news_df["headline"].str.contains(drug_keywords, case=False, regex=True, na=False)
    ].copy()

    topic_df = topic_df.drop_duplicates(subset=["date"]).copy()

    impacts_df["date"] = impacts_df["date"].astype(str).str.strip().str.slice(0, 10)
    merged = pd.merge(topic_df, impacts_df, on=["symbol", "date"], how="inner")
    merged = merged.dropna(subset=["headline", "IIS"]).sort_values("date").reset_index(drop=True)
    merged["IIS"] = merged["IIS"].astype(int)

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

    ontology_uri = URIRef("http://example.org")
    g.add((ontology_uri, RDF.type, OWL.Ontology))
    g.add((ontology_uri, RDFS.label, Literal("Gilead Sciences Financial & Regulatory Knowledge Graph")))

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
  "products": ["<drug or product name mentioned, e.g., Remdesivir, Truvada, Biktarvy, or Antiviral Therapy>"],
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

def visualize_kg(g: Graph, output_path: str):
    nx_g = nx.DiGraph()
    color_map = {
        "Company": "#4C78A8",
        "ProductOrService": "#54A24B",
        "Event": "#F58518",
        "FinancialNews": "#B279A2",
        "MarketImpact": "#E45756",
    }

    node_types = {}
    for s, _, o in g.triples((None, RDF.type, None)):
        cls_name = str(o).split("#")[-1]
        if cls_name in color_map:
            node_id = str(s).split("#")[-1]
            node_types[node_id] = cls_name
            nx_g.add_node(node_id)

    for s, p, o in g:
        if str(p).startswith(str(FIN)) and isinstance(o, URIRef):
            u = str(s).split("#")[-1]
            v = str(o).split("#")[-1]
            if u in node_types and v in node_types:
                nx_g.add_edge(u, v, label=str(p).split("#")[-1])

    plt.figure(figsize=(15, 11))
    pos = nx.spring_layout(nx_g, k=0.65, seed=42)
    colors = [color_map[node_types[n]] for n in nx_g.nodes()]

    nx.draw_networkx_nodes(nx_g, pos, node_color=colors, node_size=650, alpha=0.92)
    nx.draw_networkx_edges(nx_g, pos, edge_color="#888888", arrows=True, arrowsize=12, alpha=0.6)
    nx.draw_networkx_labels(nx_g, pos, font_size=7.5, font_weight="bold")

    for cls_name, hex_color in color_map.items():
        plt.scatter([], [], c=hex_color, label=cls_name, s=120)



    plt.legend(loc="upper left", title="OWL Entity Classes")
    plt.title("Gilead Sciences (GILD) Financial Knowledge Graph", fontsize=14, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Saved knowledge graph visualization to: {output_path}")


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

        print(f"Extracting entities for {art_id} ({date_str})...")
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
        g.add((news_uri, FIN.headlineText, Literal(headline, datatype=XSD.string)))
        g.add((news_uri, FIN.publishedDate, Literal(date_str, datatype=XSD.date)))

        # 2. Event Instance
        event_uri = FIN[f"Event_{idx+1:02d}"]
        event_type = info.get("event_type", "Corporate_Development")
        event_desc = info.get("event_description", headline[:80])
        g.add((event_uri, RDF.type, FIN.Event))
        g.add((event_uri, RDFS.label, Literal(f"{event_type}: {event_desc}")))
        g.add((event_uri, FIN.eventType, Literal(event_type, datatype=XSD.string)))
        g.add((event_uri, FIN.eventDescription, Literal(event_desc, datatype=XSD.string)))
        g.add((news_uri, FIN.reports, event_uri))

        # 3. MarketImpact Instance
        impact_key = f"Impact_{iis:+d}".replace("+", "Pos_").replace("-", "Neg_")
        impact_uri = FIN[impact_key]
        g.add((impact_uri, RDF.type, FIN.MarketImpact))
        g.add((impact_uri, RDFS.label, Literal(f"IIS {iis:+d} ({impact_direction_label(iis)})")))
        g.add((impact_uri, FIN.iisScore, Literal(iis, datatype=XSD.integer)))
        g.add((impact_uri, FIN.impactDirection, Literal(impact_direction_label(iis), datatype=XSD.string)))

        g.add((event_uri, FIN.hasMarketImpact, impact_uri))
        g.add((news_uri, FIN.associatedWith, impact_uri))

        # 4. Company & ProductOrService Instances
        for comp in info.get("companies", [{"ticker": "GILD", "name": "Gilead Sciences"}]):
            ticker = slugify(comp.get("ticker", "GILD")).upper()
            cname = comp.get("name", ticker)
            comp_uri = FIN[f"Company_{ticker}"]
            g.add((comp_uri, RDF.type, FIN.Company))
            g.add((comp_uri, RDFS.label, Literal(f"{cname} ({ticker})")))
            g.add((comp_uri, FIN.ticker, Literal(ticker, datatype=XSD.string)))
            g.add((comp_uri, FIN.companyName, Literal(cname, datatype=XSD.string)))
            g.add((event_uri, FIN.involves, comp_uri))

        primary_comp_uri = FIN["Company_GILD"]
        for prod in info.get("products", []):
            prod_clean = str(prod).strip()
            if not prod_clean:
                continue
            prod_uri = FIN[f"Product_{slugify(prod_clean)}"]
            g.add((prod_uri, RDF.type, FIN.ProductOrService))
            g.add((prod_uri, RDFS.label, Literal(prod_clean)))
            g.add((prod_uri, FIN.productName, Literal(prod_clean, datatype=XSD.string)))
            g.add((primary_comp_uri, FIN.developsOrOffers, prod_uri))
            g.add((event_uri, FIN.relatesTo, prod_uri))

    g.serialize(destination=OUTPUT_TTL, format="turtle")
    val_df = pd.DataFrame(extracted_records)
    val_df.to_csv(OUTPUT_SUBSET_CSV, index=False)

    print(f"\nKnowledge graph constructed with {len(g)} RDF triples.")
    print(f"Saved RDF/OWL graph to: {OUTPUT_TTL}")
    print(f"Saved extracted records for validation to: {OUTPUT_SUBSET_CSV}")

    print("\n=== SAMPLE RDF TRIPLES (Subject, Predicate, Object) ===")
    sample_triples = [
        (s, p, o) for s, p, o in g
        if str(p).startswith(str(FIN)) and isinstance(o, URIRef)
    ][:15]
    for s, p, o in sample_triples:
        print(f"({s.split('#')[-1]}, fin:{p.split('#')[-1]}, {o.split('#')[-1]})")

    visualize_kg(g, OUTPUT_PLOT)


if __name__ == "__main__":
    build_and_save_kg()
