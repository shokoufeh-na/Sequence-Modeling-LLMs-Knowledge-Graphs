# ============================================================
# evaluate_rag_vs_graphrag.py
# Part 3.4 & 3.5: GraphRAG vs. Conventional Vector RAG QA
# Evaluates 3 Question Types: Direct, Event/Multi-Entity, Multi-Hop
# ============================================================

import os

os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dotenv import load_dotenv
import numpy as np
import pandas as pd
from openai import OpenAI
from rdflib import Graph, Namespace, RDF

load_dotenv(override=True)

# ------------------------------------------------------------
# 1. Configuration & NRP Nautilus Client
# ------------------------------------------------------------

client = OpenAI(
    
       base_url="https://ellm.nrp-nautilus.io/v1",

)

MODEL_NAME = "gpt-oss"
KG_TTL_PATH = "gild_financial_kg.ttl"
SELECTED_CSV_PATH = "gild_selected_articles.csv"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K_VECTOR = 4

# ------------------------------------------------------------
# 2. Load Knowledge Graph & Auto-Detect Namespace
# ------------------------------------------------------------

def load_kg(ttl_path: str):
    g = Graph()
    g.parse(ttl_path, format="turtle")
    fin_ns = "urn:financial-kg:"
    for prefix, ns in g.namespaces():
        if prefix == "fin":
            fin_ns = str(ns)
            break
    return g, Namespace(fin_ns)

def short_id(uri) -> str:
    s = str(uri)
    if "#" in s:
        return s.split("#")[-1]
    if ":" in s and not s.startswith("http"):
        return s.split(":")[-1]
    for prefix in ["http://example.org", "http://example.org", "http://example.org"]:
        if s.startswith(prefix):
            return s[len(prefix):]
    return s.split("/")[-1]

# ------------------------------------------------------------
# 3. Conventional Vector RAG (Reused from Part 2 on 18 Articles)
# ------------------------------------------------------------

def build_conventional_rag_index(articles_df: pd.DataFrame):
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    texts = [
        f"[{row['article_id']} | {row['date']}] {row['headline']}"
        for _, row in articles_df.iterrows()
    ]
    embeddings = embedder.encode(
        texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    del embedder

    import faiss
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings, texts

def answer_with_conventional_rag(question: str, index, embeddings, texts, articles_df: pd.DataFrame):
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    q_vec = embedder.encode([question], normalize_embeddings=True).astype(np.float32)
    del embedder

    scores, indices = index.search(q_vec, TOP_K_VECTOR)
    retrieved_docs = [texts[int(i)] for i in indices[0] if i >= 0]

    prompt = (
        "Answer the financial question using ONLY the retrieved news headlines below.\n\n"
        "### Retrieved News Headlines (Top-4 Vector Search):\n"
        + "\n".join(f"- {doc}" for doc in retrieved_docs)
        + f"\n\n### Question:\n{question}"
    )

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a financial QA assistant. Answer based only on the provided news headlines."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=900,
        reasoning_effort="low",
    )
    msg = resp.choices[0].message
    answer = (msg.content or getattr(msg, "reasoning_content", "") or "").strip()
    return retrieved_docs, answer

# ------------------------------------------------------------
# 4. GraphRAG Query Engine (Direct, Event/Multi-Entity, Multi-Hop)
# ------------------------------------------------------------

def query_graphrag(g: Graph, FIN: Namespace, q_type: str, question: str):
    fin_prefix = f"PREFIX fin: <{str(FIN)}>\nPREFIX rdf: <{str(RDF)}>\n"

    if q_type == "direct":
        # Q1: Direct relationship between Company and ProductOrService
        identified_entities = {"Company": "Company_GILD (Gilead Sciences)", "Relation": "fin:developsOrOffers", "TargetClass": "fin:ProductOrService"}
        sparql = fin_prefix + """
        SELECT DISTINCT ?company ?ticker ?product ?prodName
        WHERE {
            ?company rdf:type fin:Company ;
                     fin:ticker ?ticker ;
                     fin:developsOrOffers ?product .
            ?product rdf:type fin:ProductOrService ;
                     fin:productName ?prodName .
        }
        ORDER BY ?prodName
        """
        rows = list(g.query(sparql))
        graph_triples = [
            f"({short_id(r.company)} [{r.ticker}]) -[fin:developsOrOffers]-> ({short_id(r.product)} '{r.prodName}')"
            for r in rows
        ]
        # Supporting news articles linked to those products
        news_sparql = fin_prefix + """
        SELECT DISTINCT ?news ?date ?headline
        WHERE {
            ?news rdf:type fin:FinancialNews ;
                  fin:publishedDate ?date ;
                  fin:headlineText ?headline ;
                  fin:reports ?event .
            ?event fin:relatesTo ?product .
        }
        ORDER BY ?date
        """
        news_rows = list(g.query(news_sparql))
        supporting_news = [
            f"[{short_id(r.news)} | {r.date}] {r.headline}" for r in news_rows[:6]
        ]

    elif q_type == "event_multi_entity":
        # Q2: Event / Multiple-Entity question connecting FinancialNews, Event, Product, and Company
        identified_entities = {"Company": "Company_GILD", "Products": ["Product_Veklury", "Product_Remdesivir"], "EventTypes": ["FDA_Approval", "Clinical_Trial"]}
        sparql = fin_prefix + """
        SELECT DISTINCT ?news ?date ?headline ?event ?eventType ?eventDesc ?prodName
        WHERE {
            ?news rdf:type fin:FinancialNews ;
                  fin:publishedDate ?date ;
                  fin:headlineText ?headline ;
                  fin:reports ?event .
            ?event rdf:type fin:Event ;
                   fin:involves ?company ;
                   fin:eventType ?eventType ;
                   fin:eventDescription ?eventDesc ;
                   fin:relatesTo ?product .
            ?product fin:productName ?prodName .
            # FILTER(?eventType IN ("FDA_Approval", "Clinical_Trial"))
            FILTER(CONTAINS(LCASE(STR(?eventType)), "approval") || CONTAINS(LCASE(STR(?eventType)), "trial"))
        }
        ORDER BY ?date
        """
        rows = list(g.query(sparql))
        graph_triples = [
            f"({short_id(r.news)} | {r.date}) -[fin:reports]-> ({short_id(r.event)} [{r.eventType}: {r.eventDesc}]) -[fin:relatesTo]-> ({r.prodName}) & -[fin:involves]-> (Company_GILD)"
            for r in rows
        ]
        supporting_news = list(dict.fromkeys([
            f"[{short_id(r.news)} | {r.date}] {r.headline}" for r in rows
        ]))

    else:
        # Q3: Multi-Hop question traversing Company -> Product <- Event -> MarketImpact & FinancialNews
        identified_entities = {"Company": "Company_GILD", "MarketImpactFilter": "Impact_Neg_1 (IIS = -1)", "Hops": 4}
        sparql = fin_prefix + """
        SELECT DISTINCT ?company ?prodName ?event ?eventType ?eventDesc ?news ?date ?headline ?impact ?iisScore
        WHERE {
            ?company rdf:type fin:Company ;
                     fin:developsOrOffers ?product .
            ?event rdf:type fin:Event ;
                   fin:involves ?company ;
                   fin:relatesTo ?product ;
                   fin:eventType ?eventType ;
                   fin:eventDescription ?eventDesc ;
                   fin:hasMarketImpact ?impact .
            ?product fin:productName ?prodName .
            ?impact fin:iisScore ?iisScore .
            ?news rdf:type fin:FinancialNews ;
                  fin:reports ?event ;
                  fin:publishedDate ?date ;
                  fin:headlineText ?headline .
            FILTER(?iisScore < 0)
        }
        ORDER BY ?date
        """
        rows = list(g.query(sparql))
        graph_triples = [
            f"(Company_GILD) -[fin:developsOrOffers]-> ({r.prodName}) <-[fin:relatesTo]- ({short_id(r.event)} [{r.eventType}: {r.eventDesc}]) <-[fin:reports]- ({short_id(r.news)}) | ({short_id(r.event)}) -[fin:hasMarketImpact]-> ({short_id(r.impact)} [IIS={int(r.iisScore):+d}])"
            for r in rows
        ]
        supporting_news = list(dict.fromkeys([
            f"[{short_id(r.news)} | {r.date} | IIS={int(r.iisScore):+d}] {r.headline}" for r in rows
        ]))

    prompt = (
        "Answer the financial question using ONLY the retrieved Knowledge Graph relationships and supporting news articles.\n"
        "Cite exact entity relationships and supporting news IDs (e.g., News_02).\n\n"
        "### Retrieved Graph Nodes & Relationships:\n"
        + "\n".join(f"- {t}" for t in graph_triples)
        + "\n\n### Supporting News Articles:\n"
        + "\n".join(f"- {n}" for n in supporting_news)
        + f"\n\n### Question:\n{question}"
    )

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a precise GraphRAG financial QA assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=900,
        reasoning_effort="low",
    )
    msg = resp.choices[0].message
    answer = (msg.content or getattr(msg, "reasoning_content", "") or "").strip()
    return identified_entities, graph_triples, supporting_news, answer

def main():
    g, FIN = load_kg(KG_TTL_PATH)
    articles_df = pd.read_csv(SELECTED_CSV_PATH)
    vec_index, vec_emb, vec_texts = build_conventional_rag_index(articles_df)

    test_suite = [
        (
            "direct",
            "Q1 (Direct Relationship): Which specific drug products or therapies does Gilead Sciences (GILD) develop or offer according to the knowledge graph?",
        ),
        (
            "event_multi_entity",
            "Q2 (Event & Multi-Entity): Which clinical trial and regulatory approval events involving Gilead Sciences' drugs (such as Veklury and Remdesivir) were reported in the news, and which articles covered them?",
        ),
        (
            "multihop",
            "Q3 (Multi-Hop Traversal): Which drug products developed by Gilead Sciences were involved in business or clinical events that resulted in a negative market impact (IIS = -1), and what specific news articles reported those events?",
        ),
    ]

    for q_type, question in test_suite:
        print("\n" + "#" * 85)
        print(question)
        print("#" * 85)

        entities, triples, news_docs, graph_ans = query_graphrag(g, FIN, q_type, question)
        print("\n[1] Identified Entities / Schema Targets:", entities)

        print("\n[2] Retrieved Graph Nodes & Relationships:")
        for t in triples:
            print("  ", t)

        print("\n[3] Supporting News Articles:")
        for n in news_docs:
            print("  ", n)

        print("\n[4] GraphRAG Generated Answer:")
        print(graph_ans)

        conv_docs, conv_ans = answer_with_conventional_rag(
            question, vec_index, vec_emb, vec_texts, articles_df
        )
        print("\n--- Conventional Vector RAG (Top-4) Comparison ---")
        for d in conv_docs:
            print("  ", d)

        print("\n[Conventional RAG Answer]:")
        print(conv_ans)


if __name__ == "__main__":
    main()
