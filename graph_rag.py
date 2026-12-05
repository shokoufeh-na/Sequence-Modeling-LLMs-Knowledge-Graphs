# ============================================================
# graph_rag.py
# Part 3.3: GraphRAG Question-Answering System
# Combines RDFLib SPARQL Multi-Hop Retrieval + Nautilus gpt-oss
# ============================================================

import os
import re
from dotenv import load_dotenv
from openai import OpenAI
from rdflib import Graph, Namespace, RDF

load_dotenv(override=True)

# ------------------------------------------------------------
# 1. Configuration & NRP Nautilus LLM Client
# ------------------------------------------------------------

client = OpenAI(
    
     base_url="https://ellm.nrp-nautilus.io/v1",
)

MODEL_NAME = "gpt-oss"
KG_TTL_PATH = "gild_financial_kg.ttl"

# ------------------------------------------------------------
# 2. Load Knowledge Graph & Auto-Detect Namespace
# ------------------------------------------------------------

def load_knowledge_graph(ttl_path: str):
    g = Graph()
    g.parse(ttl_path, format="turtle")

    # Auto-detect namespace bound to 'fin' in the saved TTL file
    fin_ns_uri = "urn:financial-kg:"
    for prefix, ns in g.namespaces():
        if prefix == "fin":
            fin_ns_uri = str(ns)
            break

    FIN = Namespace(fin_ns_uri)
    print(f"Loaded Knowledge Graph from {ttl_path} ({len(g)} triples, namespace='{fin_ns_uri}')")
    return g, FIN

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
# 3. Step (2): Entity & Intent/Relationship Extraction from Question
# ------------------------------------------------------------

PRODUCT_KEYWORDS = {
    "remdesivir": "Remdesivir",
    "veklury": "Veklury",
    "filgotinib": "Filgotinib",
    "baricitinib": "Baricitinib",
    "magrolimab": "Magrolimab",
    "azacitidine": "Azacitidine",
}

def extract_entities_and_intent(question: str) -> dict:
    """Identifies mentioned products, companies, impact filters, and query intent."""
    q_lower = question.lower()

    matched_products = [
        prod_name for kw, prod_name in PRODUCT_KEYWORDS.items() if kw in q_lower
    ]
    matched_company = "GILD" if ("gilead" in q_lower or "gild" in q_lower) else None

    # Determine which predefined SPARQL template best fits the question
    if "negative" in q_lower or "decline" in q_lower or "drop" in q_lower or "-1" in q_lower:
        intent = "negative_impact_multihop"
    elif matched_products:
        intent = "product_multihop"
    elif "portfolio" in q_lower or "products" in q_lower or "drugs" in q_lower or "develop" in q_lower:
        intent = "company_portfolio_multihop"
    else:
        intent = "general_multihop"

    return {
        "company": matched_company or "GILD",
        "products": matched_products,
        "intent": intent,
    }

# ------------------------------------------------------------
# 4. Steps (3)-(5): Predefined Multi-Hop SPARQL Queries & Context Builder
# ------------------------------------------------------------

def run_multihop_sparql(g: Graph, FIN: Namespace, parsed_query: dict) -> tuple[list[str], dict]:
    """
    Executes multi-hop SPARQL queries traversing:
    Company --(developsOrOffers)--> ProductOrService <--(relatesTo)-- Event
                                                                      |
      FinancialNews --(reports)--> Event --(hasMarketImpact)--> MarketImpact
    """
    fin_prefix = f"PREFIX fin: <{str(FIN)}>\nPREFIX rdf: <{str(RDF)}>\n"
    intent = parsed_query["intent"]
    products = parsed_query["products"]

    # Multi-hop SPARQL query traversing 4 relationships across 5 entity classes
    base_sparql = fin_prefix + """
    SELECT DISTINCT ?company ?ticker ?product ?prodName ?event ?eventType ?eventDesc ?news ?date ?headline ?impact ?iisScore
    WHERE {
        ?company rdf:type fin:Company ;
                 fin:ticker ?ticker .
        ?event rdf:type fin:Event ;
               fin:involves ?company ;
               fin:eventType ?eventType ;
               fin:eventDescription ?eventDesc ;
               fin:hasMarketImpact ?impact .
        ?impact rdf:type fin:MarketImpact ;
                fin:iisScore ?iisScore .
        ?news rdf:type fin:FinancialNews ;
              fin:reports ?event ;
              fin:publishedDate ?date ;
              fin:headlineText ?headline .
        OPTIONAL {
            ?company fin:developsOrOffers ?product .
            ?event fin:relatesTo ?product .
            ?product fin:productName ?prodName .
        }
    }
    ORDER BY ?date
    """

    rows = list(g.query(base_sparql))

    # Filter retrieved graph paths based on extracted entities/intent
    filtered_rows = []
    for r in rows:
        prod_str = str(r.prodName) if r.prodName else "General Antiviral Portfolio"
        iis_val = int(r.iisScore)

        if intent == "product_multihop" and products:
            if any(p.lower() in prod_str.lower() for p in products):
                filtered_rows.append(r)
        elif intent == "negative_impact_multihop":
            if iis_val < 0:
                filtered_rows.append(r)
        else:
            filtered_rows.append(r)

    # Fallback to all multi-hop paths if specific filter returned empty
    if not filtered_rows:
        filtered_rows = rows

    graph_triples_context = []
    supporting_articles = {}

    for r in filtered_rows:
        comp_id = short_id(r.company)
        event_id = short_id(r.event)
        news_id = short_id(r.news)
        impact_id = short_id(r.impact)
        prod_id = short_id(r.product) if r.product else "Product_General"
        prod_name = str(r.prodName) if r.prodName else "Unspecified Drug"
        iis_val = int(r.iisScore)

        # Record explicit multi-hop graph relationship chain
        chain = (
            f"- Graph Path ({news_id} | {r.date}): "
            f"({comp_id}) -[fin:developsOrOffers]-> ({prod_id} '{prod_name}') "
            f"<-[fin:relatesTo]- ({event_id} [{r.eventType}: {r.eventDesc}]) "
            f"<-[fin:reports]- ({news_id}) | "
            f"({event_id}) -[fin:hasMarketImpact]-> ({impact_id} [IIS = {iis_val:+d}])"
        )
        if chain not in graph_triples_context:
            graph_triples_context.append(chain)

        # Record supporting news article text
        supporting_articles[news_id] = {
            "news_id": news_id,
            "date": str(r.date),
            "headline": str(r.headline),
            "iis_score": iis_val,
        }

    return graph_triples_context, supporting_articles

def build_context_prompt(question: str, graph_paths: list[str], articles: dict) -> str:
    graph_block = "\n".join(graph_paths)
    news_lines = [
        f"- [{art['news_id']} | Date: {art['date']} | Ground-Truth IIS: {art['iis_score']:+d}] {art['headline']}"
        for art in articles.values()
    ]
    news_block = "\n".join(news_lines)

    return (
        f"### Retrieved Knowledge Graph Multi-Hop Relationships (RDF/SPARQL):\n"
        f"{graph_block}\n\n"
        f"### Supporting Financial News Articles:\n"
        f"{news_block}\n\n"
        f"### User Question:\n{question}"
    )

# ------------------------------------------------------------
# 5. Steps (6)-(7): LLM Generation Grounded in Graph Context
# ------------------------------------------------------------

GRAPHRAG_SYSTEM_PROMPT = """You are a financial knowledge-graph question-answering assistant.
Answer the user's question accurately using ONLY the retrieved Knowledge Graph multi-hop relationships and supporting news articles provided in the context.

Requirements:
1. Explicitly trace the connected entities and relationships (Company, Product/Service, Event, FinancialNews, and MarketImpact IIS score) that support your answer.
2. Cite the specific supporting news article IDs (e.g., News_02, News_05) and dates in your answer.
3. Do not invent facts outside the retrieved graph context."""

def answer_question_with_graphrag(g: Graph, FIN: Namespace, question: str):
    print("\n" + "=" * 75)
    print(f"QUESTION: {question}")
    print("=" * 75)

    # Step 2: Identify entities & intent
    parsed = extract_entities_and_intent(question)
    print(f"[Step 2] Extracted Entities & Intent: {parsed}")

    # Steps 3 & 4: Multi-hop SPARQL retrieval + linked news articles
    graph_paths, articles = run_multihop_sparql(g, FIN, parsed)
    print(f"[Steps 3-4] Retrieved {len(graph_paths)} multi-hop graph paths across {len(articles)} news articles.")

    # Step 5: Construct combined context
    full_prompt = build_context_prompt(question, graph_paths, articles)

    print("\n--- Retrieved Graph Context Preview (Top 5 Paths) ---")
    for line in graph_paths[:5]:
        print(line)

    # Steps 6 & 7: Send to gpt-oss and generate grounded answer
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": GRAPHRAG_SYSTEM_PROMPT},
            {"role": "user", "content": full_prompt},
        ],
        temperature=0.0,
        max_tokens=1500,
        reasoning_effort="low",
    )
    msg = response.choices[0].message
    answer = (msg.content or getattr(msg, "reasoning_content", "") or "").strip()

    print("\n--- GraphRAG Answer (gpt-oss) ---")
    print(answer)
    print(f"\n[Supporting News Sources Cited]: {list(articles.keys())}")
    return answer, graph_paths, articles

# ------------------------------------------------------------
# 6. Run Demonstration Multi-Hop Questions
# ------------------------------------------------------------

def main():
    g, FIN = load_knowledge_graph(KG_TTL_PATH)

    sample_questions = [# Multi-hop Q1: Connects Company -> Product -> Event -> FinancialNews -> MarketImpact
"Which company developed Remdesivir (Veklury), what clinical or regulatory events involving this drug were reported in the news, and what market impact (IIS) was associated with those events?",
# Multi-hop Q2: Traverses MarketImpact (-1) -> Event -> Product -> Company -> FinancialNews
"Which Gilead Sciences products and business or clinical events were associated with a negative market impact (IIS = -1), and which specific news articles reported them?",
# Multi-hop Q3: Traverses Company (GILD) -> developsOrOffers -> ProductOrService <- relatesTo <- Event -> MarketImpact
"What drug products does Gilead Sciences develop according to the knowledge graph, and how did the market react to events involving its non-Remdesivir therapies (such as Filgotinib, Baricitinib, or Magrolimab)?",
]
    for q in sample_questions:
        answer_question_with_graphrag(g, FIN, q)

if __name__ == "__main__":
    main()