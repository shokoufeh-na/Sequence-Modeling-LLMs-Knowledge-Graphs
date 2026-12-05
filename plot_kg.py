import matplotlib.pyplot as plt
import networkx as nx
from rdflib import Graph, RDF, URIRef

g = Graph()
g.parse("gild_financial_kg.ttl", format="turtle")

def clean_name(uri) -> str:
    s = str(uri)
    if "#" in s:
        return s.split("#")[-1]
    # Handle http://example.orgEvent_01 -> Event_01
    for prefix in ["http://example.org", "http://example.org"]:
        if s.startswith(prefix):
            return s[len(prefix):]
    return s.split("/")[-1]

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
    cls_name = clean_name(o)
    if cls_name in color_map:
        node_id = clean_name(s)
        node_types[node_id] = cls_name
        nx_g.add_node(node_id)

for s, p, o in g:
    if isinstance(o, URIRef):
        u, v = clean_name(s), clean_name(o)
        if u in node_types and v in node_types:
            nx_g.add_edge(u, v, label=clean_name(p))

plt.figure(figsize=(16, 12))
pos = nx.spring_layout(nx_g, k=0.85, iterations=80, seed=42)
colors = [color_map[node_types[n]] for n in nx_g.nodes()]

nx.draw_networkx_nodes(nx_g, pos, node_color=colors, node_size=750, alpha=0.92)
nx.draw_networkx_edges(nx_g, pos, edge_color="#777777", arrows=True, arrowsize=12, alpha=0.55)
nx.draw_networkx_labels(nx_g, pos, font_size=7.5, font_weight="bold")

for cls_name, hex_color in color_map.items():
    plt.scatter([], [], c=hex_color, label=cls_name, s=130)

plt.legend(loc="upper left", title="OWL Entity Classes", frameon=True)
plt.title("Gilead Sciences (GILD) Financial Knowledge Graph", fontsize=14, fontweight="bold")
plt.axis("off")
plt.tight_layout()
plt.savefig("gild_knowledge_graph.png", dpi=300)
print(f"Plotted {nx_g.number_of_nodes()} nodes and {nx_g.number_of_edges()} edges -> gild_knowledge_graph.png")
