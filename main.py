import numpy as np
import random
import networkx as nx
import matplotlib.pyplot as plt

print(" Autonomous Ransomware Predictor Starting...\n")

# ================================
# MODULE 1: Graph Builder + PRO VISUAL
# ================================
def build_graph():
    print("[1] Building Graph...")

    G = nx.DiGraph()

    # Nodes
    G.add_node("proc_1")
    G.add_node("file_1")
    G.add_node("file_2")

    # Edges
    G.add_edge("proc_1", "file_1")
    G.add_edge("proc_1", "file_2")

    # ============================
    #  PRO GRAPH VISUALIZATION
    # ============================
    plt.figure(figsize=(7, 5))

    pos = nx.spring_layout(G, seed=42)  # stable layout

    # Node coloring
    node_colors = []
    for node in G.nodes():
        if "proc" in node:
            node_colors.append("red")        # Process
        else:
            node_colors.append("skyblue")    # File

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=2500
    )

    # Draw edges with arrows
    nx.draw_networkx_edges(
        G, pos,
        arrowstyle='->',
        arrowsize=20,
        edge_color='gray',
        width=2
    )

    # Draw labels
    nx.draw_networkx_labels(
        G, pos,
        font_size=11,
        font_weight='bold'
    )

    plt.title(" Ransomware Behavior Graph\n(Process → File Interaction)", fontsize=13)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # ============================
    # Data for pipeline
    # ============================
    nodes = {
        "proc_1": {
            "type": "process",
            "features": {
                "pid": 1234,
                "is_signed": 0,
                "is_system": 0,
                "exec_from_temp": 1,
                "shadow_copy_access": 1,
                "file_ops_count": random.randint(20, 80),
                "delete_ops_count": random.randint(5, 30)
            }
        }
    }

    edges = list(G.edges)

    return nodes, edges


# ================================
# MODULE 2: SSTGT Model (Simulated)
# ================================
def run_sstgt(nodes):
    print("[2] Running SSTGT Model...")
    values = [random.random() for _ in range(5)]
    risk_score = np.mean(values)
    print("Initial Risk Score:", risk_score)
    return risk_score


# ================================
# MODULE 3: Explainability
# ================================
def explain(nodes):
    print("[3] Explainability...")
    print("Top suspicious nodes:", nodes)


# ================================
# MODULE 4: Autonomous Response
# ================================
def autonomous_response(risk):
    print("[4] Autonomous Response...")
    if risk > 0.5:
        print(" Threat Detected → Taking Action")
        print(" Killing process...")
        print(" Backup files...")
        print(" Isolating system...")
    else:
        print(" System Safe")


# ================================
# MODULE 5: False Positive Reduction
# ================================
class FalsePositiveReducer:

    def evaluate(self, result, snapshots, model=None):
        raw = result["combined_risk"]

        snap = snapshots[-1]
        nodes = snap.nodes

        modifier = 1.0

        for node_id, node_data in nodes.items():
            feats = node_data.get("features", {})

            if feats.get("shadow_copy_access", 0) == 1:
                modifier *= 1.2

            if feats.get("is_signed", 0) == 1:
                modifier *= 0.5

        adjusted = raw * modifier
        adjusted = max(0, min(1, adjusted))

        return {
            "combined_risk_adjusted": adjusted
        }


# ================================
# SNAPSHOT CLASS
# ================================
class Snapshot:
    def __init__(self, nodes, edges):
        self.nodes = nodes
        self.edges = edges
        self.node_index = {"proc_1": 0}


# ================================
# MAIN PIPELINE
# ================================
if __name__ == "__main__":

    nodes, edges = build_graph()

    risk_score = run_sstgt(nodes)

    explain(nodes)

    autonomous_response(risk_score)

    print("[5] False Positive Reduction...")

    fp = FalsePositiveReducer()
    snap = Snapshot(nodes, edges)

    result = {
        "combined_risk": risk_score
    }

    adjusted = fp.evaluate(result, snapshots=[snap])

    print("Final Risk after FP reduction:", adjusted["combined_risk_adjusted"])

    print("\n✔ Pipeline Execution Completed")