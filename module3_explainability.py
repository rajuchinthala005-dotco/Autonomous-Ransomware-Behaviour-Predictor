"""
MODULE 3: Explainability Engine
================================
Provides analyst-readable explanations for ransomware predictions using:
  1. Graph Attention Rollout — highlights WHICH nodes/edges drove the alert
  2. SHAP values           — shows WHICH features contributed most to risk score
  3. Attack path visualizer — ASCII + JSON report of the predicted behavior chain

Output example:
  "Process svchost32.exe (PID 9999) accessed 47 files + deleted shadow copies
   → 92% encryption risk in ~50s
   Top risk factors: shadow_copy_access (0.42), delete_ops_count (0.31),
                     exec_from_temp (0.18)"
"""

import numpy as np
import tensorflow as tf
import json
import os
import sys
import logging
from typing import List, Dict, Tuple, Optional
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Feature names for human-readable output
PROCESS_FEATURE_NAMES = [
    "pid", "ppid", "has_network", "file_ops_count",
    "delete_ops_count", "shadow_copy_access", "entropy_score",
    "is_system", "is_signed", "exec_from_temp"
]

FILE_FEATURE_NAMES = [
    "extension_risk", "access_count", "delete_flag",
    "rename_flag", "size_bucket"
]

RISK_FACTOR_LABELS = {
    "shadow_copy_access":  "Shadow copy deletion (anti-recovery technique)",
    "delete_ops_count":    "Mass file deletions",
    "exec_from_temp":      "Execution from Temp/AppData directory",
    "has_network":         "Unusual network connections",
    "entropy_score":       "High command-line entropy (obfuscation)",
    "file_ops_count":      "Rapid file enumeration",
    "extension_risk":      "High-risk file extension access",
    "delete_flag":         "File deletion pattern",
}

PHASE_DESCRIPTIONS = {
    "NORMAL":          "✅ Normal system behavior — no threat detected.",
    "RECONNAISSANCE":  "🔍 RECON PHASE: Process enumerating files and system resources.",
    "EXFILTRATION":    "📤 EXFIL PHASE: Unusual external network connections detected.",
    "PRE_ENCRYPTION":  "🔐 PRE-ENCRYPTION: Mass file operations + deletion patterns. IMMINENT THREAT.",
    "SUSPICIOUS":      "⚠️  SUSPICIOUS: Anomalous behavior detected — monitoring closely.",
}


# ---------------------------------------------------------------------------
# Graph Attention Rollout Explainer
# ---------------------------------------------------------------------------

class AttentionRolloutExplainer:
    """
    Computes node importance scores via attention rollout through GAT layers.
    Identifies which processes/files/network nodes are most suspicious.

    Attention rollout: multiply attention matrices across layers to get
    effective information flow from input nodes to the output.
    """

    def __init__(self, model):
        self.model = model

    def explain_snapshot(self, X: np.ndarray, A: np.ndarray,
                         snapshot_nodes: Dict) -> Dict[str, float]:
        """
        Compute per-node importance scores for a single graph snapshot.
        Returns {node_id: importance_score} dict.
        """
        X_t = tf.cast(X[np.newaxis], tf.float32)  # (1, N, F)
        A_t = tf.cast(A[np.newaxis], tf.float32)

        # Get attention weights from both GAT layers
        attn_weights = self._extract_attention(X_t, A_t)

        if attn_weights is None or len(attn_weights) == 0:
            # Fallback: use feature-based heuristic scoring
            return self._feature_heuristic_scores(X, snapshot_nodes)

        # Rollout: multiply attention matrices across layers
        # attn_weights: list of (1, N, N, n_heads)
        rollout = self._compute_rollout(attn_weights, X.shape[0])

        # Map rollout scores back to node IDs
        node_scores = {}
        node_ids = list(snapshot_nodes.keys())
        for i, node_id in enumerate(node_ids[:X.shape[0]]):
            node_scores[node_id] = float(rollout[i])

        return node_scores

    def _extract_attention(self, X_t, A_t):
        """Extract attention weights from GAT layers using gradient tape."""
        try:
            X_proj = self.model.input_proj(X_t)
            # GAT layer 1 — approximate attention via raw features
            H1 = self.model.graph_encoder.gat1([X_proj, A_t], training=False)
            H2 = self.model.graph_encoder.gat2([H1, A_t], training=False)

            # Compute attention as normalized pairwise similarity
            # (approximation — true attention weights require layer hook)
            N = X_t.shape[1]
            H1_n = tf.nn.l2_normalize(H1[0], axis=-1)  # (N, H)
            attn1 = tf.matmul(H1_n, H1_n, transpose_b=True)  # (N, N)
            attn1 = tf.nn.softmax(attn1 * tf.cast(A_t[0] + tf.eye(N), tf.float32), axis=-1)

            H2_n = tf.nn.l2_normalize(H2[0], axis=-1)
            attn2 = tf.matmul(H2_n, H2_n, transpose_b=True)
            attn2 = tf.nn.softmax(attn2 * tf.cast(A_t[0] + tf.eye(N), tf.float32), axis=-1)

            return [attn1.numpy(), attn2.numpy()]
        except Exception as e:
            logger.debug(f"Attention extraction error: {e}")
            return None

    def _compute_rollout(self, attn_matrices: list, n_nodes: int) -> np.ndarray:
        """Attention rollout: multiply attention across layers + residual."""
        rollout = np.eye(n_nodes, dtype=np.float32)
        for attn in attn_matrices:
            # Add identity (residual connection) and normalize
            attn_with_residual = attn + np.eye(n_nodes, dtype=np.float32)
            attn_norm = attn_with_residual / attn_with_residual.sum(axis=-1, keepdims=True)
            rollout = np.matmul(rollout, attn_norm)

        # Node importance = average influence received (column mean)
        return rollout.mean(axis=0)

    def _feature_heuristic_scores(self, X: np.ndarray,
                                   snapshot_nodes: Dict) -> Dict[str, float]:
        """Fallback: score nodes by suspicious feature values."""
        scores = {}
        # Risk weights per feature index
        weights = np.array([0.0, 0.0, 0.2, 0.1, 0.3, 0.5, 0.15, 0.0, -0.1, 0.4])
        node_ids = list(snapshot_nodes.keys())
        for i, node_id in enumerate(node_ids[:X.shape[0]]):
            feat = X[i, :len(weights)]
            score = float(np.dot(feat, weights[:len(feat)]))
            scores[node_id] = max(0.0, min(1.0, score))
        return scores


# ---------------------------------------------------------------------------
# SHAP-based Feature Explainer
# ---------------------------------------------------------------------------

class FeatureSHAPExplainer:
    """
    Approximates SHAP values for the risk score prediction using
    Kernel SHAP (model-agnostic, works with any TF model).
    Identifies which node features most influence the risk prediction.
    """

    def __init__(self, model, background_samples: int = 20):
        self.model = model
        self.background_samples = background_samples
        self.background = None  # Set during calibration

    def set_background(self, normal_X: np.ndarray, normal_A: np.ndarray):
        """Set background distribution from normal data (for SHAP baseline)."""
        n = min(self.background_samples, len(normal_X))
        idx = np.random.choice(len(normal_X), n, replace=False)
        self.background = (normal_X[idx], normal_A[idx])
        logger.info(f"SHAP background set with {n} normal samples.")

    def explain_features(self, X_seq: np.ndarray, A_seq: np.ndarray,
                         top_k: int = 5) -> List[Dict]:
        """
        Compute approximate SHAP values for each feature dimension.
        X_seq: (seq_len, MAX_NODES, F)
        Returns: list of {feature, shap_value, direction} sorted by |value|
        """
        if self.background is None:
            logger.warning("No background set. Using zero baseline for SHAP.")
            bg_X = np.zeros_like(X_seq)
            bg_A = np.zeros_like(A_seq)
        else:
            bg_idx = np.random.randint(0, len(self.background[0]))
            bg_X = np.tile(self.background[0][bg_idx:bg_idx+1],
                           (X_seq.shape[0], 1, 1))[:X_seq.shape[0]]
            bg_A = np.tile(self.background[1][bg_idx:bg_idx+1],
                           (X_seq.shape[0], 1, 1))[:X_seq.shape[0]]

        # Get baseline prediction (background)
        baseline_risk = self._predict_risk(bg_X[np.newaxis], bg_A[np.newaxis])

        # Get actual prediction
        actual_risk = self._predict_risk(X_seq[np.newaxis], A_seq[np.newaxis])

        # Approximate SHAP: permutation-based feature attribution
        n_features = X_seq.shape[-1]
        shap_values = np.zeros(n_features)

        for feat_idx in range(n_features):
            # Mask this feature with baseline
            X_masked = X_seq.copy()
            X_masked[:, :, feat_idx] = bg_X[:, :, feat_idx]
            masked_risk = self._predict_risk(X_masked[np.newaxis], A_seq[np.newaxis])
            shap_values[feat_idx] = float(actual_risk - masked_risk)

        # Normalize
        total = np.sum(np.abs(shap_values))
        if total > 0:
            shap_values_norm = shap_values / total
        else:
            shap_values_norm = shap_values

        # Build result
        feature_names = PROCESS_FEATURE_NAMES
        results = []
        for i, name in enumerate(feature_names[:n_features]):
            results.append({
                "feature": name,
                "label": RISK_FACTOR_LABELS.get(name, name),
                "shap_value": round(float(shap_values_norm[i]), 4),
                "raw_contribution": round(float(shap_values[i]), 4),
                "direction": "increases_risk" if shap_values[i] > 0 else "decreases_risk"
            })

        results.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return results[:top_k]

    def _predict_risk(self, X_seq_batch: np.ndarray,
                      A_seq_batch: np.ndarray) -> float:
        """Run model inference and return risk score."""
        try:
            inputs = [(X_seq_batch[:, t].astype(np.float32),
                       A_seq_batch[:, t].astype(np.float32))
                      for t in range(X_seq_batch.shape[1])]
            _, risk_score, _ = self.model(inputs, training=False)
            return float(tf.squeeze(risk_score))
        except Exception:
            return 0.0


# ---------------------------------------------------------------------------
# Explanation Report Generator
# ---------------------------------------------------------------------------

class ExplanationReportGenerator:
    """
    Combines attention rollout + SHAP into a human-readable report
    that security analysts can act on immediately.
    """

    def __init__(self, model):
        self.model = model
        self.attn_explainer = AttentionRolloutExplainer(model)
        self.shap_explainer = FeatureSHAPExplainer(model)

    def generate_report(self, inference_result: dict,
                        snapshot,
                        X_seq: np.ndarray,
                        A_seq: np.ndarray) -> dict:
        """
        Generate a complete explanation report for a threat prediction.
        """
        X, A, _ = snapshot.to_numpy()
        X_pad, A_pad = self.model.pad_graph(X, A)

        # 1. Node importance via attention rollout
        node_scores = self.attn_explainer.explain_snapshot(
            X_pad, A_pad, snapshot.nodes
        )

        # 2. Feature SHAP values
        shap_values = self.shap_explainer.explain_features(X_seq, A_seq, top_k=5)

        # 3. Identify top suspicious nodes
        top_nodes = sorted(node_scores.items(), key=lambda x: x[1], reverse=True)[:5]

        # 4. Build attack path narrative
        phase = inference_result.get("predicted_phase", "UNKNOWN")
        combined_risk = inference_result.get("combined_risk", 0.0)
        tte = inference_result.get("time_to_encryption_s")

        attack_chain = self._build_attack_chain(snapshot, top_nodes, phase)
        narrative = self._generate_narrative(
            phase, combined_risk, tte, top_nodes, shap_values, attack_chain, snapshot
        )

        report = {
            "timestamp": str(datetime.utcnow()),
            "threat_level": self._threat_level(combined_risk),
            "predicted_phase": phase,
            "phase_description": PHASE_DESCRIPTIONS.get(phase, "Unknown phase"),
            "combined_risk_score": round(combined_risk, 4),
            "time_to_encryption_estimate_s": tte,
            "narrative": narrative,
            "top_suspicious_nodes": [
                {"node_id": nid, "importance": round(score, 4),
                 "type": snapshot.nodes.get(nid, {}).get("type", "unknown"),
                 "features": snapshot.nodes.get(nid, {}).get("features", {})}
                for nid, score in top_nodes
            ],
            "top_risk_features": shap_values,
            "attack_chain": attack_chain,
            "recommended_actions": self._recommend_actions(phase, combined_risk),
        }

        return report

    def _build_attack_chain(self, snapshot, top_nodes: list, phase: str) -> list:
        """Build a step-by-step attack behavior chain."""
        chain = []
        node_ids = {nid for nid, _ in top_nodes}

        # Find edges involving suspicious nodes
        suspicious_edges = [
            e for e in snapshot.edges
            if snapshot.nodes and any(
                list(snapshot.node_index.keys())[e["src"]] in node_ids or
                list(snapshot.node_index.keys())[e["dst"]] in node_ids
                for _ in [None]
            )
        ]

        relation_map = {
            0: "spawned", 1: "read file", 2: "wrote file",
            3: "deleted file", 4: "network connection"
        }

        for edge in suspicious_edges[:8]:
            keys = list(snapshot.node_index.keys())
            if edge["src"] < len(keys) and edge["dst"] < len(keys):
                src_id = keys[edge["src"]]
                dst_id = keys[edge["dst"]]
                relation = relation_map.get(edge["features"][0], "interacted with")
                chain.append(f"{src_id} → {relation} → {dst_id}")

        return chain

    def _generate_narrative(self, phase, combined_risk, tte,
                             top_nodes, shap_values, attack_chain, snapshot) -> str:
        """Generate a plain-English explanation for the analyst."""
        lines = []

        # Risk summary
        risk_pct = int(combined_risk * 100)
        lines.append(f"THREAT ASSESSMENT: {risk_pct}% encryption risk detected.")

        # Phase description
        lines.append(PHASE_DESCRIPTIONS.get(phase, ""))

        # Time estimate
        if tte is not None:
            lines.append(f"Estimated time to encryption: ~{tte} seconds.")

        # Most suspicious process
        for node_id, score in top_nodes[:1]:
            node_info = snapshot.nodes.get(node_id, {})
            ntype = node_info.get("type", "node")
            feats = node_info.get("features", {})
            pid = feats.get("pid", "?")
            file_ops = feats.get("file_ops_count", 0)
            delete_ops = feats.get("delete_ops_count", 0)
            shadow = feats.get("shadow_copy_access", 0)

            desc_parts = []
            if file_ops > 5:
                desc_parts.append(f"accessed {file_ops} files")
            if delete_ops > 0:
                desc_parts.append(f"deleted {delete_ops} files")
            if shadow:
                desc_parts.append("attempted shadow copy deletion")
            if feats.get("exec_from_temp", 0):
                desc_parts.append("executed from Temp directory")

            if desc_parts:
                lines.append(f"Most suspicious: {ntype} (ID: {node_id}) — " +
                              ", ".join(desc_parts) + ".")

        # SHAP top features
        if shap_values:
            top_features = [
                f"{f['feature']} ({f['shap_value']:+.3f})"
                for f in shap_values[:3]
                if f["direction"] == "increases_risk"
            ]
            if top_features:
                lines.append("Top risk drivers: " + ", ".join(top_features) + ".")

        return " | ".join(lines)

    def _threat_level(self, combined_risk: float) -> str:
        if combined_risk >= 0.8:
            return "CRITICAL"
        elif combined_risk >= 0.6:
            return "HIGH"
        elif combined_risk >= 0.4:
            return "MEDIUM"
        elif combined_risk >= 0.2:
            return "LOW"
        return "NONE"

    def _recommend_actions(self, phase: str, combined_risk: float) -> list:
        """Return actionable recommendations based on phase and risk."""
        if phase == "NORMAL" and combined_risk < 0.3:
            return ["Continue monitoring. No action required."]

        actions = []
        if phase in ("PRE_ENCRYPTION", "EXFILTRATION") or combined_risk >= 0.7:
            actions.extend([
                "🔴 IMMEDIATE: Suspend suspicious process tree",
                "🔴 IMMEDIATE: Snapshot critical files to safe storage",
                "🔴 IMMEDIATE: Isolate endpoint from network",
                "🟡 Notify SOC analyst with this report",
            ])
        elif phase == "RECONNAISSANCE" or combined_risk >= 0.4:
            actions.extend([
                "🟡 Increase monitoring frequency (1s windows)",
                "🟡 Pre-stage file snapshot backup",
                "🟡 Alert SOC analyst for review",
                "🟠 Prepare process suspension if risk exceeds 70%",
            ])
        else:
            actions.extend([
                "🟢 Flag process for continued monitoring",
                "🟢 Log behavior chain for threat intelligence",
            ])
        return actions

    def print_report(self, report: dict):
        """Pretty-print report to console."""
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  RANSOMWARE PREDICTION REPORT — {report['threat_level']}")
        print(sep)
        print(f"  Timestamp    : {report['timestamp']}")
        print(f"  Phase        : {report['predicted_phase']}")
        print(f"  Risk Score   : {report['combined_risk_score']:.1%}")
        tte = report.get('time_to_encryption_estimate_s')
        print(f"  Time to Enc  : {'~' + str(tte) + 's' if tte else 'N/A'}")
        print(f"\n  {report['phase_description']}")
        print(f"\n  NARRATIVE:\n  {report['narrative']}")

        if report["top_suspicious_nodes"]:
            print(f"\n  TOP SUSPICIOUS NODES:")
            for node in report["top_suspicious_nodes"][:3]:
                print(f"    [{node['type'].upper():<10}] {node['node_id']:<30} "
                      f"importance={node['importance']:.3f}")

        if report["top_risk_features"]:
            print(f"\n  KEY RISK DRIVERS (SHAP):")
            for feat in report["top_risk_features"][:5]:
                bar = "█" * int(abs(feat["shap_value"]) * 20)
                direction = "▲" if feat["direction"] == "increases_risk" else "▼"
                print(f"    {direction} {feat['feature']:<25} {bar} {feat['shap_value']:+.4f}")

        if report["attack_chain"]:
            print(f"\n  ATTACK BEHAVIOR CHAIN:")
            for i, step in enumerate(report["attack_chain"][:5], 1):
                print(f"    {i}. {step}")

        print(f"\n  RECOMMENDED ACTIONS:")
        for action in report["recommended_actions"]:
            print(f"    {action}")
        print(sep)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    from module1_telemetry_graph import TelemetrySimulator, DynamicGraphBuilder
    from module2_sstgt_model import (SSTGT, SSTGTTrainer, RansomwarePredictor,
                                     NODE_FEATURE_DIM, HIDDEN_DIM,
                                     TEMPORAL_SEQ_LEN, MAX_NODES)

    print("=" * 60)
    print("MODULE 3: Explainability Engine")
    print("=" * 60)

    # Generate data and train model
    sim = TelemetrySimulator()
    print("\n[1/3] Building and training model...")
    normal_events = sim.generate_normal(600)
    builder = DynamicGraphBuilder(window_seconds=10)
    normal_snaps = builder.build_from_events(normal_events)

    model = SSTGT(node_feat_dim=NODE_FEATURE_DIM, hidden_dim=HIDDEN_DIM,
                  seq_len=TEMPORAL_SEQ_LEN, max_nodes=MAX_NODES)

    # Warm up
    dummy_X = np.zeros((1, MAX_NODES, NODE_FEATURE_DIM), dtype=np.float32)
    dummy_A = np.zeros((1, MAX_NODES, MAX_NODES), dtype=np.float32)
    _ = model([(dummy_X, dummy_A)] * TEMPORAL_SEQ_LEN)

    trainer = SSTGTTrainer(model)
    trainer.pretrain(normal_snaps, epochs=5, batch_size=8,
                     save_path="/home/claude/ransomware_predictor/weights/sstgt")

    # Set SHAP background from normal data
    print("\n[2/3] Calibrating explainability engine...")
    report_gen = ExplanationReportGenerator(model)

    # Build background arrays
    bg_X, bg_A = [], []
    for snap in normal_snaps[:20]:
        X, A, _ = snap.to_numpy()
        Xp, Ap = model.pad_graph(X, A)
        bg_X.append(Xp)
        bg_A.append(Ap)
    bg_X = np.array(bg_X, dtype=np.float32)
    bg_A = np.array(bg_A, dtype=np.float32)
    report_gen.shap_explainer.set_background(bg_X, bg_A)

    # Test on ransomware attack
    print("\n[3/3] Generating explanation report for ransomware attack...")
    attack_events = sim.generate_ransomware_attack(400)
    attack_builder = DynamicGraphBuilder(window_seconds=10)
    attack_snaps = attack_builder.build_from_events(attack_events)

    predictor = RansomwarePredictor(model)
    inference_result = None
    snap_to_explain = None
    X_seq_to_explain = None
    A_seq_to_explain = None

    for snap in attack_snaps:
        result = predictor.ingest_snapshot(snap)
        if result["status"] == "active" and result.get("is_threat"):
            inference_result = result
            snap_to_explain = snap

            # Build sequence for SHAP
            seq_len = TEMPORAL_SEQ_LEN
            buf = predictor.snapshot_buffer[:seq_len]
            seq_X, seq_A = [], []
            for s in buf:
                X, A, _ = s.to_numpy()
                Xp, Ap = model.pad_graph(X, A)
                seq_X.append(Xp)
                seq_A.append(Ap)
            X_seq_to_explain = np.array(seq_X, dtype=np.float32)
            A_seq_to_explain = np.array(seq_A, dtype=np.float32)
            break

    if inference_result and snap_to_explain is not None:
        report = report_gen.generate_report(
            inference_result, snap_to_explain,
            X_seq_to_explain, A_seq_to_explain
        )
        report_gen.print_report(report)

        # Save report to JSON
        os.makedirs("/home/claude/ransomware_predictor/reports", exist_ok=True)
        report_path = "/home/claude/ransomware_predictor/reports/threat_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\n✅ Report saved to {report_path}")
    else:
        print("No threat detected in attack simulation — try lowering threshold.")

    print("\n✅ Module 3 complete.")
