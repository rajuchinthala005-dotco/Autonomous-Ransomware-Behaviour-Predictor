"""
MODULE 2: Self-Supervised Temporal Graph Transformer (SSTGT)
=============================================================
Core ML model that:
  1. Pre-trains on NORMAL behavior graphs only (no ransomware labels needed)
  2. Learns to forecast the next graph state (temporal prediction)
  3. At inference, deviation from predicted state = anomaly score
  4. Scores above threshold → ransomware phase predicted

Architecture:
  - Graph Attention Layer (GAT) for spatial node encoding
  - Transformer encoder for temporal sequence modeling
  - Graph reconstruction decoder for self-supervised pre-training
  - Risk scoring head (0-1 encryption risk in next 60s)

Framework: TensorFlow 2.x / Keras
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import pickle
import logging
from typing import List, Tuple, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NODE_FEATURE_DIM = 10       # From Module 1
HIDDEN_DIM = 64             # GNN hidden size
TEMPORAL_SEQ_LEN = 6        # Number of past snapshots fed into transformer (60s / 10s)
N_HEADS = 4                 # Multi-head attention heads
DROPOUT_RATE = 0.1
MAX_NODES = 64              # Pad/truncate all graphs to this many nodes


# ---------------------------------------------------------------------------
# Graph Attention Layer (Keras custom layer)
# ---------------------------------------------------------------------------

import tensorflow as tf

class GraphAttentionLayer(tf.keras.layers.Layer):
    """
    Single Graph Attention Network (GAT) layer.
    Inputs:
      X: (batch, N, F)  — node features
      A: (batch, N, N)  — adjacency matrix
    Output:
      H: (batch, N, out_features)
    """

    def __init__(self, out_features: int, n_heads: int = 4,
                 dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.out_features = out_features
        self.n_heads = n_heads
        self.dropout = dropout
        self.head_dim = out_features // n_heads

    def build(self, input_shape):
        F = input_shape[0][-1]
        self.W = self.add_weight(
            name="W", shape=(F, self.out_features), initializer="glorot_uniform"
        )
        self.a = self.add_weight(
            name="a", shape=(self.n_heads, 2 * self.head_dim, 1),
            initializer="glorot_uniform"
        )
        self.bias = self.add_weight(
            name="bias", shape=(self.out_features,), initializer="zeros"
        )
        super().build(input_shape)

    def call(self, inputs, training=False):
        X, A = inputs
        batch = tf.shape(X)[0]
        N = tf.shape(X)[1]

        # Linear transform: (batch, N, out_features)
        H = tf.matmul(X, self.W) + self.bias

        # Reshape for multi-head: (batch, N, n_heads, head_dim)
        H_mh = tf.reshape(H, (batch, N, self.n_heads, self.head_dim))

        # Attention coefficients
        # hi: (batch, N, 1, n_heads, head_dim)
        # hj: (batch, 1, N, n_heads, head_dim)
        hi = tf.expand_dims(H_mh, 2)
        hj = tf.expand_dims(H_mh, 1)
        hi = tf.tile(hi, [1, 1, N, 1, 1])
        hj = tf.tile(hj, [1, N, 1, 1, 1])

        # Concat and compute attention: (batch, N, N, n_heads)
        concat = tf.concat([hi, hj], axis=-1)  # (batch, N, N, n_heads, 2*head_dim)
        # a shape: (n_heads, 2*head_dim, 1) → (1, 1, 1, n_heads, 2*head_dim)
        a_exp = tf.transpose(self.a, [2, 0, 1])  # (1, n_heads, 2*head_dim)
        e = tf.einsum("bijnf,nf->bijn", concat, tf.reshape(self.a, (self.n_heads, -1)))
        e = tf.nn.leaky_relu(e, alpha=0.2)

        # Mask non-edges: (batch, N, N, 1) broadcast
        A_exp = tf.expand_dims(A, -1)
        mask = tf.where(A_exp > 0, 0.0, -1e9)
        e = e + tf.cast(mask, tf.float32)
        alpha = tf.nn.softmax(e, axis=2)  # (batch, N, N, n_heads)

        if training:
            alpha = tf.nn.dropout(alpha, rate=self.dropout)

        # Aggregate: (batch, N, n_heads, head_dim)
        H_mh_T = tf.transpose(H_mh, [0, 2, 1, 3])  # (batch, n_heads, N, head_dim)
        alpha_T = tf.transpose(alpha, [0, 3, 1, 2])  # (batch, n_heads, N, N)
        out = tf.matmul(alpha_T, H_mh_T)             # (batch, n_heads, N, head_dim)
        out = tf.transpose(out, [0, 2, 1, 3])        # (batch, N, n_heads, head_dim)
        out = tf.reshape(out, (batch, N, self.out_features))

        return tf.nn.elu(out)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"out_features": self.out_features, "n_heads": self.n_heads,
                    "dropout": self.dropout})
        return cfg


# ---------------------------------------------------------------------------
# Graph Encoder (GAT stack → pooled graph embedding)
# ---------------------------------------------------------------------------

class GraphEncoder(keras.Model):
    """
    Encodes a single graph snapshot into a fixed-size embedding vector.
    Input:  X (batch, N, F), A (batch, N, N)
    Output: embedding (batch, HIDDEN_DIM)
    """

    def __init__(self, hidden_dim: int = HIDDEN_DIM, **kwargs):
        super().__init__(**kwargs)
        self.gat1 = GraphAttentionLayer(hidden_dim, n_heads=N_HEADS, name="gat1")
        self.gat2 = GraphAttentionLayer(hidden_dim, n_heads=N_HEADS, name="gat2")
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.dropout = layers.Dropout(DROPOUT_RATE)

    def call(self, inputs, training=False):
        X, A = inputs
        # GAT layer 1
        H = self.gat1([X, A], training=training)
        H = self.norm1(H)
        H = self.dropout(H, training=training)
        # GAT layer 2
        H = self.gat2([H, A], training=training)
        H = self.norm2(H)
        # Global mean pooling → graph-level embedding
        embedding = tf.reduce_mean(H, axis=1)  # (batch, hidden_dim)
        return embedding


# ---------------------------------------------------------------------------
# Temporal Transformer (sequence of graph embeddings → future prediction)
# ---------------------------------------------------------------------------

class TemporalTransformer(keras.Model):
    """
    Takes a sequence of graph embeddings (one per time window) and predicts:
      1. The embedding of the NEXT graph state (for reconstruction loss)
      2. A risk score [0, 1] indicating encryption probability in next 60s
    """

    def __init__(self, hidden_dim: int = HIDDEN_DIM,
                 seq_len: int = TEMPORAL_SEQ_LEN, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len

        # Positional encoding (learnable)
        self.pos_embedding = self.add_weight(
            name="pos_emb", shape=(seq_len, hidden_dim), initializer="glorot_uniform",
            trainable=True
        )

        # Transformer encoder blocks
        self.attn1 = layers.MultiHeadAttention(num_heads=N_HEADS,
                                               key_dim=hidden_dim // N_HEADS,
                                               name="temporal_attn1")
        self.attn2 = layers.MultiHeadAttention(num_heads=N_HEADS,
                                               key_dim=hidden_dim // N_HEADS,
                                               name="temporal_attn2")
        self.ffn1 = keras.Sequential([
            layers.Dense(hidden_dim * 2, activation="gelu"),
            layers.Dropout(DROPOUT_RATE),
            layers.Dense(hidden_dim)
        ], name="ffn1")
        self.ffn2 = keras.Sequential([
            layers.Dense(hidden_dim * 2, activation="gelu"),
            layers.Dropout(DROPOUT_RATE),
            layers.Dense(hidden_dim)
        ], name="ffn2")
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.norm3 = layers.LayerNormalization()
        self.norm4 = layers.LayerNormalization()

        # Next-graph prediction head
        self.next_graph_head = layers.Dense(hidden_dim, name="next_graph_pred")

        # Risk score head
        self.risk_head = keras.Sequential([
            layers.Dense(32, activation="relu"),
            layers.Dropout(DROPOUT_RATE),
            layers.Dense(1, activation="sigmoid")
        ], name="risk_head")

    def call(self, seq_embeddings, training=False):
        """
        seq_embeddings: (batch, seq_len, hidden_dim)
        Returns: (next_graph_pred, risk_score)
        """
        # Add positional encoding
        x = seq_embeddings + self.pos_embedding  # broadcast over batch

        # Transformer block 1
        attn_out = self.attn1(x, x, training=training)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn1(x, training=training)
        x = self.norm2(x + ffn_out)

        # Transformer block 2
        attn_out = self.attn2(x, x, training=training)
        x = self.norm3(x + attn_out)
        ffn_out = self.ffn2(x, training=training)
        x = self.norm4(x + ffn_out)

        # Use last token (most recent snapshot) for predictions
        last = x[:, -1, :]  # (batch, hidden_dim)

        next_graph_pred = self.next_graph_head(last)  # (batch, hidden_dim)
        risk_score = self.risk_head(last)              # (batch, 1)

        return next_graph_pred, risk_score


# ---------------------------------------------------------------------------
# SSTGT: Full Self-Supervised Temporal Graph Transformer
# ---------------------------------------------------------------------------

class SSTGT(keras.Model):
    """
    Self-Supervised Temporal Graph Transformer — the core model.

    Pre-training (unsupervised, normal data only):
      Loss = MSE(predicted_next_graph_embedding, actual_next_graph_embedding)

    Fine-tuning (optional, if labeled data available):
      Loss += BCE(risk_score, label)

    Inference:
      anomaly_score = cosine_distance(predicted_next, actual_next)
      risk_score    = sigmoid output (0-1)
      Combined score → containment trigger
    """

    def __init__(self, node_feat_dim: int = NODE_FEATURE_DIM,
                 hidden_dim: int = HIDDEN_DIM,
                 seq_len: int = TEMPORAL_SEQ_LEN,
                 max_nodes: int = MAX_NODES, **kwargs):
        super().__init__(**kwargs)
        self.max_nodes = max_nodes
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = layers.Dense(hidden_dim, activation="relu", name="input_proj")

        # Graph encoder
        self.graph_encoder = GraphEncoder(hidden_dim=hidden_dim, name="graph_encoder")

        # Temporal transformer
        self.temporal_transformer = TemporalTransformer(
            hidden_dim=hidden_dim, seq_len=seq_len, name="temporal_transformer"
        )

        # Decoder (reconstruct graph features from embedding)
        self.decoder = keras.Sequential([
            layers.Dense(hidden_dim, activation="relu"),
            layers.Dense(max_nodes * node_feat_dim)
        ], name="graph_decoder")

        # Anomaly threshold (set during training)
        self.anomaly_threshold = tf.Variable(0.5, trainable=False, dtype=tf.float32,
                                             name="anomaly_threshold")

    def pad_graph(self, X: np.ndarray, A: np.ndarray):
        """Pad node matrices to MAX_NODES."""
        N = X.shape[0]
        if N >= self.max_nodes:
            return X[:self.max_nodes], A[:self.max_nodes, :self.max_nodes]
        X_pad = np.zeros((self.max_nodes, X.shape[1]), dtype=np.float32)
        A_pad = np.zeros((self.max_nodes, self.max_nodes), dtype=np.float32)
        X_pad[:N] = X
        A_pad[:N, :N] = A
        return X_pad, A_pad

    def encode_snapshot(self, X_batch, A_batch, training=False):
        """Encode a batch of graph snapshots → embeddings."""
        # X_batch: (batch, MAX_NODES, F)
        X_proj = self.input_proj(X_batch)
        return self.graph_encoder([X_proj, A_batch], training=training)

    def call(self, inputs, training=False):
        """
        inputs: list of (X_batch, A_batch) for each time step in sequence
                Each X_batch: (batch, MAX_NODES, F)
        Returns: (next_graph_pred, risk_score, seq_embeddings)
        """
        seq_embeddings = []
        for X_batch, A_batch in inputs:
            emb = self.encode_snapshot(X_batch, A_batch, training=training)
            seq_embeddings.append(emb)

        # Stack: (batch, seq_len, hidden_dim)
        seq_tensor = tf.stack(seq_embeddings, axis=1)

        next_graph_pred, risk_score = self.temporal_transformer(
            seq_tensor, training=training
        )
        return next_graph_pred, risk_score, seq_tensor

    def compute_anomaly_score(self, predicted_emb, actual_emb) -> tf.Tensor:
        """
        Cosine distance between predicted and actual next graph embedding.
        High distance = behavior deviates from normal prediction = anomaly.
        """
        pred_norm = tf.nn.l2_normalize(predicted_emb, axis=-1)
        actual_norm = tf.nn.l2_normalize(actual_emb, axis=-1)
        cosine_sim = tf.reduce_sum(pred_norm * actual_norm, axis=-1)
        return 1.0 - cosine_sim  # distance: 0=normal, 1=highly anomalous

    def combined_risk(self, anomaly_score, risk_score, w_anomaly=0.6, w_risk=0.4):
        """Weighted combination of anomaly distance + model risk score."""
        return w_anomaly * anomaly_score + w_risk * tf.squeeze(risk_score, -1)


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------

class SSTGTTrainer:
    """
    Handles pre-training (self-supervised on normal data) and
    optional fine-tuning with labeled data.
    """

    def __init__(self, model: SSTGT, learning_rate: float = 1e-3):
        self.model = model
        self.optimizer = keras.optimizers.Adam(learning_rate)
        self.pretrain_loss_fn = keras.losses.MeanSquaredError()
        self.finetune_loss_fn = keras.losses.BinaryCrossentropy()

    def prepare_sequences(self, graph_snapshots, labels=None):
        """
        Convert list of GraphSnapshot objects into training sequences.
        Each sequence: seq_len consecutive snapshots → target = next snapshot.
        """
        from module1_telemetry_graph import GraphSnapshot
        X_seqs, A_seqs, X_targets, A_targets = [], [], [], []
        valid_labels = []

        seq_len = self.model.seq_len
        for i in range(len(graph_snapshots) - seq_len):
            seq_X, seq_A = [], []
            for j in range(seq_len):
                snap = graph_snapshots[i + j]
                X, A, _ = snap.to_numpy()
                X_pad, A_pad = self.model.pad_graph(X, A)
                seq_X.append(X_pad)
                seq_A.append(A_pad)

            # Target: next snapshot
            target_snap = graph_snapshots[i + seq_len]
            X_t, A_t, _ = target_snap.to_numpy()
            X_t_pad, A_t_pad = self.model.pad_graph(X_t, A_t)

            X_seqs.append(seq_X)
            A_seqs.append(seq_A)
            X_targets.append(X_t_pad)
            A_targets.append(A_t_pad)
            if labels is not None:
                valid_labels.append(labels[i + seq_len])

        return X_seqs, A_seqs, X_targets, A_targets, valid_labels

    @tf.function
    def pretrain_step(self, seq_X_batch, seq_A_batch, X_target_batch, A_target_batch):
        """One self-supervised pre-training step."""
        with tf.GradientTape() as tape:
            # Build input list: seq_len tuples of (X, A)
            inputs = [(seq_X_batch[:, t], seq_A_batch[:, t])
                      for t in range(self.model.seq_len)]
            next_pred, risk_score, seq_emb = self.model(inputs, training=True)

            # Get actual next embedding (target)
            X_target_proj = self.model.input_proj(
                tf.cast(X_target_batch, tf.float32)
            )
            actual_next_emb = self.model.graph_encoder(
                [X_target_proj, tf.cast(A_target_batch, tf.float32)], training=True
            )

            # Reconstruction loss: predicted next ≈ actual next
            loss = self.pretrain_loss_fn(actual_next_emb, next_pred)

            # Contrastive regularization: embeddings should be distinct
            seq_mean = tf.reduce_mean(seq_emb, axis=1)
            contrast_loss = -tf.reduce_mean(
                tf.norm(actual_next_emb - seq_mean, axis=-1)
            ) * 0.01
            total_loss = loss + contrast_loss

        grads = tape.gradient(total_loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return total_loss

    def pretrain(self, normal_snapshots, epochs: int = 20, batch_size: int = 16,
                 save_path: str = "sstgt_pretrained"):
        """
        Pre-train the SSTGT model on normal behavior snapshots only.
        No ransomware data required — pure self-supervised learning.
        """
        logger.info(f"Starting self-supervised pre-training on {len(normal_snapshots)} snapshots...")

        X_seqs, A_seqs, X_targets, A_targets, _ = self.prepare_sequences(normal_snapshots)
        if not X_seqs:
            logger.error("Not enough snapshots for pre-training. Need seq_len+1 minimum.")
            return

        # Convert to arrays
        # X_seqs: list of [seq_len, MAX_NODES, F] → (N, seq_len, MAX_NODES, F)
        X_arr = np.array(X_seqs, dtype=np.float32)  # (N, seq_len, MAX_NODES, F)
        A_arr = np.array(A_seqs, dtype=np.float32)  # (N, seq_len, MAX_NODES, MAX_NODES)
        Xt_arr = np.array(X_targets, dtype=np.float32)
        At_arr = np.array(A_targets, dtype=np.float32)

        n = len(X_arr)
        history = []

        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0
            perm = np.random.permutation(n)

            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                loss = self.pretrain_step(
                    X_arr[idx], A_arr[idx], Xt_arr[idx], At_arr[idx]
                )
                epoch_loss += float(loss)
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            history.append(avg_loss)
            if (epoch + 1) % 5 == 0:
                logger.info(f"  Epoch {epoch+1}/{epochs} — Loss: {avg_loss:.4f}")

        # Set anomaly threshold as 95th percentile of reconstruction errors on training data
        self._calibrate_threshold(X_arr, A_arr, Xt_arr, At_arr)
        self.model.save_weights(save_path + ".weights.h5")
        logger.info(f" Pre-training complete. Weights saved to {save_path}")
        logger.info(f"   Anomaly threshold: {float(self.model.anomaly_threshold):.4f}")
        return history

    def _calibrate_threshold(self, X_arr, A_arr, Xt_arr, At_arr, percentile=95):
        """Set anomaly threshold as Nth percentile of normal training errors."""
        anomaly_scores = []
        batch_size = 16
        for start in range(0, len(X_arr), batch_size):
            Xb = X_arr[start:start + batch_size]
            Ab = A_arr[start:start + batch_size]
            Xtb = Xt_arr[start:start + batch_size]
            Atb = At_arr[start:start + batch_size]

            inputs = [(Xb[:, t], Ab[:, t]) for t in range(self.model.seq_len)]
            next_pred, _, _ = self.model(inputs, training=False)

            Xt_proj = self.model.input_proj(tf.cast(Xtb, tf.float32))
            actual = self.model.graph_encoder(
                [Xt_proj, tf.cast(Atb, tf.float32)], training=False
            )
            scores = self.model.compute_anomaly_score(next_pred, actual)
            anomaly_scores.extend(scores.numpy().tolist())

        threshold = np.percentile(anomaly_scores, percentile)
        self.model.anomaly_threshold.assign(threshold)

    def finetune(self, labeled_snapshots, labels: np.ndarray,
                 epochs: int = 10, batch_size: int = 16):
        """Optional: fine-tune risk head with labeled data if available."""
        logger.info(f"Fine-tuning with {len(labeled_snapshots)} labeled snapshots...")
        X_seqs, A_seqs, _, _, valid_labels = self.prepare_sequences(
            labeled_snapshots, labels
        )
        if not X_seqs:
            return

        X_arr = np.array(X_seqs, dtype=np.float32)
        A_arr = np.array(A_seqs, dtype=np.float32)
        y_arr = np.array(valid_labels, dtype=np.float32)

        for epoch in range(epochs):
            epoch_loss = 0.0
            perm = np.random.permutation(len(X_arr))
            for start in range(0, len(X_arr), batch_size):
                idx = perm[start:start + batch_size]
                with tf.GradientTape() as tape:
                    inputs = [(X_arr[idx, t], A_arr[idx, t])
                              for t in range(self.model.seq_len)]
                    _, risk_score, _ = self.model(inputs, training=True)
                    loss = self.finetune_loss_fn(
                        y_arr[idx:idx + batch_size], tf.squeeze(risk_score)
                    )
                grads = tape.gradient(loss, self.model.trainable_variables)
                self.optimizer.apply_gradients(
                    zip(grads, self.model.trainable_variables)
                )
                epoch_loss += float(loss)
            if (epoch + 1) % 5 == 0:
                logger.info(f"  FT Epoch {epoch+1}/{epochs} — Loss: {epoch_loss:.4f}")


# ---------------------------------------------------------------------------
# Inference Engine
# ---------------------------------------------------------------------------

class RansomwarePredictor:
    """
    Wraps SSTGT for real-time inference on streaming graph snapshots.
    Maintains a sliding window of recent snapshots.
    """

    def __init__(self, model: SSTGT, weights_path: Optional[str] = None):
        self.model = model
        self.snapshot_buffer = []
        self.risk_history = []

        if weights_path and os.path.exists(weights_path + ".index"):
            model.load_weights(weights_path)
            logger.info(f"Loaded model weights from {weights_path}")

    def ingest_snapshot(self, snapshot) -> dict:
        """
        Feed a new GraphSnapshot and get a risk assessment.
        Returns dict with: anomaly_score, risk_score, combined_risk,
                           is_threat, predicted_phase, time_to_encryption_s
        """
        self.snapshot_buffer.append(snapshot)
        if len(self.snapshot_buffer) > self.model.seq_len + 1:
            self.snapshot_buffer.pop(0)

        if len(self.snapshot_buffer) < self.model.seq_len + 1:
            return {"status": "buffering",
                    "snapshots_needed": self.model.seq_len + 1 - len(self.snapshot_buffer)}

        # Build input sequence
        seq_X, seq_A = [], []
        for snap in self.snapshot_buffer[:self.model.seq_len]:
            X, A, _ = snap.to_numpy()
            X_pad, A_pad = self.model.pad_graph(X, A)
            seq_X.append(X_pad)
            seq_A.append(A_pad)

        X_arr = np.array([seq_X], dtype=np.float32)  # (1, seq_len, N, F)
        A_arr = np.array([seq_A], dtype=np.float32)

        # Actual next snapshot embedding
        X_next, A_next, _ = self.snapshot_buffer[-1].to_numpy()
        X_next_pad, A_next_pad = self.model.pad_graph(X_next, A_next)
        X_next_arr = np.array([X_next_pad], dtype=np.float32)
        A_next_arr = np.array([A_next_pad], dtype=np.float32)

        # Model inference
        inputs = [(X_arr[:, t], A_arr[:, t]) for t in range(self.model.seq_len)]
        next_pred, risk_score, _ = self.model(inputs, training=False)

        X_proj = self.model.input_proj(X_next_arr)
        actual_next = self.model.graph_encoder([X_proj, A_next_arr], training=False)

        anomaly = float(self.model.compute_anomaly_score(next_pred, actual_next)[0])
        risk = float(tf.squeeze(risk_score)[0] if risk_score.shape[0] > 1
                     else tf.squeeze(risk_score))
        combined = float(self.model.combined_risk(
            tf.constant([anomaly]), tf.constant([[risk]])
        )[0])

        threshold = float(self.model.anomaly_threshold)
        is_threat = combined > threshold

        # Phase prediction heuristic
        phase = self._predict_phase(self.snapshot_buffer[-1], combined)

        # Time-to-encryption estimate (linear extrapolation of risk trend)
        self.risk_history.append(combined)
        tte = self._estimate_tte()

        return {
            "status": "active",
            "anomaly_score": round(anomaly, 4),
            "risk_score": round(risk, 4),
            "combined_risk": round(combined, 4),
            "anomaly_threshold": round(threshold, 4),
            "is_threat": is_threat,
            "predicted_phase": phase,
            "time_to_encryption_s": tte,
            "window_time": str(self.snapshot_buffer[-1].window_start)
        }

    def _predict_phase(self, snapshot, combined_risk: float) -> str:
        """Heuristic phase detection based on graph structure."""
        if not snapshot.nodes:
            return "IDLE"
        X, A, _ = snapshot.to_numpy()
        # Count suspicious indicators
        delete_ops = sum(1 for n in snapshot.nodes.values()
                         if n["features"].get("delete_ops_count", 0) > 0)
        shadow_ops = sum(1 for n in snapshot.nodes.values()
                         if n["features"].get("shadow_copy_access", 0) > 0)
        net_nodes = sum(1 for n in snapshot.nodes.values() if n["type"] == "network")

        if combined_risk < 0.3:
            return "NORMAL"
        elif shadow_ops > 0 or (combined_risk < 0.5 and delete_ops == 0):
            return "RECONNAISSANCE"
        elif net_nodes > 2 and combined_risk < 0.7:
            return "EXFILTRATION"
        elif delete_ops > 3 or combined_risk > 0.7:
            return "PRE_ENCRYPTION"
        else:
            return "SUSPICIOUS"

    def _estimate_tte(self, window_seconds: int = 10) -> Optional[int]:
        """Estimate seconds to encryption based on risk trend."""
        if len(self.risk_history) < 3:
            return None
        recent = self.risk_history[-5:]
        if len(recent) < 2:
            return None
        slope = (recent[-1] - recent[0]) / max(len(recent) - 1, 1)
        if slope <= 0:
            return None
        # How many windows until risk exceeds 0.9?
        current = recent[-1]
        if current >= 0.9:
            return 0
        windows_needed = (0.9 - current) / slope
        return int(windows_needed * window_seconds)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from module1_telemetry_graph import TelemetrySimulator, DynamicGraphBuilder

    print("=" * 60)
    print("MODULE 2: Self-Supervised Temporal Graph Transformer")
    print("=" * 60)

    # Generate data
    sim = TelemetrySimulator()
    print("\n[1/3] Generating training data (normal behavior)...")
    normal_events = sim.generate_normal(600)
    builder = DynamicGraphBuilder(window_seconds=10)
    normal_snaps = builder.build_from_events(normal_events)
    print(f"  → {len(normal_snaps)} normal snapshots")

    # Build model
    print("\n[2/3] Building SSTGT model...")
    model = SSTGT(node_feat_dim=NODE_FEATURE_DIM, hidden_dim=HIDDEN_DIM,
                  seq_len=TEMPORAL_SEQ_LEN, max_nodes=MAX_NODES)

    # Warm up model with dummy data
    dummy_X = np.zeros((1, MAX_NODES, NODE_FEATURE_DIM), dtype=np.float32)
    dummy_A = np.zeros((1, MAX_NODES, MAX_NODES), dtype=np.float32)
    dummy_inputs = [(dummy_X, dummy_A)] * TEMPORAL_SEQ_LEN
    _ = model(dummy_inputs)
    print(f"  → Model built: {model.count_params():,} parameters")

    # Pre-train
    print("\n[3/3] Self-supervised pre-training (normal data only)...")
    trainer = SSTGTTrainer(model, learning_rate=1e-3)
    history = trainer.pretrain(normal_snaps, epochs=10, batch_size=8,
                               save_path="/home/claude/ransomware_predictor/weights/sstgt")

    # Test inference on ransomware attack
    print("\n[Inference Test] Running on simulated ransomware attack...")
    attack_events = sim.generate_ransomware_attack(400)
    attack_builder = DynamicGraphBuilder(window_seconds=10)
    attack_snaps = attack_builder.build_from_events(attack_events)

    predictor = RansomwarePredictor(model)
    print(f"\n{'Window':<8} {'Phase':<18} {'Combined Risk':<15} {'Threat':<8} {'TTE(s)'}")
    print("-" * 65)
    for i, snap in enumerate(attack_snaps):
        result = predictor.ingest_snapshot(snap)
        if result["status"] == "active":
            tte = result["time_to_encryption_s"]
            print(f"{i:<8} {result['predicted_phase']:<18} "
                  f"{result['combined_risk']:<15.4f} "
                  f"{'⚠️ YES' if result['is_threat'] else 'NO':<8} "
                  f"{tte if tte else 'N/A'}")

    print("\n Module 2 complete.")
