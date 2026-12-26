"""
AUTONOMOUS RANSOMWARE BEHAVIOUR PREDICTOR
==========================================
End-to-end pipeline integrating all 5 modules:

  Module 1: Telemetry Ingestion & Dynamic Graph Builder
  Module 2: Self-Supervised Temporal Graph Transformer (SSTGT)
  Module 3: Explainability Engine (Attention Rollout + SHAP)
  Module 4: Autonomous Response Engine
  Module 5: False Positive Reduction Engine

Deployment modes:
  --mode train       Pre-train the model on normal telemetry
  --mode monitor     Live monitoring mode (reads Sysmon events)
  --mode simulate    Run a full demo with simulated data
  --mode evaluate    Evaluate model performance metrics

Usage:
  python main_pipeline.py --mode simulate
  python main_pipeline.py --mode train --sysmon-xml path/to/events.xml
  python main_pipeline.py --mode monitor
"""

import os
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import logging
import sys
import json
import argparse
import logging
import time
import numpy as np
from datetime import datetime
from pathlib import Path


# Add module directory to path
sys.path.insert(0, os.path.dirname(__file__))

from module1_telemetry_graph import (
    DynamicGraphBuilder, SysmonEventParser, TelemetrySimulator
)
from module2_sstgt_model import (
    SSTGT, SSTGTTrainer, RansomwarePredictor,
    NODE_FEATURE_DIM, HIDDEN_DIM, TEMPORAL_SEQ_LEN, MAX_NODES
)
from module3_explainability import ExplanationReportGenerator
from module4_response_engine import (
    AutonomousResponseEngine, ResponseConfig, ResponseAction
)
from module5_fp_reduction import FalsePositiveReducer

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"

LOGS_DIR.mkdir(parents=True, exist_ok=True)

import sys
import logging

sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)
logger = logging.getLogger("MainPipeline")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
WEIGHTS_PATH = "/home/claude/ransomware_predictor/weights/sstgt"
REPORTS_DIR = "/home/claude/ransomware_predictor/reports"
LOGS_DIR = "/home/claude/ransomware_predictor/logs"
WINDOW_SECONDS = 10


# ---------------------------------------------------------------------------
# Pipeline Builder
# ---------------------------------------------------------------------------

def build_pipeline(weights_path: str = WEIGHTS_PATH):
    """Construct and return all pipeline components."""
    logger.info("Building pipeline components...")

    # Model
    model = SSTGT(
        node_feat_dim=NODE_FEATURE_DIM,
        hidden_dim=HIDDEN_DIM,
        seq_len=TEMPORAL_SEQ_LEN,
        max_nodes=MAX_NODES
    )

    # Warm-up (required before loading weights)
    dummy_X = np.zeros((1, MAX_NODES, NODE_FEATURE_DIM), dtype=np.float32)
    dummy_A = np.zeros((1, MAX_NODES, MAX_NODES), dtype=np.float32)
    _ = model([(dummy_X, dummy_A)] * TEMPORAL_SEQ_LEN)
    logger.info(f"  Model: {model.count_params():,} parameters")

    # Load pre-trained weights if available
    if Path(weights_path + ".index").exists():
        model.load_weights(weights_path)
        logger.info(f"  Weights loaded from {weights_path}")
    else:
        logger.warning(f"  No weights found at {weights_path} — model is untrained.")

    # Components
    predictor = RansomwarePredictor(model)
    report_gen = ExplanationReportGenerator(model)
    fp_reducer = FalsePositiveReducer()

    config = ResponseConfig(
        snapshot_dir="/home/claude/ransomware_predictor/snapshots",
        log_path=f"{LOGS_DIR}/response.log",
        critical_paths=["/home/claude"],
        monitor_threshold=0.30,
        alert_threshold=0.50,
        suspend_threshold=0.65,
        isolate_threshold=0.80,
        response_cooldown_s=30
    )
    response_engine = AutonomousResponseEngine(config)

    return model, predictor, report_gen, fp_reducer, response_engine


# ---------------------------------------------------------------------------
# Mode: Train
# ---------------------------------------------------------------------------

def run_training(sysmon_xml_path: str = None, simulated_events: int = 1000):
    """Pre-train the SSTGT model on normal behavior data."""
    print("\n" + "=" * 65)
    print("  TRAINING MODE — Self-Supervised Pre-training")
    print("=" * 65)

    # Load telemetry
    if sysmon_xml_path and Path(sysmon_xml_path).exists():
        logger.info(f"Parsing Sysmon XML: {sysmon_xml_path}")
        events = SysmonEventParser.parse_xml_file(sysmon_xml_path)
        if not events:
            logger.warning("No events parsed from XML. Using simulation.")
            events = TelemetrySimulator().generate_normal(simulated_events)
    else:
        logger.info(f"Generating {simulated_events} simulated normal events...")
        events = TelemetrySimulator().generate_normal(simulated_events)

    # Build graphs
    builder = DynamicGraphBuilder(window_seconds=WINDOW_SECONDS)
    snapshots = builder.build_from_events(events)
    logger.info(f"Built {len(snapshots)} graph snapshots for training.")

    if len(snapshots) < TEMPORAL_SEQ_LEN + 2:
        logger.error(f"Need at least {TEMPORAL_SEQ_LEN + 2} snapshots. Got {len(snapshots)}.")
        return

    # Build and train model
    model = SSTGT(node_feat_dim=NODE_FEATURE_DIM, hidden_dim=HIDDEN_DIM,
                  seq_len=TEMPORAL_SEQ_LEN, max_nodes=MAX_NODES)
    dummy_X = np.zeros((1, MAX_NODES, NODE_FEATURE_DIM), dtype=np.float32)
    dummy_A = np.zeros((1, MAX_NODES, MAX_NODES), dtype=np.float32)
    _ = model([(dummy_X, dummy_A)] * TEMPORAL_SEQ_LEN)

    trainer = SSTGTTrainer(model, learning_rate=1e-3)
    Path(WEIGHTS_PATH).parent.mkdir(parents=True, exist_ok=True)
    history = trainer.pretrain(snapshots, epochs=30, batch_size=16,
                               save_path=WEIGHTS_PATH)

    if history:
        logger.info(f"Training complete. Final loss: {history[-1]:.4f}")
    print(f"\n Model saved to {WEIGHTS_PATH}")


# ---------------------------------------------------------------------------
# Mode: Monitor (Live)
# ---------------------------------------------------------------------------

def run_monitor(poll_interval_s: int = 5):
    """
    Live monitoring mode: reads Sysmon events continuously,
    builds graphs, runs prediction, and responds autonomously.
    """
    print("\n" + "=" * 65)
    print("  LIVE MONITORING MODE")
    print("=" * 65)

    model, predictor, report_gen, fp_reducer, response_engine = build_pipeline()

    print(f"\n⚡ Monitoring started. Poll interval: {poll_interval_s}s")
    print("   Press Ctrl+C to stop.\n")

    event_buffer = []
    last_processed_time = datetime.utcnow()

    try:
        while True:
            # Read new events from Sysmon channel
            new_events = SysmonEventParser.read_live_channel(max_events=200)
            # Filter to only events after last poll
            new_events = [e for e in new_events if e["timestamp"] > last_processed_time]

            if new_events:
                event_buffer.extend(new_events)
                last_processed_time = datetime.utcnow()
                logger.info(f"Ingested {len(new_events)} new events.")

                # Build new snapshot from buffer
                if len(event_buffer) > 0:
                    builder = DynamicGraphBuilder(window_seconds=WINDOW_SECONDS)
                    snaps = builder.build_from_events(event_buffer[-500:])  # sliding window

                    for snap in snaps[-3:]:  # process latest snapshots
                        result = predictor.ingest_snapshot(snap)
                        if result["status"] != "active":
                            continue

                        # Apply false positive reduction
                        result = fp_reducer.evaluate(result, predictor.snapshot_buffer, model)

                        risk = result.get("combined_risk_adjusted",
                                          result.get("combined_risk", 0))
                        phase = result.get("predicted_phase", "UNKNOWN")
                        tte = result.get("time_to_encryption_s")

                        if risk > 0.3:
                            logger.warning(
                                f"Risk={risk:.1%} | Phase={phase} | "
                                f"TTE={tte}s | Threat={result['is_threat']}"
                            )

                        if result["is_threat"]:
                            # Generate explanation
                            buf = predictor.snapshot_buffer[:TEMPORAL_SEQ_LEN]
                            seq_X, seq_A = [], []
                            for s in buf:
                                X, A, _ = s.to_numpy()
                                Xp, Ap = model.pad_graph(X, A)
                                seq_X.append(Xp)
                                seq_A.append(Ap)
                            X_seq = np.array(seq_X, dtype=np.float32)
                            A_seq = np.array(seq_A, dtype=np.float32)

                            report = report_gen.generate_report(result, snap, X_seq, A_seq)
                            report_gen.print_report(report)

                            # Save report
                            Path(REPORTS_DIR).mkdir(parents=True, exist_ok=True)
                            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                            report_path = f"{REPORTS_DIR}/threat_{ts}.json"
                            with open(report_path, "w") as f:
                                json.dump(report, f, indent=2, default=str)

                            # Autonomous response
                            actions = response_engine.evaluate_and_respond(result, report)
                            if actions:
                                action_names = [a.value.upper() for a in actions]
                                logger.critical(
                                    f" AUTO-RESPONSE TRIGGERED: {' + '.join(action_names)}"
                                )

            time.sleep(poll_interval_s)

    except KeyboardInterrupt:
        print("\n\n  Monitoring stopped by user.")
        response_engine.print_status()


# ---------------------------------------------------------------------------
# Mode: Simulate (Full Demo)
# ---------------------------------------------------------------------------

def run_simulation():
    """
    Full end-to-end simulation demonstrating all 5 modules.
    No live Windows telemetry required.
    """
    print("\n" + "=" * 65)
    print("  SIMULATION MODE — Full End-to-End Demo")
    print("=" * 65)

    sim = TelemetrySimulator(seed=42)
    Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)
    Path(REPORTS_DIR).mkdir(parents=True, exist_ok=True)

    # ---- STEP 1: Generate training data ----
    print("\n Step 1: Generating telemetry data...")
    normal_events = sim.generate_normal(800)
    attack_events = sim.generate_ransomware_attack(500)

    builder_normal = DynamicGraphBuilder(window_seconds=WINDOW_SECONDS)
    normal_snaps = builder_normal.build_from_events(normal_events)
    builder_attack = DynamicGraphBuilder(window_seconds=WINDOW_SECONDS)
    attack_snaps = builder_attack.build_from_events(attack_events)
    print(f"   Normal snapshots: {len(normal_snaps)} | Attack snapshots: {len(attack_snaps)}")

    # ---- STEP 2: Build and train model ----
    print("\n Step 2: Self-supervised pre-training (SSTGT)...")
    model = SSTGT(node_feat_dim=NODE_FEATURE_DIM, hidden_dim=HIDDEN_DIM,
                  seq_len=TEMPORAL_SEQ_LEN, max_nodes=MAX_NODES)
    dummy_X = np.zeros((1, MAX_NODES, NODE_FEATURE_DIM), dtype=np.float32)
    dummy_A = np.zeros((1, MAX_NODES, MAX_NODES), dtype=np.float32)
    _ = model([(dummy_X, dummy_A)] * TEMPORAL_SEQ_LEN)

    trainer = SSTGTTrainer(model, learning_rate=1e-3)
    Path(WEIGHTS_PATH).parent.mkdir(parents=True, exist_ok=True)
    history = trainer.pretrain(normal_snaps, epochs=15, batch_size=16,
                               save_path=WEIGHTS_PATH)
    print(f"     Pre-training complete. Final loss: {history[-1]:.4f}")
    print(f"     Anomaly threshold calibrated: {float(model.anomaly_threshold):.4f}")
    print(f"     (No ransomware samples used — zero-day ready!)")

    # ---- STEP 3: Calibrate FP reducer ----
    print("\n Step 3: Calibrating false positive reducer...")
    predictor_normal = RansomwarePredictor(model)
    predictor_attack = RansomwarePredictor(model)
    fp_reducer = FalsePositiveReducer()

    normal_scores = [r["combined_risk"] for s in normal_snaps
                     if (r := predictor_normal.ingest_snapshot(s))["status"] == "active"]
    attack_scores = [r["combined_risk"] for s in attack_snaps
                     if (r := predictor_attack.ingest_snapshot(s))["status"] == "active"]

    if normal_scores and attack_scores:
        fp_reducer.calibrate(np.array(normal_scores), np.array(attack_scores))
    print(f"   FP reducer calibrated on {len(normal_scores)} normal + "
          f"{len(attack_scores)} attack score samples")

    # ---- STEP 4: Set up explanation engine ----
    print("\n Step 4: Setting up explainability engine...")
    report_gen = ExplanationReportGenerator(model)
    bg_X, bg_A = [], []
    for snap in normal_snaps[:25]:
        X, A, _ = snap.to_numpy()
        Xp, Ap = model.pad_graph(X, A)
        bg_X.append(Xp)
        bg_A.append(Ap)
    if bg_X:
        report_gen.shap_explainer.set_background(
            np.array(bg_X, dtype=np.float32),
            np.array(bg_A, dtype=np.float32)
        )
    print("   Explainability engine ready.")

    # ---- STEP 5: Configure response engine ----
    print("\n Step 5: Configuring autonomous response engine...")
    config = ResponseConfig(
        snapshot_dir="/home/claude/ransomware_predictor/snapshots",
        log_path=f"{LOGS_DIR}/response.log",
        critical_paths=["/home/claude/ransomware_predictor"],
        monitor_threshold=0.30,
        alert_threshold=0.48,
        suspend_threshold=0.60,
        isolate_threshold=0.75,
        response_cooldown_s=5
    )
    response_engine = AutonomousResponseEngine(config)
    print("   Response engine configured.")

    # ---- STEP 6: Run live simulation ----
    print("\n" + "=" * 65)
    print("   SIMULATING RANSOMWARE ATTACK — LIVE PREDICTION")
    print("=" * 65)
    print(f"\n{'Win':>4} {'Phase':<18} {'Raw':>6} {'Adj':>6} {'Threat':>7} "
          f"{'TTE':>6}  {'Response'}")
    print("-" * 75)

    predictor = RansomwarePredictor(model)
    first_threat_window = None
    all_reports = []

    for i, snap in enumerate(attack_snaps):
        result = predictor.ingest_snapshot(snap)
        if result["status"] != "active":
            continue

        # Apply FP reduction
        result_adj = fp_reducer.evaluate(result, predictor.snapshot_buffer, model)
        raw = result["combined_risk"]
        adj = result_adj.get("combined_risk_adjusted", raw)
        phase = result["predicted_phase"]
        is_threat = result_adj["is_threat"]
        tte = result.get("time_to_encryption_s")

        response_str = ""
        if is_threat:
            # Generate explanation
            buf = predictor.snapshot_buffer[:TEMPORAL_SEQ_LEN]
            seq_X, seq_A = [], []
            for s in buf:
                X, A, _ = s.to_numpy()
                Xp, Ap = model.pad_graph(X, A)
                seq_X.append(Xp)
                seq_A.append(Ap)
            X_seq = np.array(seq_X, dtype=np.float32)
            A_seq = np.array(seq_A, dtype=np.float32)

            report = report_gen.generate_report(result, snap, X_seq, A_seq)
            all_reports.append(report)

            if first_threat_window is None:
                first_threat_window = i

            # Autonomous response
            actions = response_engine.evaluate_and_respond(result_adj, report)
            if actions:
                response_str = "+".join(a.value[:6].upper() for a in actions[:3])

        if raw > 0.2 or is_threat:
            threat_icon = "🔴" if is_threat else "🟡" if raw > 0.35 else "🟢"
            print(f"{i:>4} {phase:<18} {raw:>5.1%} {adj:>5.1%} "
                  f"  {threat_icon}     "
                  f"{str(tte) + 's':>6}  {response_str}")

    # ---- STEP 7: Final summary ----
    print("\n" + "=" * 65)
    print("   SIMULATION SUMMARY")
    print("=" * 65)
    stats = fp_reducer.get_stats()
    print(f"  Total windows processed : {stats['total_processed']}")
    print(f"  First threat detected   : Window {first_threat_window} "
          f"({'pre-encryption!' if first_threat_window is not None and first_threat_window < len(attack_snaps) * 0.7 else 'late'})")
    print(f"  Total threat detections : {len(all_reports)}")
    print(f"  FP reductions applied   : {stats['false_positive_reductions']}")
    print(f"  Audit log entries       : {len(response_engine.audit_log)}")

    # Print best report
    if all_reports:
        print("\n HIGHEST-RISK THREAT REPORT:")
        best_report = max(all_reports, key=lambda r: r["combined_risk_score"])
        report_gen.print_report(best_report)

        # Save best report
        report_path = f"{REPORTS_DIR}/best_threat_report.json"
        with open(report_path, "w") as f:
            json.dump(best_report, f, indent=2, default=str)
        print(f"\n   Report saved → {report_path}")

    # Save audit log
    audit_path = f"{LOGS_DIR}/audit_log.json"
    with open(audit_path, "w") as f:
        json.dump(response_engine.get_audit_log(), f, indent=2)
    print(f"   Audit log saved → {audit_path}")
    response_engine.print_status()
    print("\n Simulation complete.")


# ---------------------------------------------------------------------------
# Mode: Evaluate
# ---------------------------------------------------------------------------

def run_evaluation():
    """Compute precision, recall, F1, and AUC on simulated data."""
    print("\n" + "=" * 65)
    print("  EVALUATION MODE — Performance Metrics")
    print("=" * 65)

    sim = TelemetrySimulator(seed=123)  # Different seed for eval

    # Generate eval data
    normal_events = sim.generate_normal(500)
    attack_events = sim.generate_ransomware_attack(300)

    builder_n = DynamicGraphBuilder(window_seconds=WINDOW_SECONDS)
    normal_snaps = builder_n.build_from_events(normal_events)
    builder_a = DynamicGraphBuilder(window_seconds=WINDOW_SECONDS)
    attack_snaps = builder_a.build_from_events(attack_events)

    model, predictor, _, fp_reducer, _ = build_pipeline()

    # Run on normal (should produce NO threats)
    print("\nEvaluating on normal behavior...")
    normal_pred, normal_risk = [], []
    for snap in normal_snaps:
        r = predictor.ingest_snapshot(snap)
        if r["status"] == "active":
            r_adj = fp_reducer.evaluate(r, predictor.snapshot_buffer, model)
            normal_pred.append(int(r_adj["is_threat"]))
            normal_risk.append(r_adj.get("combined_risk_adjusted", r["combined_risk"]))

    # Run on attack (should produce THREATS)
    print("Evaluating on ransomware attack...")
    predictor2 = RansomwarePredictor(model)
    fp_reducer2 = FalsePositiveReducer()
    attack_pred, attack_risk = [], []
    for snap in attack_snaps:
        r = predictor2.ingest_snapshot(snap)
        if r["status"] == "active":
            r_adj = fp_reducer2.evaluate(r, predictor2.snapshot_buffer, model)
            attack_pred.append(int(r_adj["is_threat"]))
            attack_risk.append(r_adj.get("combined_risk_adjusted", r["combined_risk"]))

    # Compute metrics
    tp = sum(attack_pred)
    fn = len(attack_pred) - tp
    fp = sum(normal_pred)
    tn = len(normal_pred) - fp

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    fpr = fp / max(fp + tn, 1)

    print(f"\n{'─'*45}")
    print(f"  EVALUATION RESULTS")
    print(f"{'─'*45}")
    print(f"  True Positives  : {tp:>4}  (attacks caught)")
    print(f"  False Negatives : {fn:>4}  (attacks missed)")
    print(f"  False Positives : {fp:>4}  (benign flagged)")
    print(f"  True Negatives  : {tn:>4}  (benign correctly cleared)")
    print(f"{'─'*45}")
    print(f"  Precision       : {precision:.1%}")
    print(f"  Recall          : {recall:.1%}")
    print(f"  F1 Score        : {f1:.1%}")
    print(f"  False Positive Rate: {fpr:.1%}")
    print(f"{'─'*45}")

    # Find first detection window
    first_detect = next((i for i, p in enumerate(attack_pred) if p), None)
    total_attack_windows = len(attack_pred)
    if first_detect is not None:
        phase_fraction = first_detect / max(total_attack_windows, 1)
        print(f"\n    First detection at window {first_detect}/{total_attack_windows} "
              f"({phase_fraction:.0%} through attack)")
        if phase_fraction < 0.5:
            print("   PRE-ENCRYPTION DETECTION ACHIEVED!")
        elif phase_fraction < 0.75:
            print("    Early detection but some attack progress occurred.")
        else:
            print("   Late detection — model needs more training data.")


# ---------------------------------------------------------------------------
# Argument Parser & Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Ransomware Behaviour Predictor"
    )
    parser.add_argument("--mode", choices=["train", "monitor", "simulate", "evaluate"],
                        default="simulate",
                        help="Execution mode (default: simulate)")
    parser.add_argument("--sysmon-xml", type=str, default=None,
                        help="Path to Sysmon XML export file (for train/monitor mode)")
    parser.add_argument("--simulated-events", type=int, default=1000,
                        help="Number of simulated events for training (default: 1000)")
    parser.add_argument("--poll-interval", type=int, default=5,
                        help="Poll interval in seconds for monitor mode (default: 5)")

    args = parser.parse_args()

    # Create output directories
    for d in [LOGS_DIR, REPORTS_DIR,
              "/home/claude/ransomware_predictor/weights",
              "/home/claude/ransomware_predictor/snapshots"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting Autonomous Ransomware Behaviour Predictor — mode={args.mode}")

    if args.mode == "train":
        run_training(args.sysmon_xml, args.simulated_events)
    elif args.mode == "monitor":
        run_monitor(args.poll_interval)
    elif args.mode == "simulate":
        run_simulation()
    elif args.mode == "evaluate":
        run_evaluation()


if __name__ == "__main__":
    main()
