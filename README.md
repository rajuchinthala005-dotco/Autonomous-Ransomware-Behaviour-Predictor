# Autonomous Ransomware Behaviour Predictor
### Self-Supervised Temporal Graph Transformers for Explainable, Pre-Encryption Ransomware Prediction

---

## Architecture Overview

```
Sysmon / Windows Event Logs
         │
         ▼
┌─────────────────────────────┐
│  MODULE 1: Graph Builder    │  ← Process-File-Network dynamic graph
│  module1_telemetry_graph.py │    (10-second temporal windows)
└────────────┬────────────────┘
             │  GraphSnapshot sequence
             ▼
┌─────────────────────────────┐
│  MODULE 2: SSTGT Model      │  ← Self-supervised pre-training on NORMAL data only
│  module2_sstgt_model.py     │    No ransomware samples needed (zero-day ready)
│                             │    Outputs: anomaly_score + risk_score + phase
└────────────┬────────────────┘
             │  inference_result
             ▼
┌─────────────────────────────┐
│  MODULE 5: FP Reducer       │  ← Topology + behavioral + temporal analysis
│  module5_fp_reduction.py    │    Suppresses false positives from backup/AV tools
└────────────┬────────────────┘
             │  adjusted_result
             ▼
┌─────────────────────────────┐
│  MODULE 3: Explainability   │  ← Graph Attention Rollout + SHAP
│  module3_explainability.py  │    Human-readable attack path narrative
│                             │    "Process X deleted shadow copies → 92% risk in 50s"
└────────────┬────────────────┘
             │  threat_report
             ▼
┌─────────────────────────────┐
│  MODULE 4: Response Engine  │  ← Autonomous: suspend process, snapshot files,
│  module4_response_engine.py │    isolate network — BEFORE encryption starts
└─────────────────────────────┘
```

---

## Five Problems Solved

| # | Problem | Solution | Module |
|---|---------|----------|--------|
| 1 | Zero-day & evasion resilience | Self-supervised contrastive learning on normal behavior | Module 2 |
| 2 | True pre-encryption prediction | Temporal graph forecasting (60s ahead) | Module 2 |
| 3 | Explainable predictions | Graph attention rollout + SHAP visualization | Module 3 |
| 4 | Autonomous pre-encryption response | Closed-loop: suspend → snapshot → isolate | Module 4 |
| 5 | Low false positives | Topology analysis distinguishing ransomware from backup/AV tools | Module 5 |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install tensorflow numpy scipy shap tqdm python-dateutil
# Windows only (for live telemetry):
pip install pywin32
```

### 2. Run Full Simulation Demo
```bash
python main_pipeline.py --mode simulate
```

### 3. Train on Your Own Sysmon Logs
```bash
# Export Sysmon logs to XML first:
# wevtutil epl Microsoft-Windows-Sysmon/Operational sysmon_export.xml
python main_pipeline.py --mode train --sysmon-xml sysmon_export.xml
```

### 4. Start Live Monitoring
```bash
python main_pipeline.py --mode monitor --poll-interval 5
```

### 5. Evaluate Model Performance
```bash
python main_pipeline.py --mode evaluate
```

---

## File Structure
```
ransomware_predictor/
├── main_pipeline.py              ← Entry point (run this)
├── module1_telemetry_graph.py    ← Sysmon ingestion + graph construction
├── module2_sstgt_model.py        ← SSTGT model + training + inference
├── module3_explainability.py     ← Attention rollout + SHAP explanations
├── module4_response_engine.py    ← Autonomous containment actions
├── module5_fp_reduction.py       ← False positive reduction engine
├── requirements.txt              ← Python dependencies
├── weights/                      ← Saved model weights (auto-created)
├── reports/                      ← JSON threat reports (auto-created)
├── snapshots/                    ← File snapshots taken on detection (auto-created)
└── logs/                         ← Audit logs + response logs (auto-created)
```

---

## Sysmon Configuration
For best results, deploy Sysmon with these event IDs enabled:
- **Event 1**  — Process Create (captures process spawning + command lines)
- **Event 3**  — Network Connection (captures C2 communication)
- **Event 10** — Process Access (captures process injection)
- **Event 11** — File Create (captures file writes)
- **Event 23** — File Delete (captures file deletions)
- **Event 26** — File Delete Logged (captures encrypted file replacements)

Recommended Sysmon config: https://github.com/SwiftOnSecurity/sysmon-config

---

## Response Actions (Module 4)

| Risk Score | Action |
|-----------|--------|
| > 30%     | Enhanced monitoring |
| > 50%     | File snapshot backup + SOC alert |
| > 65%     | Suspend suspicious process tree |
| > 80%     | Network isolation + forensic collection |

All actions are **logged**, **reversible**, and **rate-limited** to prevent
false-positive storms. Use `response_engine.undo_last_suspension()` to
resume processes if needed.

---

## Explainability Output Example
```
======================================================================
  RANSOMWARE PREDICTION REPORT — CRITICAL
======================================================================
  Phase        : PRE_ENCRYPTION
  Risk Score   : 87.3%
  Time to Enc  : ~20s

  🔐 PRE-ENCRYPTION: Mass file operations + deletion patterns. IMMINENT THREAT.

  NARRATIVE:
  THREAT ASSESSMENT: 87% encryption risk detected. |
  Process proc_9999 — accessed 47 files, deleted 12 files, attempted shadow copy deletion. |
  Top risk drivers: shadow_copy_access (+0.421), delete_ops_count (+0.312), exec_from_temp (+0.183).

  KEY RISK DRIVERS (SHAP):
  ▲ shadow_copy_access      ████████ +0.4210
  ▲ delete_ops_count        ██████   +0.3124
  ▲ exec_from_temp          ████     +0.1830

  RECOMMENDED ACTIONS:
    🔴 IMMEDIATE: Suspend suspicious process tree
    🔴 IMMEDIATE: Snapshot critical files to safe storage
    🔴 IMMEDIATE: Isolate endpoint from network
======================================================================
```

---

## Framework
- **ML**: TensorFlow 2.x / Keras
- **Graph NN**: Custom GAT layers (no external graph library required)
- **Telemetry**: Windows Sysmon (Event IDs 1, 3, 10, 11, 23, 26)
- **Explainability**: Attention rollout + Kernel SHAP
- **Response**: Win32 API (NtSuspendProcess) + Windows Firewall (netsh)
