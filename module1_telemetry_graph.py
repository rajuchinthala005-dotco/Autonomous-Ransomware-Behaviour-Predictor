"""
MODULE 1: Telemetry Ingestion & Dynamic Graph Builder
======================================================
Reads Windows Event Logs / Sysmon XML events and builds
a dynamic Process-File-Network graph evolving over time.

Sysmon Event IDs used:
  1  - Process Create
  3  - Network Connection
  11 - File Create
  23 - File Delete
  26 - File Delete (logged)
  10 - Process Access
"""

import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import numpy as np 
import json
import logging

# Windows-specific imports (gracefully handled for dev/test environments)
try:
    import win32evtlog
    import win32evtlogutil
    import win32con
    WINDOWS_AVAILABLE = True
except ImportError:
    WINDOWS_AVAILABLE = False
    logging.warning("pywin32 not available — using simulated/file-based telemetry.")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Node & Edge Feature Definitions
# ---------------------------------------------------------------------------

PROCESS_FEATURES = [
    "pid", "ppid", "has_network", "file_ops_count",
    "delete_ops_count", "shadow_copy_access", "entropy_score",
    "is_system", "is_signed", "exec_from_temp"
]

FILE_FEATURES = [
    "extension_risk",   # 0=safe, 1=doc/xls, 2=exe/dll, 3=shadow/backup
    "access_count", "delete_flag", "rename_flag", "size_bucket"
]

NETWORK_FEATURES = [
    "dst_port_risk",    # 0=normal, 1=unusual, 2=known C2 port
    "is_external", "bytes_sent_bucket", "connection_count"
]

EDGE_FEATURES = [
    "relation_type",    # 0=spawned, 1=file_read, 2=file_write, 3=file_delete, 4=network
    "timestamp_delta",  # seconds since last edge of same type
    "frequency"         # how many times this edge occurred in window
]

EXTENSION_RISK_MAP = {
    ".exe": 2, ".dll": 2, ".bat": 2, ".ps1": 2, ".vbs": 2,
    ".docx": 1, ".xlsx": 1, ".pdf": 1, ".jpg": 1, ".png": 1,
    ".bak": 3, ".vhd": 3, ".vhdx": 3, ".shadow": 3,
}

C2_PORTS = {4444, 1337, 8080, 8888, 31337, 6667, 6666}
UNUSUAL_PORTS = {9001, 9050, 9150}  # Tor-like


# ---------------------------------------------------------------------------
# Graph Snapshot (one time window)
# ---------------------------------------------------------------------------

class GraphSnapshot:
    """
    Represents the system behavior graph for a single time window (default 10s).
    Nodes: processes, files, network endpoints.
    Edges: interactions between them.
    """

    def __init__(self, window_start: datetime, window_seconds: int = 10):
        self.window_start = window_start
        self.window_end = window_start + timedelta(seconds=window_seconds)
        self.nodes: Dict[str, dict] = {}        # node_id -> feature dict
        self.edges: List[dict] = []             # list of edge dicts
        self.node_index: Dict[str, int] = {}    # node_id -> integer index
        self._next_idx = 0

    def add_node(self, node_id: str, node_type: str, features: dict):
        if node_id not in self.nodes:
            self.nodes[node_id] = {"type": node_type, "features": features}
            self.node_index[node_id] = self._next_idx
            self._next_idx += 1
        else:
            # Update existing node features (e.g., increment counters)
            for k, v in features.items():
                if k.endswith("_count"):
                    self.nodes[node_id]["features"][k] = \
                        self.nodes[node_id]["features"].get(k, 0) + v
                else:
                    self.nodes[node_id]["features"][k] = v

    def add_edge(self, src: str, dst: str, relation: int,
                 timestamp: datetime, freq: int = 1):
        if src in self.node_index and dst in self.node_index:
            self.edges.append({
                "src": self.node_index[src],
                "dst": self.node_index[dst],
                "features": [relation, 0.0, freq]
            })

    def to_numpy(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (node_feature_matrix, adjacency_matrix, edge_feature_matrix)
        suitable for feeding into a GNN.
        """
        n = len(self.nodes)
        if n == 0:
            return np.zeros((1, 10)), np.zeros((1, 1)), np.zeros((1, 3))

        # Build node feature matrix (pad/truncate to fixed size 10)
        X = np.zeros((n, 10), dtype=np.float32)
        for node_id, node_data in self.nodes.items():
            idx = self.node_index[node_id]
            feats = list(node_data["features"].values())[:10]
            X[idx, :len(feats)] = feats

        # Build adjacency matrix
        A = np.zeros((n, n), dtype=np.float32)
        for edge in self.edges:
            A[edge["src"], edge["dst"]] = 1.0
            A[edge["dst"], edge["src"]] = 1.0  # undirected

        # Edge feature matrix (flatten for simplicity)
        E = np.array([e["features"] for e in self.edges], dtype=np.float32) \
            if self.edges else np.zeros((1, 3), dtype=np.float32)

        return X, A, E


# ---------------------------------------------------------------------------
# Sysmon XML Event Parser
# ---------------------------------------------------------------------------

class SysmonEventParser:
    """
    Parses Sysmon XML log files or Windows Event Log channels.
    Produces structured event dicts.
    """

    NS = "http://schemas.microsoft.com/win/2004/08/events/event"

    @staticmethod
    def parse_xml_file(filepath: str) -> List[dict]:
        """Parse a Sysmon XML export file (evtx exported to XML)."""
        events = []
        try:
            tree = ET.parse(filepath)
            root = tree.getroot()
            for event_elem in root.findall(".//{%s}Event" % SysmonEventParser.NS):
                parsed = SysmonEventParser._parse_event_element(event_elem)
                if parsed:
                    events.append(parsed)
        except Exception as e:
            logger.error(f"Failed to parse XML file {filepath}: {e}")
        return events

    @staticmethod
    def _parse_event_element(elem) -> Optional[dict]:
        ns = SysmonEventParser.NS
        try:
            system = elem.find(f"{{{ns}}}System")
            event_id = int(system.find(f"{{{ns}}}EventID").text)
            time_str = system.find(f"{{{ns}}}TimeCreated").attrib.get("SystemTime", "")
            timestamp = datetime.fromisoformat(time_str.replace("Z", "+00:00")) \
                if time_str else datetime.utcnow()

            data_elem = elem.find(f"{{{ns}}}EventData")
            data = {}
            if data_elem is not None:
                for d in data_elem.findall(f"{{{ns}}}Data"):
                    name = d.attrib.get("Name", "")
                    data[name] = d.text or ""

            return {"event_id": event_id, "timestamp": timestamp, "data": data}
        except Exception:
            return None

    @staticmethod
    def read_live_channel(channel: str = "Microsoft-Windows-Sysmon/Operational",
                          max_events: int = 500) -> List[dict]:
        """Read live events from Windows Event Log channel."""
        if not WINDOWS_AVAILABLE:
            logger.warning("Live channel reading unavailable — returning empty list.")
            return []
        events = []
        try:
            handle = win32evtlog.OpenEventLog(None, channel)
            flags = win32evtlog.EVENTLOG_BACKWARDS_READ | win32evtlog.EVENTLOG_SEQUENTIAL_READ
            raw_events = win32evtlog.ReadEventLog(handle, flags, 0)
            for ev in raw_events[:max_events]:
                xml_str = win32evtlogutil.SafeFormatMessage(ev, channel)
                # Parse XML string
                try:
                    root = ET.fromstring(xml_str)
                    parsed = SysmonEventParser._parse_event_element(root)
                    if parsed:
                        events.append(parsed)
                except Exception:
                    pass
            win32evtlog.CloseEventLog(handle)
        except Exception as e:
            logger.error(f"Error reading live channel: {e}")
        return events


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

class DynamicGraphBuilder:
    """
    Converts a stream of Sysmon events into a sequence of GraphSnapshots
    (temporal graph — one snapshot per time window).
    """

    def __init__(self, window_seconds: int = 10):
        self.window_seconds = window_seconds
        self.snapshots: List[GraphSnapshot] = []

    def build_from_events(self, events: List[dict]) -> List[GraphSnapshot]:
        """
        Main entry point: takes raw parsed events, returns temporal graph snapshots.
        """
        if not events:
            logger.warning("No events provided to graph builder.")
            return []

        # Sort by timestamp
        events = sorted(events, key=lambda e: e["timestamp"])
        t_start = events[0]["timestamp"]
        current_window = GraphSnapshot(t_start, self.window_seconds)

        for event in events:
            ts = event["timestamp"]
            # Roll to next window if needed
            while ts >= current_window.window_end:
                self.snapshots.append(current_window)
                current_window = GraphSnapshot(current_window.window_end, self.window_seconds)

            self._process_event(event, current_window)

        self.snapshots.append(current_window)  # final window
        logger.info(f"Built {len(self.snapshots)} graph snapshots from {len(events)} events.")
        return self.snapshots

    def _process_event(self, event: dict, snap: GraphSnapshot):
        eid = event["event_id"]
        data = event["data"]
        ts = event["timestamp"]

        if eid == 1:    # Process Create
            self._handle_process_create(data, snap, ts)
        elif eid == 3:  # Network Connection
            self._handle_network_connect(data, snap, ts)
        elif eid in (11, 23, 26):  # File Create / Delete
            self._handle_file_event(data, snap, ts, eid)
        elif eid == 10: # Process Access
            self._handle_process_access(data, snap, ts)

    def _handle_process_create(self, data: dict, snap: GraphSnapshot, ts: datetime):
        pid = data.get("ProcessId", "0")
        ppid = data.get("ParentProcessId", "0")
        image = data.get("Image", "unknown.exe").lower()
        cmd = data.get("CommandLine", "").lower()

        exec_from_temp = int(any(p in image for p in ["\\temp\\", "\\appdata\\", "\\tmp\\"]))
        is_system = int(any(s in image for s in ["\\system32\\", "\\syswow64\\"]))
        shadow_access = int("vssadmin" in cmd or "wmic shadowcopy" in cmd or
                            "bcdedit" in cmd or "wbadmin" in cmd)

        node_id = f"proc_{pid}"
        snap.add_node(node_id, "process", {
            "pid": int(pid) % 65536,
            "ppid": int(ppid) % 65536,
            "has_network": 0,
            "file_ops_count": 0,
            "delete_ops_count": 0,
            "shadow_copy_access": shadow_access,
            "entropy_score": self._cmd_entropy(cmd),
            "is_system": is_system,
            "is_signed": 0,  # Would query Authenticode in production
            "exec_from_temp": exec_from_temp
        })

        # Edge: parent spawned child
        parent_id = f"proc_{ppid}"
        snap.add_node(parent_id, "process", {"pid": int(ppid) % 65536,
                                              "ppid": 0, "has_network": 0,
                                              "file_ops_count": 0,
                                              "delete_ops_count": 0,
                                              "shadow_copy_access": 0,
                                              "entropy_score": 0.0,
                                              "is_system": 0, "is_signed": 0,
                                              "exec_from_temp": 0})
        snap.add_edge(parent_id, node_id, relation=0, timestamp=ts)

    def _handle_file_event(self, data: dict, snap: GraphSnapshot,
                           ts: datetime, eid: int):
        pid = data.get("ProcessId", "0")
        target = data.get("TargetFilename", data.get("SourceFileName", "unknown"))
        ext = os.path.splitext(target)[1].lower()
        ext_risk = EXTENSION_RISK_MAP.get(ext, 0)
        is_delete = int(eid in (23, 26))

        file_id = f"file_{hash(target) % 1_000_000}"
        snap.add_node(file_id, "file", {
            "extension_risk": ext_risk,
            "access_count": 1,
            "delete_flag": is_delete,
            "rename_flag": 0,
            "size_bucket": 0
        })

        proc_id = f"proc_{pid}"
        snap.add_node(proc_id, "process", {"pid": int(pid) % 65536,
                                            "ppid": 0, "has_network": 0,
                                            "file_ops_count": 1,
                                            "delete_ops_count": is_delete,
                                            "shadow_copy_access": 0,
                                            "entropy_score": 0.0,
                                            "is_system": 0, "is_signed": 0,
                                            "exec_from_temp": 0})

        relation = 3 if is_delete else 2  # file_delete or file_write
        snap.add_edge(proc_id, file_id, relation=relation, timestamp=ts)

    def _handle_network_connect(self, data: dict, snap: GraphSnapshot, ts: datetime):
        pid = data.get("ProcessId", "0")
        dst_ip = data.get("DestinationIp", "0.0.0.0")
        dst_port = int(data.get("DestinationPort", 0))
        is_external = int(not dst_ip.startswith(("10.", "192.168.", "172.")))
        port_risk = 2 if dst_port in C2_PORTS else (1 if dst_port in UNUSUAL_PORTS else 0)

        net_id = f"net_{hash(dst_ip) % 1_000_000}"
        snap.add_node(net_id, "network", {
            "dst_port_risk": port_risk,
            "is_external": is_external,
            "bytes_sent_bucket": 0,
            "connection_count": 1
        })

        proc_id = f"proc_{pid}"
        snap.add_node(proc_id, "process", {"pid": int(pid) % 65536,
                                            "ppid": 0, "has_network": 1,
                                            "file_ops_count": 0,
                                            "delete_ops_count": 0,
                                            "shadow_copy_access": 0,
                                            "entropy_score": 0.0,
                                            "is_system": 0, "is_signed": 0,
                                            "exec_from_temp": 0})
        snap.add_edge(proc_id, net_id, relation=4, timestamp=ts)

    def _handle_process_access(self, data: dict, snap: GraphSnapshot, ts: datetime):
        src_pid = data.get("SourceProcessId", "0")
        tgt_pid = data.get("TargetProcessId", "0")
        src_id = f"proc_{src_pid}"
        tgt_id = f"proc_{tgt_pid}"
        for nid, pid in [(src_id, src_pid), (tgt_id, tgt_pid)]:
            snap.add_node(nid, "process", {"pid": int(pid) % 65536,
                                            "ppid": 0, "has_network": 0,
                                            "file_ops_count": 0,
                                            "delete_ops_count": 0,
                                            "shadow_copy_access": 0,
                                            "entropy_score": 0.0,
                                            "is_system": 0, "is_signed": 0,
                                            "exec_from_temp": 0})
        snap.add_edge(src_id, tgt_id, relation=0, timestamp=ts)

    @staticmethod
    def _cmd_entropy(s: str) -> float:
        """Shannon entropy of a command string (normalized 0-1)."""
        if not s:
            return 0.0
        freq = defaultdict(int)
        for c in s:
            freq[c] += 1
        n = len(s)
        import math
        entropy = -sum((f / n) * math.log2(f / n) for f in freq.values())
        return round(min(entropy / 8.0, 1.0), 4)


# ---------------------------------------------------------------------------
# Simulation Helper (for testing without live Sysmon)
# ---------------------------------------------------------------------------

class TelemetrySimulator:
    """
    Generates realistic simulated Sysmon events for:
      - Normal behavior (baseline)
      - Ransomware attack phases: recon → exfil → encrypt
    Used when no live Windows telemetry is available.
    """

    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        self.base_time = datetime.utcnow()

    def generate_normal(self, n_events: int = 300) -> List[dict]:
        events = []
        t = self.base_time
        pids = [1000, 1200, 1400, 1600, 1800]
        for i in range(n_events):
            t += timedelta(seconds=np.random.exponential(0.5))
            eid = np.random.choice([1, 3, 11], p=[0.2, 0.3, 0.5])
            pid = str(np.random.choice(pids))
            if eid == 1:
                events.append({"event_id": 1, "timestamp": t,
                                "data": {"ProcessId": pid, "ParentProcessId": "800",
                                         "Image": "C:\\Windows\\System32\\svchost.exe",
                                         "CommandLine": "svchost -k netsvcs"}})
            elif eid == 3:
                events.append({"event_id": 3, "timestamp": t,
                                "data": {"ProcessId": pid,
                                         "DestinationIp": "192.168.1.10",
                                         "DestinationPort": str(np.random.choice([80, 443, 8080]))}})
            else:
                exts = [".docx", ".xlsx", ".pdf", ".txt", ".png"]
                ext = np.random.choice(exts)
                events.append({"event_id": 11, "timestamp": t,
                                "data": {"ProcessId": pid,
                                         "TargetFilename": f"C:\\Users\\user\\Documents\\file{i}{ext}"}})
        return events

    def generate_ransomware_attack(self, n_events: int = 400) -> List[dict]:
        """
        Simulates a 3-phase ransomware attack:
          Phase 1 (recon):    process spawning, shadow copy access, file enumeration
          Phase 2 (exfil):    external network connections to unusual ports
          Phase 3 (encrypt):  mass file writes/deletes, renamed extensions
        """
        events = []
        t = self.base_time
        attacker_pid = "9999"
        parent_pid = "1000"

        # Phase 1: Reconnaissance (first 30% of events)
        recon_count = int(n_events * 0.3)
        for i in range(recon_count):
            t += timedelta(seconds=np.random.exponential(0.2))
            if i < 5:
                # Drop and execute malicious process
                events.append({"event_id": 1, "timestamp": t,
                                "data": {"ProcessId": attacker_pid,
                                         "ParentProcessId": parent_pid,
                                         "Image": "C:\\Users\\user\\AppData\\Local\\Temp\\svchost32.exe",
                                         "CommandLine": "vssadmin delete shadows /all /quiet"}})
            else:
                # File enumeration
                events.append({"event_id": 11, "timestamp": t,
                                "data": {"ProcessId": attacker_pid,
                                         "TargetFilename": f"C:\\Users\\user\\Documents\\doc{i}.docx"}})

        # Phase 2: Exfiltration (next 20%)
        exfil_count = int(n_events * 0.2)
        for i in range(exfil_count):
            t += timedelta(seconds=np.random.exponential(0.3))
            events.append({"event_id": 3, "timestamp": t,
                            "data": {"ProcessId": attacker_pid,
                                     "DestinationIp": "185.220.101.47",  # External/TOR
                                     "DestinationPort": str(np.random.choice([4444, 9050, 1337]))}})

        # Phase 3: Encryption (final 50%)
        encrypt_count = n_events - recon_count - exfil_count
        for i in range(encrypt_count):
            t += timedelta(seconds=np.random.exponential(0.05))  # Very rapid
            if i % 3 == 0:
                # Delete original file
                events.append({"event_id": 23, "timestamp": t,
                                "data": {"ProcessId": attacker_pid,
                                         "TargetFilename": f"C:\\Users\\user\\Documents\\doc{i}.docx"}})
            else:
                # Write encrypted version
                events.append({"event_id": 11, "timestamp": t,
                                "data": {"ProcessId": attacker_pid,
                                         "TargetFilename": f"C:\\Users\\user\\Documents\\doc{i}.locked"}})

        return sorted(events, key=lambda e: e["timestamp"])


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("MODULE 1: Telemetry Ingestion & Graph Builder")
    print("=" * 60)

    sim = TelemetrySimulator()

    print("\n[1/2] Generating normal behavior telemetry (300 events)...")
    normal_events = sim.generate_normal(300)
    builder = DynamicGraphBuilder(window_seconds=10)
    normal_snapshots = builder.build_from_events(normal_events)
    print(f"  → {len(normal_snapshots)} graph snapshots created.")
    X, A, E = normal_snapshots[0].to_numpy()
    print(f"  → Snapshot[0]: {X.shape[0]} nodes, {A.sum().astype(int)} edges")

    print("\n[2/2] Generating ransomware attack telemetry (400 events)...")
    attack_events = sim.generate_ransomware_attack(400)
    builder2 = DynamicGraphBuilder(window_seconds=10)
    attack_snapshots = builder2.build_from_events(attack_events)
    print(f"  → {len(attack_snapshots)} graph snapshots created.")
    X2, A2, E2 = attack_snapshots[-1].to_numpy()
    print(f"  → Last Snapshot: {X2.shape[0]} nodes, {A2.sum().astype(int)} edges")

    print("\n Module 1 complete — snapshots ready for SSTGT model.")
