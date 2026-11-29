from __future__ import annotations

import argparse
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import requests
from scapy.all import IP, TCP, UDP, sniff


@dataclass
class Flow:
    source_ip: str
    destination_ip: str
    source_port: int
    destination_port: int
    protocol: int
    started: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    forward_packets: int = 0
    backward_packets: int = 0
    forward_bytes: int = 0
    backward_bytes: int = 0
    forward_lengths: list[int] = field(default_factory=list)
    backward_lengths: list[int] = field(default_factory=list)

    def add(self, packet, forward: bool) -> None:
        now = time.time()
        length = len(packet)
        self.last_seen = now
        if forward:
            self.forward_packets += 1
            self.forward_bytes += length
            self.forward_lengths.append(length)
        else:
            self.backward_packets += 1
            self.backward_bytes += length
            self.backward_lengths.append(length)

    def payload(self, feature_names: list[str]) -> dict[str, float | str]:
        duration = max((self.last_seen - self.started) * 1_000_000, 1)
        total_packets = self.forward_packets + self.backward_packets
        all_lengths = self.forward_lengths + self.backward_lengths or [0]
        forward = self.forward_lengths or [0]
        backward = self.backward_lengths or [0]
        values = {name: 0.0 for name in feature_names}
        values.update(
            {
                "Destination Port": self.destination_port,
                "Flow Duration": duration,
                "Total Fwd Packets": self.forward_packets,
                "Total Length of Fwd Packets": self.forward_bytes,
                "Fwd Packet Length Max": max(forward),
                "Fwd Packet Length Min": min(forward),
                "Fwd Packet Length Mean": sum(forward) / len(forward),
                "Bwd Packet Length Max": max(backward),
                "Bwd Packet Length Min": min(backward),
                "Bwd Packet Length Mean": sum(backward) / len(backward),
                "Flow Bytes/s": (self.forward_bytes + self.backward_bytes) / duration * 1_000_000,
                "Flow Packets/s": total_packets / duration * 1_000_000,
                "Min Packet Length": min(all_lengths),
                "Max Packet Length": max(all_lengths),
                "Packet Length Mean": sum(all_lengths) / len(all_lengths),
                "Total Length of Fwd Packets": self.forward_bytes,
                "Subflow Fwd Bytes": self.forward_bytes,
                "act_data_pkt_fwd": self.forward_packets,
                "Average Packet Size": sum(all_lengths) / len(all_lengths),
            }
        )
        values["Source IP"] = self.source_ip
        values["Destination IP"] = self.destination_ip
        values["Source Port"] = self.source_port
        values["Protocol"] = self.protocol
        return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture local network flows for Intrusion Guard")
    parser.add_argument("--interface", help="Npcap interface name; omit for the default interface")
    parser.add_argument("--server", default="http://127.0.0.1:5000/predict")
    parser.add_argument("--model", default="artifacts/hybrid_ids.joblib", type=Path)
    parser.add_argument("--idle-timeout", default=5.0, type=float)
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    feature_names = bundle.get("all_features", list(bundle["selector"].feature_names_in_))
    flows: dict[tuple, Flow] = {}

    def expire() -> None:
        cutoff = time.time() - args.idle_timeout
        for key, flow in list(flows.items()):
            if flow.last_seen < cutoff:
                try:
                    response = requests.post(args.server, json=flow.payload(feature_names), timeout=10)
                    result = response.json()
                    print(f"{flow.source_ip}:{flow.source_port} -> {flow.destination_ip}:{flow.destination_port}: {result.get('prediction')}")
                except requests.RequestException as error:
                    print(f"Prediction request failed: {error}")
                del flows[key]

    def handle(packet) -> None:
        if IP not in packet or not (TCP in packet or UDP in packet):
            return
        transport = packet[TCP] if TCP in packet else packet[UDP]
        protocol = 6 if TCP in packet else 17
        forward_key = (packet[IP].src, packet[IP].dst, int(transport.sport), int(transport.dport), protocol)
        reverse_key = (packet[IP].dst, packet[IP].src, int(transport.dport), int(transport.sport), protocol)
        if forward_key in flows:
            flow = flows[forward_key]
            flow.add(packet, True)
        elif reverse_key in flows:
            flow = flows[reverse_key]
            flow.add(packet, False)
        else:
            flow = Flow(packet[IP].src, packet[IP].dst, int(transport.sport), int(transport.dport), protocol)
            flow.add(packet, True)
            flows[forward_key] = flow
        expire()

    print("Capturing traffic. Stop with Ctrl+C; predictions are sent to", args.server)
    sniff(iface=args.interface, prn=handle, store=False)


if __name__ == "__main__":
    main()
