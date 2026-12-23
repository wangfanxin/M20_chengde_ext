#!/usr/bin/env python3
"""Discover Hikvision/HIKMICRO IP cameras on a Linux L2 interface via SADP (UDP 37020)."""
import argparse
import re
import select
import socket
import struct
import time
import uuid


def discover(iface: str, src_ip: str, timeout: float = 5.0):
    raw = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
    raw.bind((iface, 0))
    raw.setblocking(False)

    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    udp.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, iface.encode() + b"\0")
    udp.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(src_ip))
    udp.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
    udp.bind(("0.0.0.0", 37020))
    udp.setsockopt(
        socket.IPPROTO_IP,
        socket.IP_ADD_MEMBERSHIP,
        socket.inet_aton("239.255.255.250") + socket.inet_aton(src_ip),
    )

    probe = (
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<Probe><Uuid>{str(uuid.uuid4()).upper()}</Uuid><Types>inquiry</Types></Probe>'
    ).encode("utf-8")

    for _ in range(2):
        udp.sendto(probe, ("239.255.255.250", 37020))
        time.sleep(0.2)

    found = {}
    t0 = time.time()
    while time.time() - t0 < timeout:
        r, _, _ = select.select([raw], [], [], 0.3)
        if not r:
            continue
        pkt = raw.recv(4096)
        if len(pkt) < 42:
            continue
        if struct.unpack("!H", pkt[12:14])[0] != 0x0800 or pkt[23] != 17:
            continue
        ihl = (pkt[14] & 0x0F) * 4
        uoff = 14 + ihl
        sport, dport = struct.unpack("!HH", pkt[uoff : uoff + 4])
        if sport != 37020 and dport != 37020:
            continue
        txt = pkt[uoff + 8 :].decode("utf-8", errors="ignore")
        if "<ProbeMatch" not in txt:
            continue
        smac = ":".join(f"{b:02x}" for b in pkt[6:12])
        fields = {}
        for tag in [
            "DeviceDescription",
            "DeviceSN",
            "IPv4Address",
            "IPv4SubnetMask",
            "IPv4Gateway",
            "CommandPort",
            "HttpPort",
            "MAC",
            "Activated",
            "DHCP",
            "SoftwareVersion",
        ]:
            m = re.search(rf"<{tag}>(.*?)</{tag}>", txt)
            if m:
                fields[tag] = m.group(1)
        found[smac] = fields

    for mac, info in sorted(found.items()):
        print(f"Camera MAC={mac}")
        for k, v in info.items():
            print(f"  {k}: {v}")
    if not found:
        print("No Hikvision cameras found.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--iface", default="enP8p1s0")
    p.add_argument("--src-ip", default="10.21.31.50")
    p.add_argument("--timeout", type=float, default=5.0)
    args = p.parse_args()
    discover(args.iface, args.src_ip, args.timeout)
