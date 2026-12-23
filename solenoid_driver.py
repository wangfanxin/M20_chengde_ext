#!/usr/bin/env python3
"""Pluggable Electromagnetic Switch (Solenoid Relay) Driver for Fire Extinguisher.

Reserved hardware abstraction supporting:
  - dry_run    : Simulation / bench mode (default until physical switch IP/protocol is provided)
  - tcp_raw    : LAN TCP relay (e.g. SR-201, USR-IO, custom ASCII or HEX payload)
  - udp_raw    : LAN UDP relay (e.g. SR-201 UDP 6723 or custom UDP payload)
  - http_url   : LAN HTTP webhook relay (ESP8266 / ESP32 / Shelly / Tasmota / WebRelay)
  - modbus_tcp : Standard Industrial Modbus TCP relay (Port 502, FC 0x05 Write Single Coil)
"""
import json
import socket
import struct
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional


def _parse_payload(text: str, is_hex: bool) -> bytes:
    raw = (text or "").strip()
    if is_hex:
        cleaned = raw.replace("0x", "").replace("0X", "").replace(",", " ").replace("-", " ")
        return bytes.fromhex("".join(cleaned.split()))
    return raw.encode("utf-8").decode("unicode_escape").encode("latin1")


class SolenoidDriver:
    DEFAULT_CONFIG = {
        "backend": "modbus_tcp",       # dry_run | tcp_raw | udp_raw | http_url | modbus_tcp
        "host": "192.168.1.253",       # ZQWL-IO-1BNRC04 network relay on switch LAN
        "port": 1030,                  # ZQWL Modbus TCP port
        "coil_addr": 0,                # DO1 = coil 0 (DO2=1, DO3=2, DO4=3)
        "unit_id": 1,                  # Modbus slave/unit id
        "on_payload": "11",            # tcp_raw / udp_raw ON command (or hex e.g. "A0 01 01 A2")
        "off_payload": "21",           # tcp_raw / udp_raw OFF command (or hex e.g. "A0 01 00 A1")
        "payload_hex": False,
        "on_url": "http://192.168.1.253/relay/0?turn=on",
        "off_url": "http://192.168.1.253/relay/0?turn=off",
        "pulse_sec": 2.0,              # default firing duration (seconds)
        "timeout_sec": 1.5,
    }

    def __init__(self, config_path: Optional[Path] = None):
        self._lock = threading.RLock()
        self.config_path = Path(config_path) if config_path else None
        self.cfg = dict(self.DEFAULT_CONFIG)
        self.energized = False
        self.trigger_count = 0
        self.last_trigger_ts = 0.0
        self.last_result = "ZQWL-IO-1BNRC04 网络电磁阀就绪 (192.168.1.253:1030 DO1)"
        self.last_error = ""
        self._load()

    def _load(self):
        if self.config_path and self.config_path.is_file():
            try:
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.cfg.update(loaded)
            except Exception:
                pass

    def _save(self):
        if self.config_path:
            try:
                self.config_path.parent.mkdir(parents=True, exist_ok=True)
                self.config_path.write_text(json.dumps(self.cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    def update_config(self, body: dict) -> dict:
        with self._lock:
            if body.get("backend") in ("dry_run", "tcp_raw", "udp_raw", "http_url", "modbus_tcp"):
                self.cfg["backend"] = body["backend"]
            if "host" in body:
                self.cfg["host"] = str(body["host"]).strip()
            if "port" in body:
                self.cfg["port"] = max(1, min(65535, int(body["port"])))
            if "coil_addr" in body:
                self.cfg["coil_addr"] = max(0, min(65535, int(body["coil_addr"])))
            if "unit_id" in body:
                self.cfg["unit_id"] = max(0, min(255, int(body["unit_id"])))
            if "on_payload" in body:
                self.cfg["on_payload"] = str(body["on_payload"])
            if "off_payload" in body:
                self.cfg["off_payload"] = str(body["off_payload"])
            if "payload_hex" in body:
                self.cfg["payload_hex"] = bool(body["payload_hex"])
            if "on_url" in body:
                self.cfg["on_url"] = str(body["on_url"]).strip()
            if "off_url" in body:
                self.cfg["off_url"] = str(body["off_url"]).strip()
            if "pulse_sec" in body:
                self.cfg["pulse_sec"] = max(0.2, min(15.0, float(body["pulse_sec"])))
            self._save()
            return self.status()

    def status(self) -> dict:
        with self._lock:
            return {
                "config": dict(self.cfg),
                "energized": self.energized,
                "trigger_count": self.trigger_count,
                "last_trigger_ts": self.last_trigger_ts,
                "last_result": self.last_result,
                "last_error": self.last_error,
            }

    def set_state(self, on: bool) -> tuple:
        """Turn electromagnetic switch ON or OFF. Returns (ok: bool, message: str)."""
        with self._lock:
            cfg = dict(self.cfg)
        backend = cfg["backend"]
        timeout = float(cfg.get("timeout_sec", 1.5))

        try:
            if backend == "dry_run":
                msg = f"[模拟] 电磁开关已{'吸合激发 (ON)' if on else '断开复位 (OFF)'}"
                with self._lock:
                    self.energized = bool(on)
                    self.last_result = msg
                    self.last_error = ""
                return True, msg

            if backend == "tcp_raw":
                payload = _parse_payload(cfg["on_payload"] if on else cfg["off_payload"], bool(cfg["payload_hex"]))
                with socket.create_connection((cfg["host"], int(cfg["port"])), timeout=timeout) as s:
                    s.sendall(payload)
                msg = f"[TCP {cfg['host']}:{cfg['port']}] 已发送 {'ON' if on else 'OFF'} ({len(payload)}B)"

            elif backend == "udp_raw":
                payload = _parse_payload(cfg["on_payload"] if on else cfg["off_payload"], bool(cfg["payload_hex"]))
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    s.settimeout(timeout)
                    s.sendto(payload, (cfg["host"], int(cfg["port"])))
                finally:
                    s.close()
                msg = f"[UDP {cfg['host']}:{cfg['port']}] 已发送 {'ON' if on else 'OFF'} ({len(payload)}B)"

            elif backend == "http_url":
                url = cfg["on_url"] if on else cfg["off_url"]
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    code = resp.status
                msg = f"[HTTP {code}] {'ON' if on else 'OFF'} -> {url}"

            elif backend == "modbus_tcp":
                # Modbus TCP Function Code 0x05 (Write Single Coil): ON=0xFF00, OFF=0x0000
                tx_id = int(time.time() * 1000) & 0xFFFF
                val = 0xFF00 if on else 0x0000
                pdu = struct.pack(">BHH", 0x05, int(cfg["coil_addr"]), val)
                mbap = struct.pack(">HHHB", tx_id, 0, len(pdu) + 1, int(cfg["unit_id"]))
                with socket.create_connection((cfg["host"], int(cfg["port"])), timeout=timeout) as s:
                    s.sendall(mbap + pdu)
                    _ = s.recv(64)
                msg = f"[ModbusTCP {cfg['host']}:{cfg['port']} coil={cfg['coil_addr']}] {'ON' if on else 'OFF'}"

            else:
                return False, f"未知驱动类型: {backend}"

            with self._lock:
                self.energized = bool(on)
                self.last_result = msg
                self.last_error = ""
            return True, msg

        except Exception as exc:
            err = f"电磁开关控制失败 ({backend}): {exc}"
            with self._lock:
                self.last_error = err
                if not on:
                    self.energized = False
            return False, err

    def trigger_pulse(self, duration_sec: Optional[float] = None, abort_event: Optional[threading.Event] = None) -> tuple:
        """Energize solenoid for duration_sec (interruptible by abort_event), ALWAYS turning OFF afterwards."""
        with self._lock:
            dur = float(duration_sec if duration_sec is not None else self.cfg.get("pulse_sec", 2.0))
            self.trigger_count += 1
            self.last_trigger_ts = time.time()

        ok_on, msg_on = self.set_state(True)
        if not ok_on:
            return False, msg_on

        try:
            t_end = time.monotonic() + max(0.2, dur)
            while time.monotonic() < t_end:
                if abort_event is not None and abort_event.is_set():
                    break
                time.sleep(0.05)
        finally:
            ok_off, msg_off = self.set_state(False)

        if abort_event is not None and abort_event.is_set():
            return False, f"激发已中止并安全断电 ({msg_off})"
        if not ok_off:
            return False, f"已激发但断电异常: {msg_off}"
        return True, f"电磁开关激发完成（持续 {dur:.1f}s）: {msg_on}"
