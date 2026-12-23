#!/usr/bin/env bash
set -e
mkdir -p ~/orin_detect_fire/logs
if ps -eo pid,cmd | grep -q "[t]hermal_web_server.py"; then
  echo "SSH_OK (already running)"
  exit 0
fi
setsid python3 ~/orin_detect_fire/thermal_web_server.py --port 8095 > ~/orin_detect_fire/logs/web_8095.log 2>&1 < /dev/null &
sleep 2
if ps -eo pid,cmd | grep -q "[t]hermal_web_server.py"; then
  echo "SSH_OK (started)"
else
  echo "SSH_FAIL"
  tail -n 20 ~/orin_detect_fire/logs/web_8095.log 2>/dev/null || true
  exit 1
fi
