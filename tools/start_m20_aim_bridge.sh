#!/usr/bin/env bash
set -e
if docker exec scan_planner_m20pro pgrep -f m20_aim_bridge.py >/dev/null 2>&1; then
  echo "GOS_AIM_OK (already running)"
  exit 0
fi
docker exec -d scan_planner_m20pro bash -lc '
  source /opt/ros/humble/setup.bash
  source /ws/SCAN-Planner-Ros2/install/setup.bash
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  mkdir -p /ws/data/logs
  exec python3 /ws/SCAN-Planner-Ros2/scripts/m20_aim_bridge.py --port 9110 > /ws/data/logs/m20_aim_bridge.log 2>&1
'
sleep 2
if docker exec scan_planner_m20pro pgrep -f m20_aim_bridge.py >/dev/null 2>&1; then
  echo "GOS_AIM_OK (started)"
else
  echo "GOS_AIM_FAIL"
  docker exec scan_planner_m20pro tail -n 20 /ws/data/logs/m20_aim_bridge.log 2>/dev/null || true
  exit 1
fi
