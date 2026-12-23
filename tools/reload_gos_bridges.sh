#!/usr/bin/env bash
set -e
docker exec scan_planner_m20pro pkill -f m20_aim_bridge.py 2>/dev/null || true
sleep 0.5
bash /var/opt/robot/data/fyp_nav_ws/start_m20_aim_bridge.sh

# Hot-reload twist_to_nav_cmd_bridge.py if currently running (keep exact launch params-file!)
docker exec scan_planner_m20pro python3 -c '
import os, subprocess, time, signal
pids = []
for p in os.listdir("/proc"):
    if not p.isdigit(): continue
    try:
        cmd = open(f"/proc/{p}/cmdline", "rb").read().decode("utf-8", "ignore").split("\0")
        cmd = [c for c in cmd if c]
        if any("twist_to_nav_cmd_bridge.py" in c for c in cmd):
            pids.append((int(p), cmd))
    except Exception:
        pass
if not pids:
    print("TWIST_BRIDGE_NOT_RUNNING")
else:
    pid, cmd = pids[0]
    print("RELOADING_TWIST_BRIDGE_PID:", pid)
    os.kill(pid, signal.SIGTERM)
    time.sleep(1.0)
    env = os.environ.copy()
    env["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    shell_cmd = "source /opt/ros/humble/setup.bash && source /ws/SCAN-Planner-Ros2/install/setup.bash && export RMW_IMPLEMENTATION=rmw_fastrtps_cpp && exec " + " ".join(cmd)
    with open("/ws/data/logs/twist_bridge_reload.log", "wb") as lf:
        subprocess.Popen(["bash", "-lc", shell_cmd], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(1.5)
    print("TWIST_BRIDGE_RELOADED_OK")
'