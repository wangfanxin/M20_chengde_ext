set -e
docker exec scan_planner_m20pro bash -c 'source /opt/ros/humble/setup.bash && cd /ws/SCAN-Planner-Ros2 && colcon build --packages-select drdds --symlink-install && source /ws/SCAN-Planner-Ros2/install/setup.bash && python3 -c "from drdds.msg import Steer; print(Steer())"'
docker exec -d scan_planner_m20pro bash -c 'source /opt/ros/humble/setup.bash && source /ws/SCAN-Planner-Ros2/install/setup.bash && export RMW_IMPLEMENTATION=rmw_fastrtps_cpp && pkill -f m20_aim_bridge.py 2>/dev/null || true; sleep 0.5; mkdir -p /ws/data/logs && exec python3 /ws/m20_aim_bridge.py --port 9110 > /ws/data/logs/m20_aim_bridge.log 2>&1'
sleep 2
docker exec scan_planner_m20pro bash -c 'ps -ef | grep "[m]20_aim_bridge" && tail -n 10 /ws/data/logs/m20_aim_bridge.log'