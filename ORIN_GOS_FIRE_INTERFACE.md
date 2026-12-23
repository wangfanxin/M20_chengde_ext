# Orin ↔ GOS 远距离火源位姿发布与灭火返航接口协议 (`m20_orin_fire_pose/v2`)

> 本文档已与 GOS 导航侧（[M20 Pro Robot Simulation Deployment](conversation://07728c28-69ca-4dfb-bee1-fb015ff5579d)）逐字段确认并对齐，镜像存于 `D:\orin_detect_fire\ORIN_GOS_FIRE_INTERFACE.md` 与 `D:\M20pro_fire_ext\ORIN_GOS_FIRE_INTERFACE.md`。

## 1. 坐标系与「带朝向的火源位置」
- **Orin 输出坐标系**：ROS REP-103 `base_link`（`+X` 前，`+Y` 左，`+Z` 上），由双目测距中点 `(X_cam右, Y_cam下, Z_cam前)` 加装偏置 `[0.18, 0.0, 0.25] m` 转换得到：
  - `fire_base`: `{x, y, z, yaw, yaw_rad, yaw_deg, quat_xyzw}`，其中 `yaw = atan2(y, x)`（面向火源的航向角）
  - `standoff_base`: 火源跟前 `standoff_m = 1.2 m` 停靠位姿 `{x, y, z: 0.0, yaw, yaw_rad, yaw_deg, quat_xyzw}`（正对火源）
- **GOS `world` 系变换**：基于实时 `/lio/odom` 变换到 `world` 系（`fire_world`, `standoff_world`）。

## 2. Orin → GOS 推送通道（全部自动并行触发）
1. **UDP JSON → `10.21.31.104:9100`**：5 Hz 实时推送 `schema: "m20_orin_fire_pose/v2"`（含 `event: "fire_detected"` / `"extinguish_done"`）。
2. **HTTP POST → `http://10.21.31.104:8088/api/fire/alert`**（3 帧连续确认或手动点击「发送当前火源给 GOS」时推送）；**`http://10.21.31.104:8088/api/fire/extinguish_done`**（点击「灭火完成 · 通知 GOS」时推送）。
3. **ROS 2 话题（由 GOS `m20_aim_bridge.py` `:9110` 实时发布，`TRANSIENT_LOCAL` + `RELIABLE`）**：
   - `/m20/fire_alert`（`std_msgs/msg/String`，含 `fire_base`, `standoff_base`, `fire_world`, `standoff_world`）
   - `/m20/fire_target_pose`（`geometry_msgs/msg/PoseStamped`, `frame_id="world"`）
   - `/m20/fire_standoff_pose`（`geometry_msgs/msg/PoseStamped`, `frame_id="world"`）
   - `/m20/fire_extinguish_done`（`std_msgs/msg/Bool`）
   - `/m20/fire_aim_active`（`std_msgs/msg/Bool`，已有底盘让权握手）

## 3. GOS → Orin 到达通知与状态查询
- **到达通知 Webhook**：GOS 抵近 `1.2 m` 后向 **`POST http://10.21.31.50:8095/api/fire/gos_arrived`** 发送 `schema: "m20_gos_fire_status/v1"`（`event: "arrived_standoff"`, `state: "ARRIVED_FIRE"`, `robot_pose`, `fire_world`, `standoff_world`）。
- **Orin 主动拉取**：Orin 定时轮询 `GET http://10.21.31.104:8088/api/fire/status` 显示 GOS 任务状态；GOS 也可随时 `GET http://10.21.31.50:8095/api/fire/target` 读取最新火源位姿。
- **灭火后返航**：GOS 收到 `extinguish_done` 后进入 `EXTINGUISHED_WAIT_RETURN`，等待操作员在 `:8090` / `:8088` 点击返航按钮后再执行「屁股变头 + `WP4 → WP1` 返航」。
