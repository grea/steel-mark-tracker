# 3 摄像头跨镜跟踪与方向判断原型（PoC）

面向 **Windows / Ubuntu 纯 CPU 环境** 的 3 路 RTSP 摄像头多目标跨镜跟踪原型，默认覆盖 **15 米（可配置）** 移动距离，使用**小推车/滑板承载多台外观完全相同的笔记本电脑**验证以下核心能力：

- **无外观 Re-ID 的跨镜头 ID 续接**：通过载体共面 4 点单应性标定将 3 路画面映射至统一物理轨道坐标（`0.0m ~ 15.0m`），在重叠区自动去重融合 + 卡尔曼滤波与匈牙利全局匹配。
- **抗抖动方向判别与折返检出**：基于速度 + 滑动窗位移迟滞状态机，输出 `FORWARD` / `REVERSE` / `STOPPED` 与 `DIRECTION_REVERSAL` 事件。
- **同质目标换位冲突守卫**：遇到近距遮挡导致物理不可分辨的疑似互换时，主动触发 `AMBIGUOUS_SWAP_RISK` 告警，不静默串号。
- **3 路同步录像 + 离线回放与定量评测**：一键同步录制 3 路原始无标注 `.mp4` 与统一时间戳索引 `frames_index.csv`，支持事后在 Web 端回放调参，或用命令行导出 HTML 评测报告及四合一演示视频 `annotated_overview.mp4`。

---

## 一、快速上手（先跑通 3 路内置仿真）

将整个 `poc_multicam_tracker/` 目录拷贝到任意 **Windows** 或 **Ubuntu** 主机（Python 3.10~3.12，无需 GPU）：

- **Windows**：双击或命令行运行
  ```bat
  start_windows.bat
  ```
- **Ubuntu / macOS**：
  ```bash
  chmod +x start_ubuntu.sh
  ./start_ubuntu.sh
  ```

启动后浏览器打开 `http://<主机IP>:8080`，即可看到 3 路仿真画面、15m 全局小地图、实时事件流，并可测试 **开始同步录像 → 停止录像 → 离线回放** 全流程。

- **重轨 U 型生产线仿真（`P1_heavy_rail_u_line`）**：保留原有笔记本 PoC 场景（`S1~S7`），在 Web 控制台「仿真场景」下拉框可直接切换至 `P1_heavy_rail_u_line`，或直接启动：
  ```bash
  ./start_ubuntu.sh config/heavy_rail_u_production_sim.yaml
  ```
  该场景模拟 `420m × 255m` U 型重轨产线（每根钢轨 `100m × 10cm`、冷床缓冲区宽 `200m`、初始 `10` 根钢轨分布于热轧入床 → 步进链式冷床横向降温 → 端部方钢翻转 90° 回走 → 矫直/表检/探伤/冲孔 → 1/2 号线精整全流程）。

---

## 二、接入现场 3 路 RTSP 网络摄像头（纯 CPU）

### 1. 导出轻量级 ONNX 模型（一次性）
在有网的机器上导出 `yolo11n.onnx`（默认识别 COCO `laptop` 类别）并放到 `models/yolo11n.onnx`：
```bash
pip install ultralytics --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/export_onnx.py --model yolo11n.pt --imgsz 480 --output models/yolo11n.onnx
```
> 导出后的 `models/yolo11n.onnx`（约 10MB）可直接拷贝到无网现场主机，运行期仅需 `onnxruntime` 纯 CPU 推理，无需安装 PyTorch。

### 2. 配置 3 路 RTSP 子码流地址
编辑 `config/track_15m_3cam.yaml`，将 `cam_1` / `cam_2` / `cam_3` 的 `source` 替换为现场 RTSP **子码流**（纯 CPU 推荐 `640×360` ~ `1280×720`、`10~15 FPS`）：
- 海康威视子码流示例：`rtsp://admin:密码@192.168.1.101:554/Streaming/Channels/102`
- 大华子码流示例：`rtsp://admin:密码@192.168.1.101:554/cam/realmonitor?channel=1&subtype=1`

按场地实际长度修改 `scene.track_length_m`（如 `15.0`、`12.0`、`20.0`），确保相邻相机间留出 **1.2~1.5m 重叠区**。

### 3. 启动现场 RTSP 服务
```bash
# 侧拍视角（默认）
./start_ubuntu.sh config/track_15m_3cam.yaml

# 纵拍走廊视角（推荐用于沿通道迎面透视、带侧墙玻璃幕墙的走廊机位：自动开启紧裁剪 ROI、多边形屏蔽玻璃倒影及近距高权重融合）
./start_ubuntu.sh config/track_15m_3cam_corridor.yaml

# Windows
start_windows.bat config\track_15m_3cam_corridor.yaml
```

### 4. 5 分钟「小车共面 4 点标定」（消除斜拍高度视差）
1. 在地面沿 15m 通道贴好刻度胶带（如 `0m, 4.5m, 6m, 9m, 10.5m, 15m`）。
2. 把**放着笔记本的小推车/滑板**依次推到 `cam_1` 视野内的 4 个已知刻度角点（例如 `(0, 0), (6, 0), (6, 1), (0, 1)`）。
3. 在浏览器点击 `cam_1` 右上角 **「4 点共面标定」**，依次在画面上点击**笔记本底座中心**，输入对应 `(s, y)` 米数后点「保存标定并热生效」。
4. 同理完成 `cam_2`、`cam_3`。推车穿过重叠区时，观察顶部栏 **「重叠区拼接误差」** 稳定在 `< 15 cm` 即标定合格。

---

## 三、同步录像与事后离线评测

1. 在 Web 控制台输入标签（如 `run02_3laptops_forward`），点击 **「开始3路同步录像」**，完成测试后点击 **「停止录像」**，数据自动保存于 `recordings/<时间>_<标签>/`。
2. （可选）在录像目录下新建 `gt_manifest.yaml` 记录客观真值，用于自动判分：
   ```yaml
   description: "3台同款笔记本 0m->15m 依次通过"
   expected_id_switches: 0
   expected_reversals: 0
   expect_conflict_alert: false
   ```
3. 运行离线评测与标注回顾视频导出：
   ```bash
   python scripts/evaluate_session.py --session recordings/<session_id> --export-video
   ```
   将在该会话目录下生成 `eval_report.html`、`replay_tracks.csv`、`replay_events.jsonl` 与四合一演示视频 `annotated_overview.mp4`。

---

## 四、自动化 7 场景仿真基准与单元测试

```bash
pytest -v tests/
python scripts/evaluate_session.py --sim-all --config config/track_15m_3cam_sim.yaml --output reports/sim_benchmark.html
# 验证任意可配置轨道距离（例如 10m / 25m）
python scripts/evaluate_session.py --sim-all --track-length 25.0 --output reports/sim_benchmark_25m.html
```

---

## 五、现场目标极轻量微调（自动抽帧 → 本地标注 → 微调并导出 ONNX）

针对通用 COCO 权重难以识别的目标形态（例如**合盖平放的笔记本**、特殊料架或真实重轨），项目内置了零外部标注工具依赖的一站式微调流程（40~60 帧即可在几分钟内完成微调）：

1. **自动抽帧**（自动跳过静止重复帧，支持直接读取录像目录或任意 `.mp4`）：
   ```bash
   .venv/bin/python scripts/extract_frames.py --input recordings/<session_id> --output datasets/closed_laptop --target-frames 60
   ```
2. **启动本地 Web 标注台**（打开 `http://127.0.0.1:8090`，支持左键框选、拖框平移、`C` 键复制上一帧框、`X` 键标为空背景负样本，标完点击右上角「划分 Train/Val」）：
   ```bash
   .venv/bin/python scripts/annotate_dataset.py --dataset datasets/closed_laptop --port 8090
   ```
3. **一键微调训练并导出纯 CPU ONNX**（macOS 自动启用 Apple Silicon `mps` 加速，首次训练前安装 `ultralytics`）：
   ```bash
   .venv/bin/python -m pip install ultralytics onnx onnxslim
   .venv/bin/python scripts/train_finetune.py --dataset datasets/closed_laptop --epochs 60 --imgsz 480 --apply-config config/track_15m_3cam_corridor.yaml
   ```
   训练完成后自动导出 `models/closed_laptop_yolo11n.onnx` 并回写配置，直接重启跟踪服务即可生效。
