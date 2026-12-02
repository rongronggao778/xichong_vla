# AGI1 铣冲 model_1030

本目录是独立新版，实际模型为 `/home/huang/grr/g2_datasets/xichong_1017/model_1030`（交付选中 step 21000）。父目录旧推理脚本和机器人端 1017 总控保持原样。

## 本次模型适配

- 使用交付 processor 和 statistics：三路 RGB（head_color、hand_left、hand_right），16 维双臂状态，14 维输出，中文任务指令。
- 保持右臂执行、左臂静止；左臂的真实位姿、夹爪和相机只作输入，不发送左臂动作。
- 动作仍按 10 Hz 相邻帧的基坐标 dXYZ/rotvec 还原右臂目标，夹爪输出保持绝对角度；H4×2、初始位姿、完成逻辑及其他现有控制参数保持不变。没有增加人工确认。
- 新版观察桥采集三路相机并传输双臂状态；旧的两路传输解码保留兼容性。
- 修复原目录改名后留下的 3 个 `model_1017` 绝对链接，均改为本目录相对链接。
- Worker 配置、预热、推理入口、策略身份均使用 model_1030；身份还覆盖交付动作契约与任务文本。
- 本机 FlashAttention 在三路 480px 输入时出现非有限预测及 CUDA illegal instruction；仅新版临时运行配置选用 SDPA，不改交付权重、processor、statistics，也不改共享 GR00T 代码或环境。

## 启动

由现场在终端启动 Worker：

```bash
cd /home/huang/grr/Isaac-GR00T/agibot/robot/xichong_agi1/model_1030
bash run_agi1_xichong_mqtt_worker.sh
```

等待该 Worker 的 model_1030 READY 后，在机器人端运行新增的总控：

```bash
python3 /data/wxf/wxf0721/test/pick_place_vla_model_1030.py
```

新总控使用 `runtime/xichong_inference_1030.py` 及 `runtime/xichong_model_1030.json`，与新版 Worker 核对相同路径与指纹；1017 总控仍固定旧模型，不能用来启动本版。

## 无动作检查

```bash
runtime/.venv/bin/python run_agi1_inference_h4x2.py --dry-run
runtime/.venv/bin/python agi1_xichong_mqtt_worker.py --check-only
runtime/.venv/bin/python -m unittest -v test_model_1030
```

`verify_model_1030_offline.py` 只连接本机指定策略端口，用三路录制图像和原始 16 维状态验证预测及解码，不连接机器人或 MQTT。部署记录和离线验证见 `model_1030_update_receipt.json` 及其指向的验证目录；历史 `validation/` 是 1017 的旧记录，不代表本版验证。离线预测通过不等于已经验证实机放置效果。
