# AGI1 单向 VR 接管试验

目录 /home/minth/xichong_agi1_model_1030_faststart_test/Dagger。原 app 程序不修改，共用原只读训练权重和 Python 环境。
本次已核实有线10.42.1.101返回AGI1 AID G2A0104C300331、GDK3.3.8。严禁取消机器人ID校验。不同现场机器人可能共用此IP，每次启动必须重新确认。

## 行为
策略执行时，仲裁 /arbitrator/action_src 的 TAKEOVER=1 或 BACKWARD=2 锁定本次会话，停止继续提交动作；VR结束后不会自动恢复策略。机器人端父监控与spawn子发送进程共用锁和停止事件，旧预测/队列不能绕过发布检查。已进入原生SDK调用或已提交控制器的轨迹不能被Python撤回，底层VR仲裁必须实际抢占成功。因此这是待运动验收的试验代码。
不在接管后发送保持指令或自动切模式。原有真实碰撞保护与独立停止通道保留；真实碰撞/急停仍会停止人工操作，不为了接管绕过保护。
仲裁反馈缺失或过期则拒绝启动/后续发布。有效反馈默认2秒内，初次最多等5秒。

## 隔离与运行
MQTT主题 /wxf/agi1/xichong-dagger/request、status、availability，runtime_variant=dagger_agi1_20261201。
机器人部署根 /data/wxf/vla_runtime/dagger_agi1/bridges/groot_n17_xichong_agi1。
4090端口15567/19179/19279，仍保留原版worker互斥锁，不能与原版同时控制机器人。
不使用生产PLC总控，不向原生产主题发送请求。原程序的 task_id / robot / robot_id / scene / inference_profile / model_actions_per_window / control_samples_per_action 等校验保留，试验请求必须匹配当前availability并带新的runtime_variant。

静态检查（不加载模型、不连机器人）：
cd /home/minth/xichong_agi1_model_1030_faststart_test/Dagger
bash run_dagger_worker.sh --check-only

现场确认后试验启动：
bash run_dagger_worker.sh --enable-vr-takeover-test

启动worker并非启动运动：按隔离主题依次发送本版本PREPARE、等PREPARED、再START，任务ID一致。完整示例见 request_templates.json，正式发送前先暂停自动工艺总控、确认无其他控制任务、验证采集软件仅录制不复位，现场急停可用。
VR应先连接并对齐但不使能；策略安全低速执行时，按正常VR接管操作使能。无需先手动CANCEL。TAKEOVER触发后人工纠正到结束。本版本不实现“交回policy继续”。

为防止延迟START或PLC重启动作，每轮成功/失败/取消后均写 mqtt_tasks/dagger_session_latched.json，拒绝下一任务并报告DAGGER_LOCKED。必须先停止试验worker、确认机器人控制权与现场状态，再由操作员归档此标记并重启，不能仅重发START。不得在worker运行时删除标记。

## 记录和验证边界
事件文件位于机器人 /tmp/agi1_dagger_events_<PID>.jsonl，包含任务ID、来源状态、原始消息时间戳、机器人monotonic/wall时钟。执行result.json中保留dagger_fenced/reason/events_path字段。
事件不是训练数据。现有采集软件需全程记录三路视频、状态、指令、VR与来源状态，再对齐时钟导出人工纠正片段。本程序不自动启动采集软件，不声称已保存视频。
离线测试与只读订阅不等于实机抢占通过；接管延迟、姿态跳变、夹爪接管和控制器残余轨迹须现场验证。

## 本次检查结果（2026-12-01）
静态启动检查与shell语法检查通过。接管门控、跨进程锁、worker互斥、执行流与预测新鲜度等37项离线测试通过，其中新增接管测试14项。
另一个历史测试集test_mqtt_task_prepare的12项测试有6项不通过；在未修改的原app中复核也是同样6项不通过，涉及过时源码字符串断言、旧地址/部署目录测试夹具。未为使测试通过而修改原程序或历史断言，不将该测试集报告为通过。
在AGI1仅订阅仲裁状态10秒，收到989条消息，最大接收间隔约16.4毫秒，状态为IDLE；未发送运动指令。GDK初始化期间出现配置服务超时提示，随后订阅成功；不能据此认定全部GDK服务或运动接口正常。
尚未运行带运动的PREPARE/START、VR抢占及采集联动验收。
