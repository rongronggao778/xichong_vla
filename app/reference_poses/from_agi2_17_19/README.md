# 铣冲初始复位姿态历史归档

从 10.20.17.19 的 /home/agi/vla_ct/bridges/copy_pose_20260916/ 读取 target_agi1.json、reset_result_20260917_02.json、reset_20260917.py，未执行任何机器人脚本。

本地 agi2_mirror_reset_20260917_1145/plan.json 明确说明返回 previously verified initial pose，其 training_start 与 target_agi1.json 的 right 完全相同。这是推理前的初始位姿记录，不是仅凭文件名选择的通用 pose_initial.json，也不是直接使用放料后的模型返回终点。

归档同时保留更早的 20260916 training_start 方案，坐标与此记录不同，不能混用。

汇总见 xichong_initial_pose_reference.json：包括 22 个关节角（腰 5、头 3、左右臂各 7）、左右末端、夹爪记录和 AGI2 实测复位结果。

注意历史 target_agi1 原机器人身份是 G2A0104C300179；当前 10.20.17.77 是 G2A0104C300331，名字同叫 AGI1 不代表同一实机。本次仅保存参考，不改变当前推理配置，不授权或下发新机动作。源脚本供追溯，不是新 AGI1 可直接执行的复位脚本。
