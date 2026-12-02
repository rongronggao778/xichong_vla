"""头部和右腕彩色相机拍照（Minth MQTT save_photo）。"""

import argparse
import json
import os
import time
import uuid

IMAGE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images")
HEAD_COLOR_CAMERA = "kHeadColor"
HAND_RIGHT_COLOR_CAMERA = "kHandRightColor"


def _capture_color(camera_name, G2=None, timeout=10.0, ack_timeout=15.0,
                   poll_interval=0.1, settle_time=0.2):
    """拍摄指定彩色相机，严格返回本次产生且匹配相机名的新 JPG。

    G2 为 None 时在函数内部创建并关闭 Minth.G2；传入现有 G2 时复用连接，
    且不会关闭调用方持有的对象。
    """
    own_g2 = G2 is None
    if own_g2:
        try:
            from minth import Minth
        except ImportError as exc:
            raise RuntimeError(
                "未找到 minth，无法创建 G2；请在机器人运行环境中执行，"
                "或向拍照函数传入已有 G2") from exc
        G2 = Minth.G2()

    try:
        if settle_time > 0:
            time.sleep(settle_time)

        before = (set(os.listdir(IMAGE_DIR))
                  if os.path.exists(IMAGE_DIR) else set())
        request_id = uuid.uuid4().hex
        G2._pending_cmd = "save_photo"
        G2._motion_request_id = request_id
        G2._done_success = True
        G2._done_error = ""
        G2._done_event.clear()
        payload = {
            "command": "save_photo",
            "cameras": [camera_name],
            "request_id": request_id,
        }
        G2._client.publish(
            "/humanoid/camera/control",
            json.dumps(payload, ensure_ascii=False),
            qos=2,
        )
        print(f"[拍照] 已发送 save_photo ({camera_name})")

        if not G2._done_event.wait(timeout=ack_timeout):
            print(f"[拍照] MQTT 回执超时 ({ack_timeout}s)")
            return None
        if not G2._done_success:
            print(f"[拍照] 保存失败: {G2._done_error or '服务端拒绝'}")
            return None

        deadline = time.time() + timeout
        while time.time() < deadline:
            after = (set(os.listdir(IMAGE_DIR))
                     if os.path.exists(IMAGE_DIR) else set())
            new_files = [
                filename for filename in after - before
                if filename.lower().endswith(".jpg")
                and camera_name in filename
            ]
            if new_files:
                return os.path.join(IMAGE_DIR, sorted(new_files)[-1])
            time.sleep(poll_interval)

        print(f"[拍照] 超时 {timeout}s 未检测到 {camera_name} 新图片, "
              "拒绝返回旧照片")
        return None
    finally:
        if G2 is not None:
            G2._pending_cmd = None
            G2._motion_request_id = None
        if own_g2 and G2 is not None:
            G2.close()


def capture_head_color(G2=None, timeout=10.0, poll_interval=0.1,
                       settle_time=0.2, ack_timeout=15.0):
    """拍摄头部彩色相机 kHeadColor。"""
    return _capture_color(
        HEAD_COLOR_CAMERA,
        G2=G2,
        timeout=timeout,
        ack_timeout=ack_timeout,
        poll_interval=poll_interval,
        settle_time=settle_time,
    )


def capture_hand_right_color(G2=None, timeout=10.0, poll_interval=0.1,
                             settle_time=0.3, ack_timeout=15.0):
    """拍摄右腕彩色相机 kHandRightColor。"""
    return _capture_color(
        HAND_RIGHT_COLOR_CAMERA,
        G2=G2,
        timeout=timeout,
        ack_timeout=ack_timeout,
        poll_interval=poll_interval,
        settle_time=settle_time,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="拍摄机器人彩色相机")
    parser.add_argument(
        "--camera", choices=("head", "hand_right"), default="head")
    args = parser.parse_args(argv)
    capture = (capture_head_color if args.camera == "head"
               else capture_hand_right_color)
    try:
        image_path = capture()
    except RuntimeError as exc:
        print(f"[拍照] {exc}")
        return 1
    if image_path is None:
        print("拍照失败")
        return 1
    print(f"[拍照] 图片: {image_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
