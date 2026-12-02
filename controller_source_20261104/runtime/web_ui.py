#!/usr/bin/env python3
"""Web 服务器：静态文件 + 电量桥 API。

替换 `python3 -m http.server 8002`，在原有静态页面基础上新增三个 API：
  GET /api/start_bridge   → 幂等拉起 web_bridge（ensure_web_bridge，flock 防多开）
  GET /api/bridge_status  → 查询电量桥是否在运行
  GET /api/battery        → 按需读取一次电量（GDK 只读，不动机器人）

其余路径全部按原 http.server 行为服务 WEB_DIR 下的静态文件，
因此页面、缓存、路由与原来完全一致。
"""
import http.server
import json
import os
import socketserver
import sys
import time

RUNTIME_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(os.path.dirname(RUNTIME_DIR), "web")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8002


def _bridge_pid():
    """返回运行中的 web_bridge pid，未运行返回 None。"""
    sys.path.insert(0, RUNTIME_DIR)
    try:
        import web_bridge
        if web_bridge._bridge_alive():
            with open(web_bridge.PID_FILE) as f:
                return int(f.read().strip())
    except Exception:
        pass
    return None


def _start_bridge():
    """幂等拉起 web_bridge，返回 (ok, result_dict)。"""
    sys.path.insert(0, RUNTIME_DIR)
    import web_bridge
    web_bridge.ensure_web_bridge()
    time.sleep(1.5)
    pid = _bridge_pid()
    if pid:
        return True, {"ok": True, "pid": pid,
                     "message": "web_bridge 已运行 (PID=%d)" % pid}
    return False, {"ok": False,
                   "error": "拉起后仍未检测到进程，请查看 web_bridge.log"}


def _read_battery():
    """按需读一次电量，返回 dict（含 min_soc）或 None。"""
    sys.path.insert(0, RUNTIME_DIR)
    import web_bridge
    p = web_bridge.read_power()
    if p:
        p["min_soc"] = min(p["battery_soc"]) if p.get("battery_soc") else None
        return p
    return None


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/start_bridge":
            try:
                ok, res = _start_bridge()
                self._send_json(res, 200 if ok else 500)
            except Exception as exc:
                self._send_json({"ok": False, "error": repr(exc)}, 500)
            return
        if self.path == "/api/bridge_status":
            pid = _bridge_pid()
            self._send_json({"ok": True, "running": pid is not None, "pid": pid})
            return
        if self.path == "/api/battery":
            try:
                p = _read_battery()
                if p:
                    self._send_json({"ok": True, **p})
                else:
                    self._send_json({"ok": False,
                                     "error": "电量读取失败，请查看 web_bridge.log"}, 500)
            except Exception as exc:
                self._send_json({"ok": False, "error": repr(exc)}, 500)
            return
        return super().do_GET()

    def log_message(self, *args):
        pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    if not os.path.isdir(WEB_DIR):
        print("[web_ui] 静态目录不存在: %s" % WEB_DIR, file=sys.stderr)
        sys.exit(1)
    with Server(("0.0.0.0", PORT), Handler) as httpd:
        print("[web_ui] serving %s on :%d  /api/start_bridge 可用" % (WEB_DIR, PORT))
        httpd.serve_forever()


if __name__ == "__main__":
    main()
