"""本機靜態伺服器（根目錄＝目前資料夾，請在 js-gpgpu 根目錄執行）加上 POST /save?name=<檔名>：把請求內容寫到 --save-dir（只收英數、底線、點、連字號的檔名）。
只給驗證頁把結果送回本機檔案用，綁 127.0.0.1。"""
import argparse
import http.server
import os
import re
import urllib.parse

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=18956)
ap.add_argument("--save-dir", required=True)
a = ap.parse_args()
os.makedirs(a.save_dir, exist_ok=True)


class H(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        name = urllib.parse.parse_qs(u.query).get("name", [""])[0]
        if u.path != "/save" or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            self.send_error(400, "bad request")
            return
        n = int(self.headers.get("Content-Length", "0"))
        with open(os.path.join(a.save_dir, name), "wb") as f:
            f.write(self.rfile.read(n))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")


http.server.ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
