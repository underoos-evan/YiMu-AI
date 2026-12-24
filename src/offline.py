import subprocess as sp, socket, secrets, requests, time, os, re, json, threading, atexit
from pathlib import Path

EXE = Path("runtime/llama-server.exe").resolve()


def devices():
    out = sp.check_output(
        [str(EXE), "--list-devices"],
        stderr=sp.STDOUT,
        timeout=20,
        creationflags=sp.CREATE_NO_WINDOW,
    ).decode("utf8", "replace")
    return sorted(
        re.findall(r"(Vulkan\d+): ([^\r\n]+)", out),
        key=lambda r: ("NVIDIA" in r[1], "Intel" not in r[1]),
        reverse=True,
    )


class Server:
    def __init__(self, model, log, tick):
        self.p = None
        self.session = requests.Session()
        self.session.trust_env = False
        if not Path(model).is_file():
            raise ValueError("本地模型未安装。请在模型管理页下载或导入 GGUF。")
        dev = devices()
        if not dev:
            raise ValueError("没有可用的 Vulkan 显卡，请检查显卡驱动。未调用云端 API。")
        log("本地显卡 · " + dev[0][1])
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        secret = secrets.token_hex(24)
        self.session.headers["Authorization"] = "Bearer " + secret
        self.logfile = Path("cache") / f"gpu-{port}.log"
        with self.logfile.open("wb") as lf:
            self.p = sp.Popen(
                [
                    str(EXE),
                    "-m",
                    str(Path(model).resolve()),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--api-key",
                    secret,
                    "--device",
                    dev[0][0],
                    "-ngl",
                    "99",
                    "-c",
                    "8192",
                    "-np",
                    "1",
                    "--no-webui",
                    "--no-warmup",
                    "--fit",
                    "off",
                    "--alias",
                    "YiMu",
                    "--verbosity",
                    "4",
                ],
                stdout=lf,
                stderr=lf,
                creationflags=sp.CREATE_NO_WINDOW,
            )
        atexit.register(self.close)
        try:
            for _ in range(400):
                tick()
                if self.p.poll() is not None:
                    raise ValueError("显卡模型加载失败，检查 GGUF、驱动和显存。未切换云端。")
                try:
                    if self.session.get(self.url + "/health", timeout=1).ok:
                        stats = self.logfile.read_text("utf8", "replace")
                        lines = [
                            l
                            for l in stats.splitlines()
                            if re.search(r"offloaded \d+/\d+ layers|Vulkan\d+ model buffer", l)
                        ]
                        if not re.search(
                            r"offloaded [1-9]\d*/\d+ layers|Vulkan\d+ model buffer", stats
                        ):
                            raise ValueError("显卡未成功加载模型，请检查驱动")
                        if lines:
                            log("显卡模型就绪 · " + lines[-1][-70:])
                        return
                except requests.RequestException:
                    pass
                time.sleep(0.25)
            raise TimeoutError("显卡加载超时")
        except BaseException:
            self.close()
            raise

    def chat(self, q):
        try:
            r = self.session.post(
                self.url + "/v1/chat/completions",
                timeout=(5, 300),
                json={
                    "model": "YiMu",
                    "temperature": 0.15,
                    "max_tokens": 2600,
                    "messages": [{"role": "user", "content": q + "\n/no_think"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            if not r.ok:
                raise ValueError("本地模型响应异常 " + str(r.status_code))
            data = r.json()
            return re.sub(
                r"<think>.*?</think>", "", data["choices"][0]["message"]["content"], flags=re.S
            ).strip(), data.get("usage", {}).get("total_tokens", 0)
        except requests.RequestException:
            raise ValueError("本地模型已停止或超时，没有调用外部 API") from None

    def close(self):
        if self.p and self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(5)
            except sp.TimeoutExpired:
                self.p.kill()
        self.session.close()
        atexit.unregister(self.close)
        try:
            self.logfile.unlink(missing_ok=True)
        except OSError:
            pass


def release(p):
    if isinstance(p, dict) and p.get("_server"):
        p.pop("_server").close()


def localchat(p, q):
    if "_server" not in p:
        p["_server"] = Server(p["model"], p.get("_log", print), p.get("_tick", lambda: None))
    return p["_server"].chat(q)
