import requests, hashlib, concurrent.futures as cf, time, os, threading, shutil
from pathlib import Path

GG = {
    "4B": ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
    "8B": ("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf"),
    "14B": ("Qwen/Qwen3-14B-GGUF", "Qwen3-14B-Q4_K_M.gguf"),
}
ASR = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "medium": "Systran/faster-whisper-medium",
}


def download(repo, name, path, log, stop, expected=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not expected:
        data = requests.get("https://huggingface.co/api/models/" + repo + "/tree/main", timeout=30)
        data.raise_for_status()
        meta = next(i for i in data.json() if i["path"].lower() == name.lower())
        expected = meta["size"], meta.get("lfs", {}).get("oid", meta["oid"])
        name = meta["path"]
    size, digest = expected

    def valid(p):
        if not p.exists() or p.stat().st_size != size:
            return False
        h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(("blob %d\0" % size).encode())
        with p.open("rb") as f:
            while buf := f.read(2**20):
                h.update(buf)
        return h.hexdigest() == digest

    if valid(path):
        return
    url = "https://huggingface.co/" + repo + "/resolve/main/" + name
    block = 8 * 1024 * 1024
    parts = range(0, size, block)
    tmp = path.parent / (path.name + ".parts")
    tmp.mkdir(exist_ok=True)
    total = [0]
    lock = threading.Lock()
    start = time.time()
    cached = [0]

    def get(i):
        n = min(block, size - i)
        p = tmp / str(i)
        if p.exists() and p.stat().st_size == n:
            cached[0] += n
        else:
            for a in range(5):
                if stop():
                    raise InterruptedError("已暂停，重新下载可续传")
                try:
                    with requests.get(
                        url,
                        headers={"Range": f"bytes={i}-{i + n - 1}", "Accept-Encoding": "identity"},
                        timeout=(10, 60),
                        stream=True,
                    ) as r:
                        if not (
                            r.status_code == 206
                            and r.headers.get("Content-Range", "").startswith(f"bytes {i}-")
                            or r.status_code == 200
                            and size == n
                        ):
                            raise ValueError("下载响应异常 " + str(r.status_code))
                        b = r.content
                        if len(b) != n:
                            raise ValueError("分段大小不匹配")
                        p.write_bytes(b)
                    break
                except Exception as e:
                    if a == 4:
                        raise ValueError("下载失败，请检查网络后续传 " + type(e).__name__) from None
                    time.sleep(1 + a)
        with lock:
            total[0] += n
            log(
                "%s  %.1f%%  %.1f MB/s"
                % (
                    name,
                    100 * total[0] / size,
                    (total[0] - cached[0]) / 1e6 / max(0.1, time.time() - start),
                )
            )

    with cf.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(get, parts))
    t = tmp / "model.tmp"
    with t.open("wb") as f:
        for i in parts:
            f.write((tmp / str(i)).read_bytes())
    if not valid(t):
        raise ValueError("校验失败，请清理对应 .parts 目录重试")
    t.replace(path)
    for i in parts:
        (tmp / str(i)).unlink()
    tmp.rmdir()


def install(k, log=print, stop=lambda: False, base="local"):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    if k in GG:
        download(
            *GG[k],
            base / ("Qwen" + k + ".gguf"),
            log,
            stop,
            (2497281120, "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597")
            if k == "4B"
            else None,
        )
    else:
        for f in ["config.json", "tokenizer.json", "vocabulary.txt", "model.bin"]:
            download(ASR[k], f, base / k / f, log, stop)


if __name__ == "__main__":
    install("4B")
