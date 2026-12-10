#!/usr/bin/env python3
# 进入 /root/autodl-tmp/clh/code/osor
# 运行：.conda/bin/python fetch-objectclear.py
# 用多个可恢复的 HTTP 分段下载 ObjectClear 的 UNet 权重。

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
import re
import subprocess
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "assets/objectclear/unet/diffusion_pytorch_model.fp16.safetensors"
STAGING = WEIGHTS.with_suffix(".curl-ranges")
MARKERS = WEIGHTS.parent / "curl-segments"
BYTES = 5135178536
CHUNK = 8 * 1024 * 1024
MODEL_PATH = "jixin0101/ObjectClear/resolve/c73af80888dbd519819d0a521b5c8d0f3cda6859/unet/diffusion_pytorch_model.fp16.safetensors"
ROUTES = (("hf-mirror.com", True), ("hf-mirror.com", False), ("huggingface.co", False))


def get_part(index, fd):
    marker = MARKERS / str(index)
    if marker.is_file():
        return index
    start = index * CHUNK
    end = min(start + CHUNK, BYTES) - 1
    expected = f"bytes {start}-{end}/{BYTES}"
    for retry in range(12):
        if WEIGHTS.is_file():
            return index
        host, direct = ROUTES[(index + retry) % len(ROUTES)]
        direct_options = ["--noproxy", "*"] if direct else []
        url = f"https://{host}/{MODEL_PATH}?download=true"
        try:
            result = subprocess.run(
                ["curl", *direct_options, "-fsSL", "--connect-timeout", "15", "--max-time", "75",
                 "--max-filesize", str(end - start + 1), "--range", f"{start}-{end}",
                 "--dump-header", "/dev/stderr", url],
                check=True, capture_output=True, timeout=82,
            )
            received = re.findall(rb"(?im)^content-range:\s*([^\r\n]+)", result.stderr)
            if not received or received[-1].decode().strip() != expected:
                raise ValueError("响应范围不匹配")
            if len(result.stdout) != end - start + 1:
                raise ValueError("分段长度不匹配")
            if os.pwrite(fd, result.stdout, start) != len(result.stdout):
                raise OSError("没有完整写入分段")
            marker.touch()
            return index
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"分段 {index} 从 {host} 失败，第 {retry + 1} 次（{type(exc).__name__}）", flush=True)
            time.sleep(min(2 * retry + 1, 10))
    raise RuntimeError(f"无法完成分段 {index}。可再次运行以恢复进度。")


def main():
    if WEIGHTS.is_file():
        assert WEIGHTS.stat().st_size == BYTES
        return
    MARKERS.mkdir(exist_ok=True)
    fd = os.open(STAGING, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        os.ftruncate(fd, BYTES)
        total = math.ceil(BYTES / CHUNK)
        with ThreadPoolExecutor(max_workers=36) as pool:
            pending = [pool.submit(get_part, idx, fd) for idx in range(total)]
            for count, future in enumerate(as_completed(pending), start=1):
                future.result()
                if count % 4 == 0 or count == total:
                    print(f"已就绪 {count}/{total} 个分段", flush=True)
        os.fsync(fd)
    finally:
        os.close(fd)
    if not WEIGHTS.is_file():
        if any(not (MARKERS / str(index)).is_file() for index in range(total)):
            raise RuntimeError("部分分段缺失")
        WEIGHTS.hardlink_to(STAGING)
    print("ObjectClear UNet 就绪。", flush=True)


if __name__ == "__main__":
    main()
