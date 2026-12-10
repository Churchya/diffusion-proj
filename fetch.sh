#!/usr/bin/env bash
# 进入 /root/autodl-tmp/clh/code/osor
# 运行：bash fetch.sh model 或 bash fetch.sh corne
# 下载公开基准与预训练权重，核对大小后将临时文件发布到 assets。

set -euo pipefail
cd /root/autodl-tmp/clh/code/osor
# 下载清单的类别，用于选择模型文件或评测数据。
bundle="$1"
# 并行的独立文件数量。
workers=8

xargs -P "$workers" -n 3 bash -c '
    set -e
    # manifest 三列依次为下载地址、目标路径和预期字节数。
    url="$1"
    dest="$2"
    size="$3"
    # 下载在目标文件旁边断点续传。
    folder="$(dirname "$dest")"
    name="$(basename "$dest")"
    partial="$dest.part"
    mkdir -p "$folder"
    test ! -e "$dest" || exec test "$(stat -c %s "$dest")" = "$size"
    if test "$size" -gt 100000000; then
        aria2c --console-log-level=warn --summary-interval=0 \
            --max-tries=8 --retry-wait=3 --timeout=60 \
            --continue=true --allow-overwrite=false --auto-file-renaming=false \
            --max-connection-per-server=8 --split=8 --min-split-size=8M \
            --file-allocation=none --dir="$folder" --out="$name.part" "$url"
    else
        curl -fsSL --retry 4 --connect-timeout 12 --max-time 120 "$url" -o "$partial"
    fi
    test "$(stat -c %s "$partial")" = "$size"
    mv -n "$partial" "$dest"
' fetch < "assets/$bundle.tsv"
