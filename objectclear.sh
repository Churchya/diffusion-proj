#!/usr/bin/env bash
# 进入 /root/autodl-tmp/clh/code/osor
# 运行：bash objectclear.sh runs/objectclear-当前时间 runs/full-20261209-225331
# 等权重和一张 GPU 就绪，先跑 8 张试验，再跑三种 mask 的完整对照。

set -euo pipefail
cd /root/autodl-tmp/clh/code/osor
# 输出目录必须由调用者选择新的路径。
output="$1"
# 之前的 SDXL 和 OSOR 全量评测目录。
previous="$2"
mkdir -p "$output"

printf 'Waiting for ObjectClear model files.\n'
timeout 12h bash -c '
    until (while read -r url dest size; do
        test -f "$dest" && test "$(stat -Lc %s "$dest")" = "$size" || exit 1
    done < assets/objectclear.tsv); do sleep 30; done
'
printf 'Waiting for an RTX 5090 with at least 16 GiB free.\n'
# 选择一张空闲显存至少 16 GiB 的卡。
gpu="$(timeout 12h bash -c '
    until nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
        awk -F, "\$2 >= 16384 && \$3 <= 20 {print \$1; found=1; exit} END {exit !found}"
    do sleep 30
    done
')"
printf 'Smoke test on GPU %s\n' "$gpu"
CUDA_VISIBLE_DEVICES="$gpu" .conda/bin/python -u run.py --backend objectclear --limit 8 --output "$output/smoke"

# 试跑成功后重查可用卡，尽量用两张卡各跑 109 个样本。
cards="$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2 >= 16384 && $3 <= 20 {print $1}' )"
case "$(printf '%s\\n' "$cards" | grep -c '^[0-9]' || true)" in
    2)
        # 两张卡各自的 GPU 编号，分片位置与前次 SDXL 全量实验相同。
        first="$(printf '%s\n' "$cards" | head -n 1)"
        second="$(printf '%s\n' "$cards" | tail -n 1)"
        CUDA_VISIBLE_DEVICES="$first" .conda/bin/python -u run.py --backend objectclear --limit 109 --output "$output/full-a" > "$output/gpu-a.log" 2>&1 &
        # 记录首个分片进程，确保汇总前已经完成。
        first_job=$!
        CUDA_VISIBLE_DEVICES="$second" .conda/bin/python -u run.py --backend objectclear --offset 109 --output "$output/full-b" > "$output/gpu-b.log" 2>&1 &
        # 记录后半分片进程。
        second_job=$!
        wait "$first_job"
        wait "$second_job"
        mkdir "$output/full"
        .conda/bin/python -u report-objectclear.py "$previous" "$output/full" --shards "$output/full-a" "$output/full-b"
        ;;
    *)
        CUDA_VISIBLE_DEVICES="$gpu" .conda/bin/python -u run.py --backend objectclear --output "$output/full"
        .conda/bin/python -u report-objectclear.py "$previous" "$output/full"
        ;;
esac
