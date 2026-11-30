#!/bin/bash
if [ $# -ne 1 ]; then
    echo "用法: bash $0 [T0模型路径]（默认排除北交所；额外参数用环境变量 T0_ARGS 传入，如 T0_ARGS="--lot-size 0"）"
    exit 1
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 1
python_bin=${PYTHON:-python}

data_args=()
if [ -n "${DATA_ROOT:-}" ]; then
    data_args=(--data-root="$DATA_ROOT")
fi

mkdir -p ./output || exit 1
pids=()

"$python_bin" -W ignore -u "$script_dir/backtest_t0.py" --model="$1" "${data_args[@]}" ${T0_ARGS:-} --GPU=0 --start=20180101 --end=20181231 --output=result_2018.json >> ./output/t0_log0.log 2>&1 &
pids+=("$!")
"$python_bin" -W ignore -u "$script_dir/backtest_t0.py" --model="$1" "${data_args[@]}" ${T0_ARGS:-} --GPU=1 --start=20190101 --end=20191231 --output=result_2019.json >> ./output/t0_log1.log 2>&1 &
pids+=("$!")
"$python_bin" -W ignore -u "$script_dir/backtest_t0.py" --model="$1" "${data_args[@]}" ${T0_ARGS:-} --GPU=2 --start=20200101 --end=20201231 --output=result_2020.json >> ./output/t0_log2.log 2>&1 &
pids+=("$!")
"$python_bin" -W ignore -u "$script_dir/backtest_t0.py" --model="$1" "${data_args[@]}" ${T0_ARGS:-} --GPU=3 --start=20210101 --end=20211231 --output=result_2021.json >> ./output/t0_log3.log 2>&1 &
pids+=("$!")
"$python_bin" -W ignore -u "$script_dir/backtest_t0.py" --model="$1" "${data_args[@]}" ${T0_ARGS:-} --GPU=4 --start=20220101 --end=20221231 --output=result_2022.json >> ./output/t0_log4.log 2>&1 &
pids+=("$!")
"$python_bin" -W ignore -u "$script_dir/backtest_t0.py" --model="$1" "${data_args[@]}" ${T0_ARGS:-} --GPU=5 --start=20230101 --end=20231231 --output=result_2023.json >> ./output/t0_log5.log 2>&1 &
pids+=("$!")
"$python_bin" -W ignore -u "$script_dir/backtest_t0.py" --model="$1" "${data_args[@]}" ${T0_ARGS:-} --GPU=6 --start=20240101 --end=20241231 --output=result_2024.json >> ./output/t0_log6.log 2>&1 &
pids+=("$!")
"$python_bin" -W ignore -u "$script_dir/backtest_t0.py" --model="$1" "${data_args[@]}" ${T0_ARGS:-} --GPU=7 --start=20250101 --end=20251231 --output=result_2025.json >> ./output/t0_log7.log 2>&1 &
pids+=("$!")
"$python_bin" -W ignore -u "$script_dir/backtest_t0.py" --model="$1" "${data_args[@]}" ${T0_ARGS:-} --GPU=0 --start=20260101 --end=20260818 --output=result_2026.json >> ./output/t0_log8.log 2>&1 &
pids+=("$!")

failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        echo "回测进程 $pid 执行失败，请检查对应日志"
        failed=1
    fi
done
if [ "$failed" -ne 0 ]; then
    echo "部分分年回测失败"
    exit 1
fi
echo "所有分年回测都已执行完成，开始生成汇总"
if ! "$python_bin" "$script_dir/summarize_t0.py" \
    --input-dir ./output --output-dir ./output; then
    echo "回测已完成，但汇总生成失败，请检查结果完整性和汇总报错"
    exit 1
fi
echo "汇总已生成: ./output/summary_t0.md"
