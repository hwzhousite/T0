#!/bin/bash
set -e
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir"
dir=$(dirname "$script_dir")
project_name=$(basename $dir)

#使用_对project_name进行分割，并获取第一个字段
project_name=${project_name%%_*}

send $dir g6 g7 g8 g9 

post ./yy_train_pm_t0_v1.py g7 g6 g8 g9  "--mark Ex1_1_s1b --price_target day --M 200 --batch_size 8 --stride 1 --stride_val 100 --kfold 1 --episode_len 10 --bars_per_block 6 --buy_cost 0.0001 --sell_cost 0.0006 --dev_cost_c0 0 --tail_cost_c0 0 --limit_force_cost 0.001 --ste_mode inward --bound_lambda 1.0 --downside_lambda 0 --grad_clip 1.0 --learning_rate 0.0003 --t0_cash_ratio 0.25"