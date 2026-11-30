# T0 回测（backtest_t0.py）

对应模型：`pmdayV2/pm_model_t0_v1.py:PortfolioModel_T0`。回测只依赖 `backtest_t0.py`（含 mmap 行情读取、涨跌停、日历、指数等函数）和 `t0_execution.py`（下单、回补、流动性、整手撮合），旧的 `backtest_5min.py` / `whole_lot_execution.py` 已并入并删除。

## 运行
```bash
# 单年
python infer/backtest_t0.py --model /path/T0_R1_epoch16.pth --start 20250102 --end 20251231 --GPU=0 --output result_2025.json
# 2018–2026 分年并行 + 汇总（输出 ./output/summary_t0.md / .csv）
bash infer/kk18_26_t0.sh /path/T0_R1_epoch16.pth
# 连续股数（训练口径），用于和训练 daily_t0_returns 对账
T0_ARGS="--lot-size 0" bash infer/kk18_26_t0.sh /path/T0_R1_epoch16.pth
```
`t0_ratio / t0_cash_ratio / bars_per_block` 默认读模型同名 `.basepm`（训练值），可用 `--t0-ratio` 等覆盖。

## 数据（Level2 5 分钟 mmap，`tick121-mmap-f64-v1`）
- 行情读 `--data-root`（默认 `/data/ch_tick_121f_5m_mmap_2015_2026`，与训练同一数据集、同一个 `common_module`）：
  每只股票每个交易日 49 根 bar × 121 个 Float64 通道；第 0 根是开盘前观测，只作模型输入；第 1..48 根是可交易 bar，
  决策块 = 第 1.. 根起每 `bars_per_block` 根。成交量单位是股，无成交量的 bar 视为 padding。
- 模型输入 = 前一日完整 49 根 + 当日已完成的 bar（`trading_clock.decision_window`，与训练一致），
  模型的 `scaler_info.json` 字段顺序必须与数据集一致，否则加载时报错。
- 成交价 = 块内逐 bar 不复权 VWAP（`--vwap-field`，默认 `f_p_avg`）按成交量加权，零成交量 bar 不参与；
  估值/收盘价用不复权 `f_p_close`。涨跌停取自逐 bar 的 `f_p_limit_up / f_p_limit_down`（0 表示该侧不限价），
  与训练共用 `limit_execution_masks`：涨停禁买、跌停禁卖，限价缺失/非法/价格超界时该块两侧都不成交（`--limit-anomaly error` 改为报错）。
  不再需要 `--limit-file`、`--stock-info`、`--data-dir`。
- `--missing-bars mask|error`：股票日不足 49 根 bar 时保留缺口（该股被排除出推理）或直接报错。
- 旧版 19 列 CSV 训练的 checkpoint 与现模型不兼容（通道数、位置编码、分钟嵌入都变了），需要重新训练。

## 逻辑
1. 建仓：底仓 = 中证1000权重 × 初始资金 × (1 − t0_cash_ratio)，按 100 股取整；剩余现金用于反T。
2. 每天按 bars_per_block 分块：前面的块调模型 → `target = base × (1 + r × target_dev)` → 买卖股数（卖出受 T+1 可卖限制）；
   最后一块不调模型，强制回补到底仓。
3. 月末：下一交易日第一块按官方权重调仓（替代该块模型决策），调仓后实际持仓成为新底仓。
4. 只对"前一日 49 根完整、当日有行情且底仓 > 0"的股票推理；回补覆盖所有股票。
5. 反T 买入超出底仓的部分须当日可卖（只在调仓日新买底仓时生效），`--allow-unrestorable-buy` 关闭。
6. 流动性风险（默认开启）：
   - 参与率上限 `--max-participation 0.10`：T0 下单和尾盘回补，每块成交 ≤ 10% × 块成交量，超出不成交；
   - 回补保护 `--restore-guard 1.0 --guard-lookback 5`：单票偏离 ≤ 系数 × 参与率 × 过去 5 日回补块成交量的最小值，
     避免开出尾盘补不回的仓位；
   - 冲击成本 `--impact-coef 0.001`：成交价按 c×sqrt(成交量/块成交量) 变差（10% 参与率约 3.2bp），计入 T0 收益；
   - `--volume-multiplier 1`（默认）：`f_v_trd_vol` 本来就是股；
   - 月末调仓不受这些限制；全部设 0 可还原无流动性约束的结果。
7. 双轨记账与训练一致：T0 收益 = Σ[Δ股数 × (收盘 − 成交价) − 费用] + 隔夜携带，除以昨收净值；每日校验恒等式。

## 主要输出（result_*.json → summary）
`t0_mean_daily_bp / t0_ir / t0_cumulative_return`、`base_track_return`、`excess_vs_index / ir_vs_index`、
`average_daily_t0_turnover`、`average_close_gap_weight / average_restore_fail_stocks / restore_cash_short_days`、
`average_block_t0_pnl_bp`（日内各块动作收益，看哪个时段赚钱）、`t0_capable_stock_ratio / t0_capable_value_ratio`
（整手下 r × 底仓 ≥ 100 股、能做T的股票占比）、
`average_daily_impact_cost_bp / average_daily_liquidity_capped_value / restore_liquidity_short_days`（流动性）。

## 已知局限
- 块内成交价为逐 bar VWAP（`f_p_avg`，假定是不复权的 bar 内均价）的成交量加权近似；参与率上限用的是同一块的实际成交量（事后已知，偏乐观）；无涨跌停排队；不处理分红送转。
- 回补保护按历史量估计，当天尾盘量骤减时仍可能补不回，留下的缺口次日继续回补并计入隔夜携带。
- bars_per_block=1 时每天 48 块，较慢；多卡（--GPU=0,1,..）只并行行情编码。
- 训练 M=200、随机底仓；回测是全量成分股、真实权重，截面分布不同。
