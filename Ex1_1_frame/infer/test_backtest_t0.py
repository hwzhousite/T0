"""T0 回测合成数据自检（CPU 即可，不需要真实行情）：python infer/test_backtest_t0.py
合成数据与真实 mmap 同形：每股每日 [49, 121] Float64，字段顺序取自 infer/scaler_info_tick121.json（数据集 scaler）。
覆盖 bars_per_block 1/6、整手/连续股数、月末调仓、流动性约束；检查双轨记账恒等式、收盘无缺口、涨跌停掩码、结果可序列化。"""
import sys, json, argparse, numpy as np, torch
from pathlib import Path
root = str(Path(__file__).resolve().parents[1]); sys.path[:0] = [root, root + '/infer']
import backtest_t0 as T
from pmdayV2.pm_model_t0_v1 import PortfolioModel_T0

SCALER = str(Path(__file__).resolve().parent / 'scaler_info_tick121.json')
F = list(json.load(open(SCALER)))
assert len(F) == 121, len(F)
IX = {f: i for i, f in enumerate(F)}
LAYOUT = T.Layout(F)
ENUM_MIN = {f: v[1] for f, v in json.load(open(SCALER)).items() if v[0] == 'ENUM'}
MASK = ['f_d_code_int', 'f_d_code_id', 'f_d_bar_ps', 'f_d_bar_idx',
        'f_p_open', 'f_p_high', 'f_p_low', 'f_p_close', 'f_p_prev_close', 'f_p_avg',
        'f_p_limit_up', 'f_p_limit_down', 'f_p_adj_factor',
        'f_s_is_suspend', 'f_s_is_st', 'f_s_padding_flag', 'f_s_trd_sz_unstable_day']
PRICE_ADJ = ['f_p_open_adj', 'f_p_high_adj', 'f_p_low_adj', 'f_p_close_adj', 'f_p_prev_close_adj', 'f_p_avg_adj']


def day_array(rng, p, limit_up, limit_down):
    """一天 49 根 bar：第 0 根是开盘前观测（无成交量），1..48 为连续竞价。返回 (数组, 收盘价)。"""
    a = rng.normal(0, .1, (49, 121))
    for f, v in ENUM_MIN.items():
        a[:, IX[f]] = v
    for f in ('f_s_is_suspend', 'f_s_is_st', 'f_s_padding_flag', 'f_s_trd_sz_unstable_day'):
        a[:, IX[f]] = 0.
    a[:, IX['f_d_bar_idx']] = np.arange(49)
    start = p
    for b in range(49):
        if b:
            p *= np.exp(rng.normal(0, 0.003))
        for f in ('open', 'high', 'low', 'close', 'prev_close', 'avg'):
            a[b, IX['f_p_' + f]] = p
            a[b, IX['f_p_' + f + '_adj']] = p
        a[b, IX['f_p_adj_factor']] = 1.
        a[b, IX['f_p_limit_up']], a[b, IX['f_p_limit_down']] = limit_up, limit_down
        a[b, IX['f_v_trd_vol']] = rng.uniform(1e4, 1e5) if b else 0.
    return a, p


def make_data(n=40, ndays=8, seed=0):
    rng = np.random.default_rng(seed)
    days = [20250101 + i for i in range(ndays)]
    data = T.MmapMarket()
    data.layout = LAYOUT
    for s in range(n):
        p = 10 * np.exp(rng.normal(0, .3)); d = {}
        for day in days:
            d[day], p = day_array(rng, p, p * 1.5, p * 0.6)
        data[f'{600000 + s:06d}.SH'] = d
    return data, days


def margs(bpb):
    return argparse.Namespace(
        M=40, d_model=16, time_step=98, minute_index=IX['f_d_bar_idx'], scaler_info_path=SCALER,
        priceRelatedField=PRICE_ADJ, base_price_field='f_p_close_adj', price_base_fields={},
        volume_field='f_v_trd_vol', mask_channel=MASK, src_field_list=F,
        layers=1, dropout=0.0, grad_ckpt=False, bars_per_block=bpb)


def check_permissions():
    """涨停禁买、跌停禁卖、限价缺失禁止两侧；零成交量 bar 不参与。"""
    rng = np.random.default_rng(3)
    cube = np.stack([day_array(rng, 10., 11., 9.)[0] for _ in range(4)])
    T.BARS_PER_BLOCK = 6
    start = 6                                     # 第 2 个执行块：交易 bar 7..12
    bars = slice(1 + start, 1 + start + 6)
    cube[0, bars, IX['f_p_limit_up']] = cube[0, bars, IX['f_p_avg']].mean() * 0.5      # 价格 > 涨停 → 价格超界，禁止成交
    cube[1, bars, IX['f_p_limit_down']] = 1e9                                         # 非法限价（lower > upper）
    cube[2, bars, IX['f_p_limit_up']] = np.nan                                        # 限价缺失
    price, _, tradable = T.block_quotes(LAYOUT, cube, start)
    assert tradable.all() and np.isfinite(price).all()
    anomalies = []
    can_buy, can_sell = T.execution_permissions(LAYOUT, cube, start, price, tradable, 'block', anomalies, 20250102, 1)
    assert can_buy[3] and can_sell[3], (can_buy, can_sell)
    assert not (can_buy[:3].any() or can_sell[:3].any()), (can_buy, can_sell)
    assert anomalies and anomalies[0]['block'] == 2
    try:
        T.execution_permissions(LAYOUT, cube, start, price, tradable, 'error', [], 20250102, 1)
    except ValueError:
        pass
    else:
        raise AssertionError('limit_anomaly=error 应当报错')
    # 精确涨停价：价格等于涨停 → 禁买不禁卖；等于跌停 → 禁卖不禁买
    cube = np.stack([day_array(rng, 10., 11., 9.)[0] for _ in range(2)])
    cube[0, bars, IX['f_p_avg']] = 11.; cube[0, bars, IX['f_p_limit_up']] = 11.
    cube[1, bars, IX['f_p_avg']] = 9.; cube[1, bars, IX['f_p_limit_down']] = 9.
    price, _, tradable = T.block_quotes(LAYOUT, cube, start)
    can_buy, can_sell = T.execution_permissions(LAYOUT, cube, start, price, tradable, 'block', [], 20250102, 1)
    assert (not can_buy[0]) and can_sell[0] and can_buy[1] and (not can_sell[1]), (can_buy, can_sell)
    # 整块零成交量：不可成交
    cube[0, bars, IX['f_v_trd_vol']] = 0.
    price, _, tradable = T.block_quotes(LAYOUT, cube, start)
    assert (not tradable[0]) and np.isnan(price[0]) and tradable[1]


def check_input_window():
    """决策窗口 = 前一日 49 根 + 当日 (1+start) 根，且只含已发生的 bar。"""
    rng = np.random.default_rng(5)
    prior = np.stack([day_array(rng, 10., 15., 6.)[0] for _ in range(3)])
    cur = np.stack([day_array(rng, 10., 15., 6.)[0] for _ in range(3)])
    cur[2, 0, IX['f_p_close_adj']] = np.nan                    # 当日开盘前观测非法 → 该股被排除
    cols = np.arange(121)
    present = np.ones(3, bool)
    for start in (0, 5, 42):
        idx, x = T.input_at(LAYOUT, prior, present, cur, present, start, cols)
        assert list(idx) == [0, 1] and x.shape == (2, 49 + 1 + start, 121), (idx, x.shape)
        assert np.allclose(x[0, :49], prior[0]) and np.allclose(x[0, 49:], cur[0, :1 + start])
    idx, _ = T.input_at(LAYOUT, prior, present, cur, np.array([True, False, True]), 0, cols)
    assert list(idx) == [0], idx                                # 当日无记录的股票被排除


def run(bpb, lot, rebalance=False, cap=2e7, liq=False):
    torch.manual_seed(0)
    data, alldays = make_data()
    model = PortfolioModel_T0(margs(bpb)).eval()
    with torch.no_grad(): model.t0_head[-1].weight.mul_(300)    # 放大输出头让模型真的做T
    T.set_block_size(bpb)
    days, prev, nxt = alldays[1:-1], alldays[:-2], alldays[-1]
    codes = sorted(data)
    index_info = None
    if rebalance:
        w = {c: float(i + 1) for i, c in enumerate(codes)}; w2 = {c: float(len(codes) - i) for i, c in enumerate(codes)}
        index_info = dict(closes={d: 1000 + i for i, d in enumerate(alldays)}, weights={prev[0]: w, prev[3]: w2},
                          initial_weight_date=prev[0], rebalance_dates={days[3]: prev[3]})
    args = argparse.Namespace(bars_per_block=bpb, t0_ratio=0.25, t0_cash_ratio=0.1, lot_size=lot, seed=1,
        benchmark='zz1000' if rebalance else 'equal', initial_cash=cap, buy_cost=5e-4, sell_cost=1e-3,
        limit_anomaly='block', device='cpu', volume_multiplier=1., vwap_field='f_p_avg',
        max_participation=0.1 if liq else 0., restore_guard=1.0 if liq else 0., guard_lookback=5,
        impact_coef=0.001 if liq else 0.)
    r = T.simulate_t0(data, days, prev, nxt, model, args, index_info)
    s = r['summary']
    print(f"bpb={bpb} lot={lot} reb={rebalance}: T0 {s['t0_mean_daily_bp']:.2f}bp/day turn {s['average_daily_t0_turnover']:.2%} "
          f"gap {s['average_close_gap_weight']:.4%} fail {s['average_restore_fail_stocks']} ledger {s['ledger_error']:.1e} "
          f"capable {s['t0_capable_stock_ratio']:.2f}")
    if liq:
        print(f"   liquidity: capped {s['average_daily_liquidity_capped_value']:.3%}/day impact {s['average_daily_impact_cost_bp']:.3f}bp/day "
              f"restore_liq_short_days {s['restore_liquidity_short_days']}")
        assert s['ledger_error'] < 1e-8
    else:
        assert s['average_close_gap_weight'] < 1e-12, s['average_close_gap_weight']   # 无涨跌停：收盘必须回到底仓
    assert r['settings']['execution'].endswith('(f_p_avg)'), r['settings']['execution']
    json.dumps(r, allow_nan=False)
    return r


check_permissions()
check_input_window()
for bpb in (1, 6):
    for lot in (0, 100): run(bpb, lot)
run(6, 100, rebalance=True); run(1, 0, rebalance=True)
for bpb in (1, 6): run(bpb, 100, liq=True)
run(6, 100, rebalance=True, liq=True); run(6, 100, cap=2e9, liq=True)
print('ALL OK')
