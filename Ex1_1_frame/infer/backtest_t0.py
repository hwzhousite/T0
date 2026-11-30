"""T0 日内回转回测：固定底仓 + 模型逐块偏离 + 尾盘强制回补。对应 pmdayV2/pm_model_t0_v1.PortfolioModel_T0。

运行（kk18_26_t0.sh 会按年并行调用）：
  python backtest_t0.py --model /path/T0_R1_epoch16.pth --start 20250102 --end 20251231 --output result_2025.json

与旧的 backtest_5min.py（"主动调仓"模型，已删除）的区别：
  1. 模型：默认 pmdayV2.pm_model_t0_v1:PortfolioModel_T0；forward 需要 base_shares / t0_ratio，不再有 dev。
     t0_ratio、t0_cash_ratio、bars_per_block 默认从模型同名 .basepm 读取，保证与训练一致；命令行可覆盖。
  2. 节奏：每 bars_per_block 根 bar 一个决策块（训练默认 1 → 每天 48 块）。
     前面各块由模型决策；最后一块不调模型，强制回补到底仓（第 47 根 bar 含收盘集合竞价）。
  3. 底仓轨 base_shares：
       初始 = 中证1000权重 × 初始资金 × (1 - t0_cash_ratio)，留现金给反T；
       月末官方权重在下一交易日第一个块调仓（替代该块模型决策），调仓后实际持仓即为新底仓，月内不变。
  4. 下单：target = base × (1 + r × target_dev)，卖出受可卖股数(T+1)限制；反T超出底仓的部分须当日可卖
     （只在月末调仓日新买底仓时生效，--allow-unrestorable-buy 可关闭）；--lot-size 100 时按整手向下取整，
     --lot-size 0 用连续股数（训练口径，便于与训练 daily_t0_returns 对账）。
  5. 只对 "前一日 49 根完整、当日有行情 且 底仓>0" 的股票推理；回补覆盖全部有底仓/偏离的股票。
     决策输入 = 前一日完整 49 根 bar + 当日已完成的 bar（trading_clock.decision_window，与训练一致）。
  6. 双轨记账（与训练一致）：
       回转轨当日盈亏 = Σ 每笔 T0 动作 [Δ股数 × (收盘价 - 成交价) - 费用] + 隔夜携带(开盘偏离 × (今收 - 昨收))
       当日 T0 收益 = 回转轨盈亏 / 昨收总净值；恒等式校验 回转轨市值变化 == 当日盈亏。
       月末调仓块的成交属于底仓轨，不计入 T0 收益；调仓日的开盘偏离并入调仓，不计隔夜携带。
  7. 流动性（默认开启，可关）：
       参与率上限  T0 下单和尾盘回补每块成交 ≤ --max-participation(10%) × 块成交量，超出部分不成交；
       回补保护    单票偏离 ≤ --restore-guard × 参与率 × 过去5日回补块成交量最小值，避免开出尾盘补不回的仓位；
       冲击成本    成交价按 c×sqrt(成交量/块成交量) 变差（--impact-coef，默认 c=10bp），计入双轨记账。
       月末调仓不受上述限制（与旧回测一致）。
  行情读取走 Level2 mmap 数据接口（common_module.mmap_tick_cache.MmapDataset，每股每日 49 根 bar × 121 个 Float64 通道），
  成交价 = 块内逐 bar 不复权 VWAP（--vwap-field，默认 f_p_avg）按成交量加权（common_module.execution_prices.aggregate_vwap），
  涨跌停取自逐 bar 的 f_p_limit_up/down（common_module.daily_price_limits.limit_execution_masks，与训练同一函数）；
  交易日历、指数文件的函数在本文件里。

局限：块内成交价为逐 bar VWAP 的近似；无排队/容量约束；不处理分红送转；bars_per_block=1 时逐股 Python 循环较慢。
"""
import argparse
import inspect
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

_here = Path(__file__).resolve().parent
for _p in (str(_here.parent), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from t0_execution import (floor_lots, round_lots, t0_orders, restore_orders, restore_target_shares, settle,  # noqa: E402
                          liquidity_cap, impact_prices)
from common_module.daily_price_limits import DatasetPriceLimits, limit_execution_masks  # noqa: E402
from common_module.execution_prices import aggregate_vwap  # noqa: E402
from common_module.mmap_tick_cache import DEFAULT_ROOT, MmapDataset, MmapMarket, StockHistory  # noqa: E402
from common_module.trading_clock import (DATA_BARS_PER_DAY, FIRST_TRADING_BAR,  # noqa: E402
                                         TRADING_BARS_PER_DAY, decision_window)

DEFAULT_MODEL_CLASS = 'pmdayV2.pm_model_t0_v1:PortfolioModel_T0'


# ============================================================================
# 行情 / 涨跌停 / 日历 / 指数 / 设备
# 行情来自 Level2 5 分钟 mmap（tick121-mmap-f64-v1）：每只股票每天 49 根 bar、121 个 Float64 通道，
# 第 0 根只供观测，第 1..48 根是可交易的连续竞价 bar；字段顺序以数据集 metadata 为准。
# 成交价 = 块内逐 bar 不复权 VWAP（f_p_avg）按成交量（股）加权；
# 涨跌停取自逐 bar 的 f_p_limit_up / f_p_limit_down（0 表示该侧不限价）；缺失/非法/价格超界时禁止该块两侧成交。
# ============================================================================
BARS_PER_DAY = TRADING_BARS_PER_DAY         # 48 根可交易 bar
BARS_PER_BLOCK = 6                          # 运行时由 set_block_size 按训练参数改写
BLOCK_STARTS = tuple(range(0, BARS_PER_DAY, BARS_PER_BLOCK))
CLOSE_BAR = DATA_BARS_PER_DAY - 1           # 原始第 48 根 = 最后一根交易 bar（当日收盘价所在）
ANOMALY_REASONS = ('missing_limits', 'invalid_limits', 'invalid_quotes', 'price_outside_limits')


class Layout:
    """回测用到的字段下标；限价提取与训练共用 DatasetPriceLimits。"""

    def __init__(self, fields, vwap_field='f_p_avg'):
        self.fields = list(fields)
        ix = self.fields.index
        self.close, self.vwap, self.volume = ix('f_p_close'), ix(vwap_field), ix('f_v_trd_vol')
        self.close_adj = ix('f_p_close_adj')
        self.limits = DatasetPriceLimits(self.fields)


def dataset_fields(root):
    return list(MmapDataset(root).fields)


def load_market(root, first, last, exclude_bj=True, missing_bars='mask', vwap_field='f_p_avg', verbose=False):
    """按需读取的行情：{股票代码: StockHistory}；StockHistory 是 日期 → [49, 121] 只读 mmap 视图 的映射。

    只加载索引；missing_bars='error' 时，读到不足 49 根 bar 的股票日直接报错，'mask' 时保留缺口（NaN）。
    """
    if missing_bars not in ('mask', 'error'):
        raise ValueError('missing_bars 只支持 mask / error')
    started = time.monotonic()
    dataset = MmapDataset(root)
    if first < int(dataset.calendar[0]):
        raise ValueError(f'回测起点 {first} 早于 mmap 数据起点 {int(dataset.calendar[0])}')
    last = min(last, int(dataset.calendar[-1]))     # 结束日后一交易日可能超出数据末端
    begin = int(np.searchsorted(dataset.calendar, first))
    end = int(np.searchsorted(dataset.calendar, last, side='right'))
    covered = (np.asarray(dataset.lookup[:, begin:end]) >= 0).any(1)
    market = MmapMarket()
    market.dataset = dataset
    market.layout = Layout(dataset.fields, vwap_field)
    for sid, code in enumerate(dataset.symbols):
        if covered[sid] and not (exclude_bj and code.upper().endswith('.BJ')):
            market[code] = StockHistory(dataset, sid, first, last, missing_bars == 'error')
    if not market:
        raise ValueError('回测区间无数据')
    if verbose:
        print(f'[mmap行情] {root} snapshot={dataset.info["snapshot_id"]} 股票={len(market)} '
              f'范围={first}..{last} 索引加载={time.monotonic() - started:.2f}s；按需读取', flush=True)
    return market


def day_cube(data, codes, day):
    """某交易日全体股票的 [n, 49, 121] Float64 立方体；当日无记录的股票整行 NaN，present=False。"""
    cube = np.full((len(codes), DATA_BARS_PER_DAY, len(data.layout.fields)), np.nan)
    present = np.zeros(len(codes), dtype=bool)
    for i, code in enumerate(codes):
        bars = data[code].get(day)
        if bars is not None:
            cube[i] = bars
            present[i] = True
    return cube, present


class DayCubes:
    """缓存最近两个交易日（前一日 + 当日）的立方体。"""

    def __init__(self, data, codes):
        self.data, self.codes, self.items = data, codes, OrderedDict()

    def get(self, day):
        if day in self.items:
            self.items.move_to_end(day)
        else:
            self.items[day] = day_cube(self.data, self.codes, day)
            while len(self.items) > 2:
                self.items.popitem(last=False)
        return self.items[day]


def block_bars(cube, start):
    """一个执行块：从第 start 个交易 bar 起的 BARS_PER_BLOCK 根 → [n, K, 121]。"""
    first = FIRST_TRADING_BAR + start
    return cube[:, first:first + BARS_PER_BLOCK]


def _tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array))


def block_quotes(layout, cube, start):
    """返回 (成交价, 块尾收盘价, 可成交)。成交价 = 块内逐 bar VWAP 按成交量加权，零成交量 bar 不参与；
    块内无成交量或数据非法时成交价为 NaN 且不可成交。块尾收盘价仍可用于估值。"""
    bars = block_bars(cube, start)
    quote, available = aggregate_vwap(_tensor(bars[..., layout.vwap]), _tensor(bars[..., layout.volume]),
                                      torch.full((len(cube),), float('nan'), dtype=torch.float64))
    last = bars[:, -1, layout.close]
    return (quote.numpy().copy(), np.where(np.isfinite(last) & (last > 0), last, np.nan),
            available.numpy().copy())


def block_volume_shares(layout, cube, start, multiplier):
    """块内成交量（股）；缺数据为 0。"""
    volume = block_bars(cube, start)[..., layout.volume]
    return np.where(np.isfinite(volume) & (volume > 0), volume, 0.).sum(1) * multiplier


def last_known_close(layout, cube_prior, cube_day, start):
    """已完成 bar 的最新原始收盘价：start=0 为前一日最后一根交易 bar，否则是当日第 start 根交易 bar。"""
    return (cube_prior[:, CLOSE_BAR, layout.close] if start == 0
            else cube_day[:, start, layout.close])


def feature_columns(model):
    """模型实际使用的通道（剔除 mask_channel）。"""
    return np.flatnonzero(model.data_normalizer.keep_mask.cpu().numpy())


def input_at(layout, cube_prior, present_prior, cube_day, present_day, start, columns):
    """决策窗口 = 前一日完整 49 根 + 当日开盘前 bar + 已完成的 start 根交易 bar（与训练 decision_window 一致）。

    返回 (股票下标, [k, 50+start, 121] float32)。筛选只用已发生的历史：前一日与当日都有记录、模型通道有限
    （无成交量的 padding bar 除外）、收盘价为正、窗口内至少一根 bar 有成交量；不读取未来数据。
    """
    idx = np.flatnonzero(present_prior & present_day)
    if not len(idx):
        return idx, np.zeros((0, DATA_BARS_PER_DAY + FIRST_TRADING_BAR + start, cube_day.shape[2]), np.float32)
    window = decision_window(_tensor(cube_prior[idx]), _tensor(cube_day[idx]), start).numpy()
    volume = window[..., layout.volume]
    traded = np.isfinite(volume) & (volume > 0)
    finite = (~traded[..., None] | np.isfinite(window[..., columns])).all(axis=(1, 2))
    positive = ((window[..., layout.close] > 0).all(1) & (window[..., layout.close_adj] > 0).all(1))
    keep = finite & positive & traded.any(1)
    return idx[keep], window[keep].astype(np.float32)


def read_index_files(args, days, previous):
    """Read official month-end snapshots, effective next trading day's open."""
    if args.benchmark != 'zz1000':
        return None
    with open(args.index_file, encoding='utf-8-sig') as f:
        closes = {int(k): float(v) for k, v in json.load(f).items()}
    with open(args.index_weights, encoding='utf-8-sig') as f:
        raw = json.load(f)
    for day in set(days + [previous[0]]):
        if day not in closes or not np.isfinite(closes[day]) or closes[day] <= 0:
            raise ValueError(f'{args.index_file}: 缺少有效的{day}指数收盘点位')
    with open(args.calendar, encoding='utf-8-sig') as f:
        calendar = sorted(set(int(str(d).replace('-', '')) for d in json.load(f)))
    month_ends = {d for d, nxt in zip(calendar, calendar[1:]) if d // 100 != nxt // 100}
    prior_month_ends = [d for d in month_ends if d <= previous[0]]
    if not prior_month_ends:
        raise ValueError('日历缺少回测开始前的完整月末，不能初始化月度基准')
    initial_weight_date = max(prior_month_ends)
    rebalance_dates = {d: p for d, p in zip(days, previous) if p in month_ends}
    weights = {}
    for day in {initial_weight_date, *rebalance_dates.values()}:
        if str(day) not in raw or not isinstance(raw[str(day)], dict):
            raise ValueError(f'{args.index_weights}: 缺少月末{day}官方权重，不使用未来记录回填')
        row = {k.upper(): float(v) for k, v in raw[str(day)].items()}
        values = np.array(list(row.values()))
        if not len(values) or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
            raise ValueError(f'{args.index_weights}: {day}权重非法')
        weights[day] = {k: v / values.sum() for k, v in row.items()}
    return dict(closes=closes, weights=weights, initial_weight_date=initial_weight_date,
                rebalance_dates=rebalance_dates)


def execution_permissions(layout, cube, start, price, tradable, policy, anomalies, day, block_no):
    """涨停禁买、跌停禁卖；限价缺失/非法/价格超界时禁止该块两侧成交（policy='error' 时报错）。

    与训练共用 limit_execution_masks：限价取自本块各 bar 的 f_p_limit_up/down，零成交量 bar 不参与限价判断。
    """
    bars = block_bars(cube, start)
    upper, lower, present = layout.limits.lookup(_tensor(bars))
    volume = bars[..., layout.volume]
    can_buy, can_sell, reasons = limit_execution_masks(
        _tensor(bars[..., layout.close]), _tensor(price), _tensor(tradable), upper, lower, present, policy,
        bar_has_volume=_tensor(np.isfinite(volume) & (volume > 0)))
    counts = {k: int(reasons[k].sum()) for k in ANOMALY_REASONS}
    if any(counts.values()):
        anomalies.append(dict(date=str(day), block=block_no + 1, **counts))
        if len(anomalies) <= 20 or len(anomalies) % 100 == 0:
            print(f'[涨跌停数据不一致] {day} 块{block_no + 1} {counts}；相应股票该块禁止成交，'
                  f'已有持仓继续估值；累计异常块 {len(anomalies)}', flush=True)
    return can_buy.numpy().copy(), can_sell.numpy().copy()


def import_model_class(args):
    """按脚本位置导入模型，单卡和spawn多卡进程使用相同路径规则。"""
    import importlib
    import sys
    if ':' not in args.model_class:
        raise ValueError('--model-class格式应为模块路径:类名，例如pmdayV2.pm_model:PortfolioModel_SMV2')
    module, name = args.model_class.split(':', 1)
    if not module or not name:
        raise ValueError('--model-class中的模块路径与类名均不能为空')
    script_dir = Path(__file__).resolve().parent
    roots = [script_dir, script_dir.parent]
    explicit = getattr(args, 'model_root', '')
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f'--model-root目录不存在: {root}')
        roots.insert(0, root)
    # 从后往前插入，保证显式model-root具有最高优先级。
    for root in reversed(roots):
        path = str(root)
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    importlib.invalidate_caches()
    try:
        imported = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module or module.startswith(str(exc.name) + '.'):
            raise ModuleNotFoundError(
                f'无法导入模型模块{module}；已加入搜索目录{[str(p) for p in roots]}。'
                f'请确认源码路径，或用--model-root指定包含{module.split(".")[0]}的目录；'
                '如果模型模块已改名，请用--model-class指定实际模块:类名。'
            ) from exc
        raise ModuleNotFoundError(
            f'导入{module}时缺少其依赖模块{exc.name}；请检查模型源码的依赖和环境。'
        ) from exc
    try:
        return getattr(imported, name)
    except AttributeError as exc:
        raise ValueError(f'{module}中没有模型类{name}，请核对--model-class') from exc


def read_calendar(path, first, last):
    from datetime import datetime
    with open(path, encoding='utf-8-sig') as f:
        raw = json.load(f)
    if not isinstance(raw, (list, dict)):
        raise ValueError('交易日历应为日期列表或以日期为key的字典')
    days = sorted(set(int(str(d).replace('-', '')) for d in raw))
    for day in days:
        datetime.strptime(str(day), '%Y%m%d')
    indices = [i for i, d in enumerate(days) if first <= d <= last]
    if not indices:
        raise ValueError('所选区间没有交易日')
    if indices[0] == 0 or indices[-1] + 1 >= len(days):
        raise ValueError('日历须包含开始日前一交易日及结束日后一交易日')
    return [days[i] for i in indices], [days[i-1] for i in indices], days[indices[-1]+1]


def parse_gpu_ids(value):
    import argparse
    try:
        ids = [int(x.strip()) for x in value.split(',')]
        if not ids or len(set(ids)) != len(ids) or (ids != [-1] and min(ids) < 0):
            raise ValueError
        return [] if ids == [-1] else ids
    except ValueError:
        raise argparse.ArgumentTypeError('GPU格式应为0、0,1,2或-1，不可重复')


def configure_devices(args, torch):
    if args.GPU is not None:
        ids = args.GPU
        args.device = f'cuda:{ids[0]}' if ids else 'cpu'
    else:
        args.device = args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        device = torch.device(args.device)
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('只支持cpu或cuda设备')
        ids = [device.index if device.index is not None else 0] if device.type == 'cuda' else []
    if ids:
        count = torch.cuda.device_count()
        if any(i >= count for i in ids):
            raise ValueError(f'GPU编号{ids}超出当前可见设备范围，共{count}张卡')
        # 尊重调用者CUDA_VISIBLE_DEVICES，编号指其可见设备，不重写环境变量。
        torch.cuda.set_device(ids[0])
        args.device = f'cuda:{ids[0]}'
    args.gpu_ids = ids




def set_block_size(bars_per_block):
    """取价/限价函数读取模块级 BARS_PER_BLOCK，这里统一改写。"""
    if not isinstance(bars_per_block, int) or bars_per_block <= 0 or BARS_PER_DAY % bars_per_block \
            or BARS_PER_DAY // bars_per_block < 2:
        raise ValueError('bars_per_block 须整除 48 且每天至少 2 块（决策 + 回补）')
    global BARS_PER_BLOCK, BLOCK_STARTS
    BARS_PER_BLOCK = bars_per_block
    BLOCK_STARTS = tuple(range(0, BARS_PER_DAY, bars_per_block))
    return BLOCK_STARTS


# ----------------------------------------------------------------------------
# 模型加载
# ----------------------------------------------------------------------------
def read_model_args(args):
    params = Path(args.model_args) if args.model_args else Path(args.model).with_suffix('.basepm')
    if not params.exists() and not args.model_args:
        params = params.with_name(re.sub(r'_epoch\d+$', '', params.stem) + '.basepm')
    if not params.exists():
        raise FileNotFoundError(f'模型参数文件不存在: {params}；可传 --model-args')
    with params.open(encoding='utf-8-sig') as f:
        return argparse.Namespace(**json.load(f))


def resolve_t0_settings(args, model_args):
    """命令行未指定时沿用训练参数，保证时间特征/偏离单位与训练一致。"""
    for cli, name, default in (('t0_ratio', 't0_ratio', 0.25), ('t0_cash_ratio', 't0_cash_ratio', 0.10),
                               ('bars_per_block', 'bars_per_block', 1)):
        if getattr(args, cli) is None:
            setattr(args, cli, getattr(model_args, name, default))
    args.bars_per_block = int(args.bars_per_block)
    if not 0 < args.t0_ratio <= 0.5:
        raise ValueError('t0_ratio 须在 (0, 0.5]')
    if not 0 <= args.t0_cash_ratio < 1:
        raise ValueError('t0_cash_ratio 须在 [0, 1)')
    trained = getattr(model_args, 'bars_per_block', None)
    if trained is not None and int(trained) != args.bars_per_block:
        print(f'[警告] 回测 bars_per_block={args.bars_per_block} 与训练 {trained} 不同，时间特征分布会偏移', flush=True)


def load_t0_model(args):
    import torch
    model_args = read_model_args(args)
    resolve_t0_settings(args, model_args)
    model = import_model_class(args)(model_args)
    model.load_state_dict(torch.load(args.model, map_location='cpu', weights_only=True), strict=True)
    model = model.to(args.device).eval()
    required = {'input_seq', 'states', 'base_shares', 'reference_price', 'start_bar', 'bars_per_block', 't0_ratio'}
    if not required.issubset(inspect.signature(model.forward).parameters):
        raise ValueError(f'T0 回测要求模型 forward 接收 {sorted(required)}')
    names = getattr(getattr(model, 'data_normalizer', None), 'src_field_list', None)
    fields = dataset_fields(args.data_root)
    if names is not None and list(names) != fields:
        raise ValueError('模型scaler与mmap数据集的121个字段顺序不匹配；请用训练时的 scaler_info.json 对应的数据集回测')
    return model


# ----------------------------------------------------------------------------
# 推理
# ----------------------------------------------------------------------------
def _tensors(states, base, ref, device):
    import torch
    t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64), device=device).unsqueeze(0)
    ss = {k: t(v) for k, v in states.items()}
    return ss, t(base), t(ref)


def _autocast(device):
    import torch
    from contextlib import nullcontext
    return (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
            if torch.device(device).type == 'cuda' else nullcontext())


def model_orders(model, x, states, base, ref, start, args, rep=None, max_dev=None, restore_target=None):
    """返回 (买入股数, 卖出股数, 诊断)。rep 不为空时走多卡缓存的 forward_from_market。"""
    import torch
    ss, bs, r = _tensors(states, base, ref, args.device)
    kw = dict(states=ss, base_shares=bs, reference_price=r, start_bar=start,
              bars_per_block=args.bars_per_block, bars_per_day=BARS_PER_DAY, t0_ratio=args.t0_ratio)
    with torch.no_grad(), _autocast(args.device):
        if rep is None:
            xt = torch.as_tensor(x, dtype=torch.float32, device=args.device).unsqueeze(0)
            _, policy = model(xt, **kw)
        else:
            rt = torch.as_tensor(rep, device=args.device).unsqueeze(0)
            _, policy = model.forward_from_market(rt, **kw)
    with torch.no_grad():
        md = None if max_dev is None else torch.as_tensor(np.asarray(max_dev, dtype=np.float64),
                                                          device=args.device).unsqueeze(0)
        goal = None if restore_target is None else torch.as_tensor(
            np.asarray(restore_target, dtype=np.float64), device=args.device).unsqueeze(0)
        orders = t0_orders(ss, bs, policy['target_dev'], r, args.t0_ratio, args.lot_size,
                           restorable_only=not getattr(args, 'allow_unrestorable_buy', False),
                           max_dev_shares=md, restore_target=goal)
    raw = policy['raw_dev'].detach().double()
    if not torch.isfinite(raw).all():
        raise ValueError('模型输出含 NaN/Inf')
    stats = dict(raw_out_ratio=float((raw.abs() > 1).double().mean().item()),
                 mean_abs_target_dev=float(policy['target_dev'].abs().mean().item()))
    return orders['order_buy_shares'][0].cpu().numpy(), orders['order_sell_shares'][0].cpu().numpy(), stats


def representation_worker(spec):
    """多卡：每卡一个进程预计算与账户无关的 encode_market；首窗口与完整 forward 核对。"""
    import torch
    args = argparse.Namespace(**spec['args'])
    args.device = f"cuda:{spec['gpu']}"
    torch.cuda.set_device(spec['gpu'])
    starts = set_block_size(args.bars_per_block)
    model = load_t0_model(args)
    days, previous = spec['days'], spec['previous']
    data = load_market(args.data_root, previous[0], days[-1], bool(args.exclude_bj), args.missing_bars,
                       args.vwap_field, args.verbose_data)
    layout, columns = data.layout, feature_columns(model)
    codes = sorted(data)
    cubes = DayCubes(data, codes)
    cache, checked = {}, False
    for day, prior in zip(days, previous):
        cube_prior, present_prior = cubes.get(prior)
        cube_day, present_day = cubes.get(day)
        for start in starts[:-1]:
            idx, raw = input_at(layout, cube_prior, present_prior, cube_day, present_day, start, columns)
            selected = [codes[i] for i in idx]
            if not len(idx):
                cache[(day, start)] = (selected, None)
                continue
            x = torch.as_tensor(raw, device=args.device).unsqueeze(0)
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                rep = model.encode_market(x)
            rep_np = rep[0].float().cpu().numpy()
            if not checked:
                m = len(idx)
                states = dict(position_shares=np.full(m, 1000.), sellable_shares=np.full(m, 1000.), cash=np.array([1e6]))
                base, ref = np.full(m, 1000.), raw[:, -1, layout.close].astype(np.float64)
                a = model_orders(model, raw, states, base, ref, start, args)
                b = model_orders(model, raw, states, base, ref, start, args, rep=rep_np)
                if not (np.allclose(a[0], b[0], atol=1e-6) and np.allclose(a[1], b[1], atol=1e-6)):
                    raise ValueError('完整forward与多卡rep缓存的订单不一致')
                checked = True
            cache[(day, start)] = (selected, rep_np)
        print(f"GPU {spec['gpu']}: rep {day} 完成", flush=True)
    return cache


def precompute_representations(args, days, previous):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    count = min(len(args.gpu_ids), len(days))
    jobs = [dict(gpu=g, args=vars(args).copy(), days=[days[i] for i in ix], previous=[previous[i] for i in ix])
            for g, ix in zip(args.gpu_ids, np.array_split(np.arange(len(days)), count))]
    cache = {}
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(representation_worker, j) for j in jobs]
        for f in as_completed(futures):
            cache.update(f.result())
    return cache


# ----------------------------------------------------------------------------
# 尾盘回转目标文件（逐日、逐股）
# ----------------------------------------------------------------------------
def read_restore_targets(path):
    """读取回转目标 JSON：{"20250102": {"600000.SH": 值, ...}, ...}；日期也可写成 "2025-01-02"。
    值的含义由 --restore-target-unit 决定（weight 权重 / shares 股数），必须有限且非负。"""
    with open(path, encoding='utf-8-sig') as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f'{path}: 顶层必须是 {{日期: {{代码: 值}}}}')
    out = {}
    for day, row in raw.items():
        if not isinstance(row, dict):
            raise ValueError(f'{path}: {day} 的内容必须是 {{代码: 值}}')
        row = {str(k).upper(): float(v) for k, v in row.items()}
        values = np.array(list(row.values()), dtype=np.float64)
        if len(values) and (not np.isfinite(values).all() or (values < 0).any()):
            raise ValueError(f'{path}: {day} 含非法值（须有限且非负）')
        out[int(str(day).replace('-', ''))] = row
    return out


def file_restore_target(row, codes, base, nav, price, unit, cash_ratio, missing, lot_size):
    """把文件里某一天的目标换算成股数（按整手四舍五入）。
    weight：目标股数 = 净值 × (1 - 现金比例) × 权重 / 价格，权重在有有效价格的股票上归一化
            （missing='base' 时先扣掉未列出股票的底仓市值，权重只分配剩余资金）；
    shares：直接给股数。文件里没出现的股票：missing='zero' 目标为 0（文件视为完整目标组合），'base' 保持底仓。
    无有效价格的股票保持底仓。"""
    value = np.array([row.get(c, np.nan) for c in codes], dtype=np.float64)
    listed = np.isfinite(value)
    known = np.isfinite(price) & (price > 0)
    if unit == 'weight':
        w = np.where(listed & known, value, 0.)
        if w.sum() <= 0:
            raise ValueError('回转目标文件当日权重在有效股票上之和为 0')
        budget = nav * (1 - cash_ratio)
        if missing == 'base':   # 未列出的股票保持底仓，权重只分配剩下的资金
            budget -= float(np.where(~listed & known, base * np.where(known, price, 0.), 0.).sum())
            if budget <= 0:
                raise ValueError('回转目标文件：未列出股票的底仓市值已超过 净值×(1-现金比例)')
        shares = np.divide(budget * w / w.sum(), price, out=np.zeros(len(codes)), where=known)
    elif unit == 'shares':
        shares = np.where(listed, value, 0.)
    else:
        raise ValueError(f'未知的 restore_target_unit: {unit}')
    if missing == 'base':
        shares = np.where(listed, shares, base)
    elif missing != 'zero':
        raise ValueError(f'未知的 restore_target_missing: {missing}')
    shares = np.where(known, shares, base)
    return round_lots(shares, lot_size)


# ----------------------------------------------------------------------------
# 月末调仓（底仓轨）
# ----------------------------------------------------------------------------
def rebalance_orders(qty, sellable, cash, price, weights, cash_ratio, lot_size):
    known = np.isfinite(price) & (price > 0)
    coverage = float(weights[known].sum())
    if coverage <= 0:
        raise ValueError('月末调仓的已知价格股票池未覆盖任何基准成分')
    safe = np.where(known, price, 0.)
    nav = float(cash + qty @ safe)
    target = qty.copy()
    target[known] = floor_lots(nav * (1 - cash_ratio) * weights[known] / coverage / price[known], lot_size)
    buy = floor_lots(np.where(known, np.maximum(target - qty, 0.), 0.), lot_size)
    sell = floor_lots(np.where(known, np.minimum(np.maximum(qty - target, 0.), sellable), 0.), lot_size)
    return buy, sell, target, coverage


def initial_weights(args, codes, index_info, rng):
    n = len(codes)
    if args.benchmark == 'zz1000':
        date = index_info['initial_weight_date']
        return np.array([index_info['weights'][date].get(c, 0.) for c in codes])
    return np.ones(n) if args.benchmark == 'equal' else np.exp(rng.standard_normal(n))


def tradable_stats(base, mark, t0_ratio, lot_size, nav):
    """底仓能否做T：r × 底仓 至少一手才可能产生偏离。"""
    held = base > 0
    if lot_size <= 0 or not held.any():
        return dict(t0_capable_stock_ratio=1.0 if held.any() else 0.0, t0_capable_value_ratio=1.0 if held.any() else 0.0)
    ok = held & (base * t0_ratio >= lot_size)
    value = np.where(np.isfinite(mark), base * mark, 0.)
    return dict(t0_capable_stock_ratio=float(ok.sum() / held.sum()),
                t0_capable_value_ratio=float(value[ok].sum() / max(value[held].sum(), 1e-12)))


# ----------------------------------------------------------------------------
# 主循环
# ----------------------------------------------------------------------------
def simulate_t0(data, days, previous, next_day, model, args, index_info=None, rep_cache=None):
    starts = BLOCK_STARTS
    restore_start = starts[-1]
    bpb = args.bars_per_block
    codes = sorted(data)
    n = len(codes)
    layout, columns = data.layout, feature_columns(model)
    cubes = DayCubes(data, codes)
    rng = np.random.default_rng(args.seed)
    weights = initial_weights(args, codes, index_info, rng)

    # ---- 建仓：底仓 = 权重 × 资金 × (1 - 现金比例)，免建仓费 ----
    cube_first_prior, present_first_prior = cubes.get(previous[0])
    cube_first, present_first = cubes.get(days[0])
    eligible, _ = input_at(layout, cube_first_prior, present_first_prior, cube_first, present_first, 0, columns)
    if not len(eligible):
        raise ValueError('首日之前缺少完整的前一日 49 根 bar 历史数据')
    mark = np.full(n, np.nan)
    first_close = cube_first_prior[:, CLOSE_BAR, layout.close]
    valid_close = np.isfinite(first_close) & (first_close > 0)
    mark[valid_close] = first_close[valid_close]
    w0 = np.zeros(n)
    if weights[eligible].sum() <= 0:
        raise ValueError('首日有效股票池未覆盖任何基准成分')
    w0[eligible] = weights[eligible] / weights[eligible].sum()
    initial = args.initial_cash
    base = floor_lots(np.divide(initial * (1 - args.t0_cash_ratio) * w0, mark,
                                out=np.zeros(n), where=np.isfinite(mark) & (mark > 0)), args.lot_size)
    safe_mark = lambda: np.where(np.isfinite(mark), mark, 0.)
    cash = float(initial - base @ safe_mark())
    qty, sellable = base.copy(), base.copy()
    value = lambda: float(cash + qty @ safe_mark())
    prev_nav = value()
    index_base = index_info['closes'][previous[0]] if index_info is not None else None
    initial_tradable = tradable_stats(base, mark, args.t0_ratio, args.lot_size, prev_nav)

    daily, curve = [], []
    totals = dict(t0_fee=0., rebalance_fee=0., t0_buy=0., t0_sell=0., ledger_error=0., impact_cost=0.)
    part, guard = args.max_participation, args.restore_guard
    # 尾盘回转选项：force=1 最后一块强制完全回转；ratio 回转目标 = 底仓×ratio；rebase=1 收盘后目标成为次日底仓
    restore_force = bool(int(getattr(args, 'restore_force', 1)))
    restore_ratio = float(getattr(args, 'restore_ratio', 1.0))
    restore_rebase = bool(int(getattr(args, 'restore_rebase', 1)))
    if not (np.isfinite(restore_ratio) and restore_ratio >= 0):
        raise ValueError('restore_ratio 必须有限且 >= 0')
    # 回转目标文件：文件里有的交易日按文件，其余交易日按 底仓 × restore_ratio
    target_path = getattr(args, 'restore_target_file', '') or ''
    file_targets = read_restore_targets(target_path) if target_path else {}
    target_unit = getattr(args, 'restore_target_unit', 'weight')
    target_missing = getattr(args, 'restore_target_missing', 'zero')
    file_days_used = 0
    use_guard = part > 0 and guard > 0
    restore_vol_hist = []   # 近几日回补块成交量（股），收盘后才追加，次日使用
    block_pnl_sum = np.zeros(len(starts))
    limit_anomalies = []

    for day_index, (day, prior) in enumerate(zip(days, previous)):
        cube_prior, present_prior = cubes.get(prior)
        cube_day, present_day = cubes.get(day)
        if not present_day.any():
            raise ValueError(f'{day}: 整个股票池缺行情')
        sellable = qty.copy()                       # T+1：开盘解锁
        prev_close = mark.copy()
        dev_open = qty - base
        reset_date = index_info['rebalance_dates'].get(day) if index_info is not None else None
        rebalance_day = reset_date is not None
        actions = []                                # (块号, Δ股数, 成交价, 逐股费用)
        day_turn, day_fee, raw_out, rebalance_info = 0., 0., [], None
        restore_short = restore_liq_short = False
        capped_value = impact_day = 0.
        # 流动性保护：用过去 N 日（默认 5）回补块成交量的最小值，保守估计今天尾盘能回补多少（只用已知数据）
        if use_guard and not restore_vol_hist:
            restore_vol_hist.append(block_volume_shares(layout, cube_prior, restore_start, args.volume_multiplier))
        max_dev = (guard * part * np.min(restore_vol_hist[-args.guard_lookback:], axis=0)) if use_guard else None
        # 当日回转目标：文件给定时，开盘按昨收净值、昨收价换算成股数（只用已知信息），全天固定
        file_target = None
        if day in file_targets:
            file_target = file_restore_target(file_targets[day], codes, base, prev_nav, prev_close, target_unit,
                                              args.t0_cash_ratio, target_missing, args.lot_size)
            file_days_used += 1
        day_target = lambda: (file_target if file_target is not None
                              else restore_target_shares(base, restore_ratio, args.lot_size))

        for block_no, start in enumerate(starts):
            # 用已完成 bar 更新参考价（不看当前块）
            known = last_known_close(layout, cube_prior, cube_day, start)
            ok = np.isfinite(known) & (known > 0)
            mark[ok] = known[ok]
            ref = mark.copy()
            pre_nav = value()
            buy, sell = np.zeros(n), np.zeros(n)
            kind = 'hold'
            price, end_close, can_trade = block_quotes(layout, cube_day, start)
            target = day_target()   # 当日尾盘回转目标（默认 = 底仓）
            forced = restore_force and start == restore_start

            if rebalance_day and start == 0:
                kind = 'monthly_rebalance'
                weights = np.array([index_info['weights'][reset_date].get(c, 0.) for c in codes])
                buy, sell, target, coverage = rebalance_orders(qty, sellable, cash, ref, weights,
                                                               args.t0_cash_ratio, args.lot_size)
                rebalance_info = dict(snapshot_date=str(reset_date), coverage=coverage)
            elif start == restore_start:
                kind = 'restore'
                buy, sell = restore_orders(qty, sellable, target, np.isfinite(ref) & (ref > 0), args.lot_size)
            else:
                idx, x = input_at(layout, cube_prior, present_prior, cube_day, present_day, start, columns)
                keep = base[idx] > 0 if len(idx) else np.zeros(0, bool)
                sel = idx[keep]
                if len(sel):
                    kind = 'model'
                    states = dict(position_shares=qty[sel], sellable_shares=sellable[sel], cash=np.array([cash]))
                    rep = None
                    if rep_cache is not None:
                        selected, rep_all = rep_cache[(day, start)]
                        if selected != [codes[i] for i in idx]:
                            raise ValueError('多卡预计算与账户股票顺序不一致')
                        rep = rep_all[keep]
                    b, s, st = model_orders(model, x[keep], states, base[sel], ref[sel], start, args, rep=rep,
                                            max_dev=None if max_dev is None else max_dev[sel],
                                            restore_target=target[sel])
                    buy[sel], sell[sel] = b, s
                    raw_out.append(st['raw_out_ratio'])

            can_buy, can_sell = execution_permissions(layout, cube_day, start, price, can_trade,
                                                      args.limit_anomaly, limit_anomalies, day, block_no)
            if forced:
                # 强制完全回转：忽略涨跌停/无量掩码；块内无成交时按最新已知价成交
                ref_ok = np.isfinite(ref) & (ref > 0)
                price = np.where(can_trade, price, np.where(ref_ok, ref, np.nan))
                can_trade = np.isfinite(price) & (price > 0)
                can_buy = can_sell = np.ones(n, bool)
            exec_price = price
            if kind in ('model', 'restore'):
                # 流动性：单块成交 ≤ 参与率 × 块成交量；再按参与率加平方根冲击（买贵卖便宜）
                vol = block_volume_shares(layout, cube_day, start, args.volume_multiplier)
                buy0, sell0 = buy.copy(), sell.copy()
                if not forced:   # 强制回转不受参与率上限截断（冲击成本照算）
                    buy = liquidity_cap(buy, vol, part, args.lot_size)
                    sell = liquidity_cap(sell, vol, part, args.lot_size)
                safe_ref = np.where(np.isfinite(ref), ref, 0.)
                capped_value += float((buy0 - buy + sell0 - sell) @ safe_ref)
                if kind == 'restore':
                    restore_liq_short = bool(((buy0 - buy + sell0 - sell) > 1e-9).any())
                if args.impact_coef > 0:
                    exec_price, _ = impact_prices(price, buy, sell, vol, args.impact_coef)
            bought, sold, cash, fees = settle(qty, sellable, cash, buy, sell, exec_price, can_trade & can_buy,
                                              can_trade & can_sell, pre_nav, args.buy_cost, args.sell_cost,
                                              args.lot_size)
            qty = qty + bought - sold
            sellable = sellable - sold
            if cash < -1e-6 or (sellable < -1e-7).any() or (sellable > qty + 1e-7).any():
                raise RuntimeError('账户资金或T+1约束被破坏')
            cash, sellable = max(0., cash), np.maximum(sellable, 0.)
            fill = np.where(np.isfinite(exec_price), exec_price, 0.)
            vwap = np.where(np.isfinite(price), price, 0.)
            impact = float((bought + sold) @ np.abs(fill - vwap))
            impact_day += impact
            totals['impact_cost'] += impact
            traded_value = float(bought @ fill + sold @ fill)
            if kind == 'monthly_rebalance':
                totals['rebalance_fee'] += float(fees.sum())
                base = qty.copy()                    # 调仓后实际持仓 = 新底仓
                dev_open = np.zeros(n)               # 开盘偏离并入调仓
                rebalance_info.update(turnover=traded_value / pre_nav, fee=float(fees.sum()),
                                      target_gap_value=float(np.abs(qty - target) @ np.where(np.isfinite(ref), ref, 0.)))
                print(f'{day}: MONTHLY_REBALANCE snapshot={reset_date} coverage={coverage:.4%}', flush=True)
            else:
                actions.append((block_no, bought - sold, fill, fees))
                totals['t0_fee'] += float(fees.sum())
                totals['t0_buy'] += float(bought @ fill)
                totals['t0_sell'] += float(sold @ fill)
                day_turn += traded_value / pre_nav
                day_fee += float(fees.sum())
                if kind == 'restore':
                    restore_short = bool((buy[can_trade & can_buy] - bought[can_trade & can_buy] > 1e-9).any())
            valid = np.isfinite(end_close) & (end_close > 0)
            mark[valid] = end_close[valid]
            nav_now = value()
            dev_weight = float(np.abs(qty - base) @ safe_mark() / nav_now)
            curve.append(dict(date=str(day), block=block_no + 1, kind=kind, nav=nav_now / initial,
                              cash_weight=cash / nav_now, dev_weight=dev_weight,
                              turnover=traded_value / pre_nav, fee=float(fees.sum())))

        # ---- 收盘：双轨结算 ----
        close = safe_mark()
        pc = np.where(np.isfinite(prev_close), prev_close, 0.)
        step_pnl = np.zeros(len(starts))
        for block_no, delta, fill, fees in actions:
            step_pnl[block_no] += float((delta * (close - fill) - fees).sum())
        carry = float(dev_open @ (close - pc))
        t0_pnl = float(step_pnl.sum()) + carry
        nav = value()
        if not rebalance_day:
            # 恒等式：回转轨市值变化 == Σ动作收益 + 隔夜携带
            t0_value_close = cash + (qty - base) @ close
            t0_value_open = daily[-1]['_t0_value_close'] if daily else float(initial - base @ pc)
            err = abs(t0_value_close - t0_value_open - t0_pnl) / prev_nav
            totals['ledger_error'] = max(totals['ledger_error'], err)
            if err > 1e-8:
                raise RuntimeError(f'{day}: 双轨记账不平，相对误差 {err:.2e}')
        target = day_target()
        gap_mask = np.abs(qty - target) > 1e-6
        row = dict(date=str(day), nav=nav / initial,
                   total_return=nav / prev_nav - 1,
                   t0_return=t0_pnl / prev_nav,
                   carry_return=carry / prev_nav,
                   base_return=(nav - prev_nav - t0_pnl) / prev_nav,
                   benchmark_nav=(index_info['closes'][day] / index_base) if index_info is not None else None,
                   t0_turnover=day_turn, t0_fee=day_fee,
                   cash_weight=cash / nav,
                   close_gap_weight=float(np.abs(qty - target) @ close / nav),
                   restore_fail_stocks=int(gap_mask.sum()),
                   restore_cash_short=restore_short,
                   restore_liquidity_short=restore_liq_short,
                   liquidity_capped_value=capped_value / prev_nav,
                   impact_cost=impact_day / prev_nav,
                   raw_out_ratio=float(np.mean(raw_out)) if raw_out else None,
                   holding_stock_count=int((qty > 1e-12).sum()),
                   base_stock_count=int((base > 0).sum()),
                   block_t0_pnl_bp=(step_pnl / prev_nav * 1e4).round(4).tolist(),
                   monthly_rebalance=rebalance_info)
        if restore_rebase and (restore_ratio != 1.0 or file_target is not None):
            # 次日底仓 = 今日回转目标：(目标-旧底仓)×收盘价 从回转轨转入底仓轨，总净值不变
            base = target
        row['_t0_value_close'] = float(cash + (qty - base) @ close)
        if rebalance_day:
            row.update(tradable_stats(base, mark, args.t0_ratio, args.lot_size, nav))
        if use_guard:
            restore_vol_hist.append(block_volume_shares(layout, cube_day, restore_start, args.volume_multiplier))
            del restore_vol_hist[:-args.guard_lookback]
        block_pnl_sum += step_pnl / prev_nav
        daily.append(row)
        prev_nav = nav
        print(f'{day}: NAV={row["nav"]:.6f} T0={row["t0_return"] * 1e4:.2f}bp TURN={day_turn:.2%} '
              f'GAP={row["close_gap_weight"]:.3%} FAIL={row["restore_fail_stocks"]}', flush=True)

    for row in daily:
        row.pop('_t0_value_close')
    summary = summarize_daily(daily, len(starts), block_pnl_sum / len(daily))
    summary.update(initial_tradable, total_t0_fee=totals['t0_fee'], total_rebalance_fee=totals['rebalance_fee'],
                   total_t0_buy=totals['t0_buy'], total_t0_sell=totals['t0_sell'],
                   ledger_error=totals['ledger_error'], limit_anomaly_records=len(limit_anomalies),
                   total_impact_cost=totals['impact_cost'],
                   restore_liquidity_short_days=int(sum(r['restore_liquidity_short'] for r in daily)),
                   average_daily_liquidity_capped_value=float(np.mean([r['liquidity_capped_value'] for r in daily])),
                   average_daily_impact_cost_bp=float(np.mean([r['impact_cost'] for r in daily]) * 1e4))
    settings = dict(strategy='t0', bars_per_block=bpb, blocks_per_day=len(starts),
                    decision_blocks_per_day=len(starts) - 1, restore_block=len(starts),
                    t0_ratio=args.t0_ratio, t0_cash_ratio=args.t0_cash_ratio, lot_size=args.lot_size,
                    fractional_shares=args.lot_size == 0, execution=f"block volume-weighted raw bar VWAP ({getattr(args, 'vwap_field', 'f_p_avg')})",
                    max_participation=part, restore_guard=guard, impact_coef=args.impact_coef,
                    restore_force=restore_force, restore_ratio=restore_ratio, restore_rebase=restore_rebase,
                    restore_target_file=target_path, restore_target_unit=target_unit,
                    restore_target_missing=target_missing, restore_target_file_days=file_days_used,
                    volume_multiplier=args.volume_multiplier,
                    liquidity_scope='T0 model orders and end-of-day restore; monthly rebalance uncapped',
                    benchmark_base_date=str(previous[0]))
    return dict(summary=summary, settings=settings, daily=daily, curve=curve, limit_anomalies=limit_anomalies,
                positions={c: dict(units=float(qty[i]), base_units=float(base[i]))
                           for i, c in enumerate(codes) if qty[i] > 1e-12 or base[i] > 0}, cash=cash)


def _ir(x):
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.
    return float(x.mean() / sd * np.sqrt(252)) if sd > 1e-12 else None


def summarize_daily(daily, blocks, block_pnl_mean):
    t0 = np.array([r['t0_return'] for r in daily])
    total = np.array([r['total_return'] for r in daily])
    base = np.array([r['base_return'] for r in daily])
    nav = np.r_[1., np.cumprod(1 + total)]
    out = dict(trading_days=len(daily),
               t0_cumulative_return=float(np.prod(1 + t0) - 1), t0_mean_daily_bp=float(t0.mean() * 1e4),
               t0_ir=_ir(t0), t0_win_rate=float((t0 > 0).mean()),
               t0_max_drawdown=float((1 - np.cumprod(1 + t0) / np.maximum.accumulate(np.cumprod(1 + t0))).max()),
               total_return=float(nav[-1] - 1), base_track_return=float(np.prod(1 + base) - 1),
               sharpe=_ir(total), max_drawdown=float((1 - nav / np.maximum.accumulate(nav)).max()),
               average_daily_t0_turnover=float(np.mean([r['t0_turnover'] for r in daily])),
               average_close_gap_weight=float(np.mean([r['close_gap_weight'] for r in daily])),
               average_restore_fail_stocks=float(np.mean([r['restore_fail_stocks'] for r in daily])),
               restore_cash_short_days=int(sum(r['restore_cash_short'] for r in daily)),
               average_cash_weight=float(np.mean([r['cash_weight'] for r in daily])),
               average_block_t0_pnl_bp=(np.asarray(block_pnl_mean) * 1e4).round(4).tolist())
    if daily[0]['benchmark_nav'] is not None:
        bn = np.r_[1., [r['benchmark_nav'] for r in daily]]
        br = bn[1:] / bn[:-1] - 1
        out.update(benchmark_return=float(bn[-1] - 1), excess_vs_index=float(nav[-1] / bn[-1] - 1),
                   ir_vs_index=_ir(total - br))
    return out


def main():
    p = argparse.ArgumentParser(description='T0 日内回转回测（固定底仓 + 逐块偏离 + 尾盘强制回补）')
    p.add_argument('--data-root', default=DEFAULT_ROOT, help='Level2 5 分钟 mmap 数据根目录')
    p.add_argument('--vwap-field', default='f_p_avg', help='撮合用的逐 bar 不复权 VWAP 字段；须与训练一致')
    p.add_argument('--missing-bars', choices=['mask', 'error'], default='mask',
                   help='股票日不足 49 根 bar：mask 保留缺口(NaN)，error 直接报错')
    p.add_argument('--verbose-data', action='store_true')
    p.add_argument('--calendar', default='/data/raw_generated_data/tushare_data/cfg/calendar.json')
    p.add_argument('--model', required=True)
    p.add_argument('--model-class', default=DEFAULT_MODEL_CLASS)
    p.add_argument('--model-root', default='')
    p.add_argument('--model-args', default='')
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--end', type=int, required=True)
    dev = p.add_mutually_exclusive_group()
    dev.add_argument('--GPU', type=parse_gpu_ids, default=None, help='0 或 0,1,2；-1 表示 CPU')
    dev.add_argument('--device', default=None)
    p.add_argument('--exclude-bj', '--exclude_bj', type=int, choices=[0, 1], default=1)
    p.add_argument('--benchmark', choices=['zz1000', 'equal', 'random'], default='zz1000')
    p.add_argument('--index-file', default='/data/indexData/zz1000.json')
    p.add_argument('--index-weights', default='/data/indexData/zz1000stock.json')
    p.add_argument('--limit-anomaly', choices=['block', 'error'], default='block')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--initial-cash', type=float, default=20_000_000.)
    p.add_argument('--buy-cost', type=float, default=0.0005)
    p.add_argument('--sell-cost', type=float, default=0.001)
    p.add_argument('--t0-ratio', dest='t0_ratio', type=float, default=None, help='默认读 .basepm（训练值）')
    p.add_argument('--t0-cash-ratio', dest='t0_cash_ratio', type=float, default=None, help='默认读 .basepm')
    p.add_argument('--bars-per-block', dest='bars_per_block', type=int, default=None, help='默认读 .basepm')
    p.add_argument('--lot-size', dest='lot_size', type=int, choices=[100, 0], default=100,
                   help='100=整手（实盘口径）；0=连续股数（训练口径，用于对账）')
    p.add_argument('--max-participation', type=float, default=0.10,
                   help='T0/回补单块成交上限 = 该比例 × 块成交量；0 关闭')
    p.add_argument('--restore-guard', type=float, default=1.0,
                   help='单票偏离上限 = 系数 × 参与率 × 过去 N 日回补块成交量最小值，防止开了补不回；0 关闭')
    p.add_argument('--guard-lookback', type=int, default=5,
                   help='回补保护用过去几日回补块成交量的最小值估计尾盘容量')
    p.add_argument('--impact-coef', type=float, default=0.001,
                   help='平方根冲击系数 c：成交价偏移 c×sqrt(成交量/块成交量)，默认 10bp×sqrt(参与率)；0 关闭')
    p.add_argument('--volume-multiplier', type=float, default=1.,
                   help='f_v_trd_vol 单位换算成股；mmap 数据的成交量本来就是股，默认 1')
    p.add_argument('--restore-force', dest='restore_force', type=int, choices=[0, 1], default=1,
                   help='1=最后一块强制完全回转（忽略涨跌停/无量/参与率上限）；0=原逻辑，可能留收盘缺口')
    p.add_argument('--restore-ratio', dest='restore_ratio', type=float, default=1.0,
                   help='尾盘回转目标 = 底仓 × 该比例（按整手四舍五入）；1.0 = 回到底仓（原逻辑）')
    p.add_argument('--restore-rebase', dest='restore_rebase', type=int, choices=[0, 1], default=1,
                   help='1=收盘后回转目标成为次日底仓；0=底仓不变')
    p.add_argument('--restore-target-file', dest='restore_target_file', default='',
                   help='逐日逐股回转目标 JSON {"YYYYMMDD": {"600000.SH": 值}}；文件里没有的交易日按 --restore-ratio')
    p.add_argument('--restore-target-unit', dest='restore_target_unit', choices=['weight', 'shares'], default='weight',
                   help='weight=目标权重（×昨收净值×(1-现金比例)/昨收价 换算股数）；shares=目标股数')
    p.add_argument('--restore-target-missing', dest='restore_target_missing', choices=['zero', 'base'], default='zero',
                   help='文件当日未列出的股票：zero=目标 0（文件是完整目标组合）；base=保持底仓')
    p.add_argument('--allow-unrestorable-buy', action='store_true',
                   help='关闭"反T超出部分须当日可卖"的保护（默认开启，仅月末调仓日会生效）')
    p.add_argument('--output', default='t0_result.json')
    args = p.parse_args()
    if not (args.start <= args.end and args.initial_cash > 0 and 0 <= args.buy_cost < 1 and 0 <= args.sell_cost < 1):
        p.error('日期、资金或成本参数不合法')
    days, previous, following = read_calendar(args.calendar, args.start, args.end)
    index_info = read_index_files(args, days, previous)
    import torch
    configure_devices(args, torch)
    model = load_t0_model(args)
    set_block_size(args.bars_per_block)
    print(f'T0设置: bars_per_block={args.bars_per_block} t0_ratio={args.t0_ratio} '
          f'cash_ratio={args.t0_cash_ratio} lot={args.lot_size}', flush=True)
    data = load_market(args.data_root, previous[0], following, bool(args.exclude_bj), args.missing_bars,
                       args.vwap_field, args.verbose_data)
    print(f'读取完成: {len(data)}只股票，{len(days)}个交易日', flush=True)
    cache = None
    if len(args.gpu_ids) > 1:
        model.cpu()
        torch.cuda.empty_cache()
        cache = precompute_representations(args, days, previous)
        model.to(args.device).eval()
    result = simulate_t0(data, days, previous, following, model, args, index_info, rep_cache=cache)
    result['settings'].update({k: v for k, v in vars(args).items() if k not in result['settings']})
    result['settings']['model'] = str(Path(args.model).resolve())
    dest = Path('./output') / Path(args.output).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result['summary'], ensure_ascii=False, indent=2))
    print(f'结果: {dest}')


if __name__ == '__main__':
    main()
