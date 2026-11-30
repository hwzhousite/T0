"""T0 回测下单与撮合（仅回测使用，不改训练模块）。

- t0_orders      : 模型 target_dev → 目标股数 base×(1+r×dev) → 买卖股数（可按 100 股向下取整）
- restore_orders : 尾盘强制回补，把持仓拉回底仓
- settle         : 先卖后买、含费现金预算等比缩减；lot_size=100 用本文件的整手撮合（原 whole_lot_execution.py），
                   lot_size=0 用训练模块 pm_model_t0_v1 的连续股数撮合（用于和训练口径对账）

取整只会让成交量变小（朝目标方向向下取整），所以持仓始终在 [base(1-r), base(1+r)] 内。
"""
import numpy as np
import torch


def floor_lots(shares, lot_size):
    """lot_size>0 时按整手向下取整；0 表示连续股数。支持 numpy 与 torch。"""
    if torch.is_tensor(shares):
        shares = shares.clamp_min(0)
        return torch.floor(shares / lot_size) * lot_size if lot_size > 0 else shares
    shares = np.maximum(shares, 0.)
    return np.floor(shares / lot_size + 1e-9) * lot_size if lot_size > 0 else shares


def account_value(states, price):
    return states['cash'] + (states['position_shares'] * price).sum(1, keepdim=True)


def _check(states, base, ref):
    q, sellable = states['position_shares'], states['sellable_shares']
    if base.shape != ref.shape or q.shape != ref.shape or sellable.shape != ref.shape:
        raise ValueError('T0订单输入shape不一致')
    if not bool((torch.isfinite(ref) & (ref > 0)).all()):
        raise ValueError('参考价必须为正')
    if not bool((torch.isfinite(q) & torch.isfinite(sellable) & (q >= sellable - 1e-7) & (sellable >= 0)).all()):
        raise ValueError('持股/可卖股数非法')


def t0_orders(states, base_shares, target_dev, reference_price, t0_ratio, lot_size, restorable_only=True,
              max_dev_shares=None, restore_target=None):
    """目标股数 = 底仓 × (1 + r × dev)；卖出受可卖股数（T+1）限制。

    restorable_only：反T 买入后超出底仓的部分，必须能用当日剩余可卖股数在尾盘卖掉，
    即 持股 + 买入 - 底仓 ≤ 可卖。正常交易日不受影响（开盘可卖 = 底仓 ≥ r×底仓）；
    只在月末调仓当天、新买入的底仓尚不可卖时生效，避免必然回补失败。训练里没有这条约束。

    max_dev_shares：流动性保护，单票偏离股数上限（[B,M]，通常 = 参与率 × 预估尾盘回补块成交量）。
    目标被截到 [base - L, base + L]，只限制"开新偏离"，朝底仓方向的回转不受影响。

    restore_target：尾盘回转目标股数（默认 = 底仓）；restorable_only 按它检查 持股 + 买入 - 目标 ≤ 可卖。
    """
    ref = reference_price.double()
    base = base_shares.double()
    dev = target_dev.double()
    _check(states, base, ref)
    if dev.shape != ref.shape or not bool((torch.isfinite(dev) & (dev >= -1) & (dev <= 1)).all()):
        raise ValueError('target_dev 必须有限且在 [-1,1]')
    q, sellable = states['position_shares'].double(), states['sellable_shares'].double()
    target = base * (1.0 + t0_ratio * dev)
    if max_dev_shares is not None:
        limit = torch.minimum(max_dev_shares.double().clamp_min(0), t0_ratio * base)
        target = torch.minimum(torch.maximum(target, base - limit), base + limit)
    sell = floor_lots(torch.minimum(torch.relu(q - target), sellable), lot_size)
    buy = torch.relu(target - q)
    if restorable_only:
        goal = base if restore_target is None else restore_target.double()
        buy = torch.minimum(buy, torch.relu(sellable - sell + goal - q))
    buy = floor_lots(buy, lot_size)
    return dict(order_buy_shares=buy, order_sell_shares=sell, target_shares=target,
                decision_value=account_value(states, ref))


def round_lots(shares, lot_size):
    """按整手四舍五入（用于回转目标股数）；lot_size=0 不取整。"""
    shares = np.maximum(np.asarray(shares, dtype=np.float64), 0.)
    return np.round(shares / lot_size) * lot_size if lot_size > 0 else shares


def restore_target_shares(base_shares, ratio, lot_size):
    """尾盘回转目标股数 = 底仓 × ratio（按整手四舍五入）；ratio=1 时就是底仓本身。"""
    return base_shares.copy() if ratio == 1.0 else round_lots(base_shares * ratio, lot_size)


def restore_orders(qty, sellable, base_shares, tradable, lot_size):
    """numpy 版尾盘回补：缺多少买多少、多多少卖多少（受可卖限制）；无有效价格的股票不下单。
    base_shares 传回转目标股数即可回到任意给定仓位。"""
    buy = floor_lots(np.where(tradable, np.maximum(base_shares - qty, 0.), 0.), lot_size)
    sell = floor_lots(np.where(tradable, np.minimum(np.maximum(qty - base_shares, 0.), sellable), 0.), lot_size)
    return buy, sell


def simulate_whole_lot(share_states, orders, execution_price, can_buy=None, can_sell=None,
                       buy_cost=0.0005, sell_cost=0.0010, lot_size=100):
    """整手撮合（原 whole_lot_execution.simulate_execution 的股数指令分支）。

    1. 先成交卖单（受可卖股数限制，按整手向下取整），所得扣费后进现金；
    2. 买单总额（含费）超过现金时按同一比例缩减，再按整手向下取整；
    3. 被涨跌停/停牌掩码屏蔽的订单不成交。
    """
    states = share_states
    fill = execution_price.to(torch.float64)
    if not (0 <= buy_cost < 1 and 0 <= sell_cost < 1):
        raise ValueError('invalid cost rates')
    if not bool((torch.isfinite(fill) & (fill > 0)).all()):
        raise ValueError('execution_price must contain positive finite raw prices')
    q = states['position_shares']
    buy, sell = orders['order_buy_shares'], orders['order_sell_shares']
    if can_buy is not None:
        buy = torch.where(can_buy.bool(), buy, torch.zeros_like(buy))
    if can_sell is not None:
        sell = torch.where(can_sell.bool(), sell, torch.zeros_like(sell))
    if not bool((torch.isfinite(states['cash']) & (states['cash'] >= 0)).all()):
        raise ValueError('Execution requires finite nonnegative starting cash')
    sell = floor_lots(torch.minimum(sell, states['sellable_shares']), lot_size)
    sell_amount = sell * fill
    sell_fee = sell_amount.sum(1, keepdim=True) * sell_cost
    cash_after_sell = states['cash'] + sell_amount.sum(1, keepdim=True) - sell_fee
    required_cash = (buy * fill).sum(1, keepdim=True) * (1 + buy_cost)
    buy_scale = (cash_after_sell / required_cash.clamp_min(1e-12)).clamp(0, 1)
    buy = floor_lots(buy * buy_scale, lot_size)
    buy_amount = buy * fill
    buy_fee = buy_amount.sum(1, keepdim=True) * buy_cost
    cash_after = cash_after_sell - buy_amount.sum(1, keepdim=True) - buy_fee
    tolerance = 32 * torch.finfo(cash_after.dtype).eps * cash_after_sell.abs().clamp_min(1)
    if not bool((torch.isfinite(cash_after) & (cash_after >= -tolerance)).all()):
        raise ValueError('Buy fills exceeded available cash')
    cash_after = cash_after.clamp_min(0)
    value_after = cash_after + ((q + buy - sell) * fill).sum(1, keepdim=True)
    if not bool((torch.isfinite(value_after) & (value_after > 0)).all()):
        raise ValueError('Nonpositive/nonfinite post-fill NAV')
    return {**orders, 'buy_shares': buy, 'sell_shares': sell, 'cash_after': cash_after,
            'buy_scale': buy_scale.squeeze(1), 'value_after': value_after}


def settle(qty, sellable, cash, buy, sell, price, can_buy, can_sell, nav, buy_cost, sell_cost, lot_size):
    """撮合一批股数订单，返回 (实际买入, 实际卖出, 成交后现金, 逐股费用)。"""
    if lot_size == 100:
        simulate = simulate_whole_lot
    elif lot_size == 0:
        from pmdayV2.pm_model_t0_v1 import simulate_execution as simulate
    else:
        raise ValueError('lot_size 只支持 100 或 0')
    tensor = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64)).unsqueeze(0)
    valid = np.isfinite(price) & (price > 0)
    safe = np.where(valid, price, 1.)   # 占位价只为满足正价检查，被掩码的股票不成交
    states = dict(position_shares=tensor(qty), sellable_shares=tensor(sellable), cash=tensor([cash]))
    orders = dict(order_buy_shares=tensor(buy), order_sell_shares=tensor(sell), decision_value=tensor([nav]))
    with torch.no_grad():
        info = simulate(states, orders, tensor(safe),
                                         can_buy=torch.as_tensor(can_buy & valid).unsqueeze(0),
                                         can_sell=torch.as_tensor(can_sell & valid).unsqueeze(0),
                                         buy_cost=buy_cost, sell_cost=sell_cost)
    bought, sold = info['buy_shares'][0].numpy().copy(), info['sell_shares'][0].numpy().copy()
    fees = bought * safe * buy_cost + sold * safe * sell_cost
    cash_after = float(info['cash_after'].item())
    expected = cash + float(sold @ safe) - float(bought @ safe) - float(fees.sum())
    if not np.isclose(cash_after, expected, atol=max(1e-6, abs(nav) * 1e-12), rtol=0):
        raise RuntimeError('现金变化与成交金额/手续费不一致')
    return bought, sold, cash_after, fees


def liquidity_cap(orders, block_volume_shares, participation, lot_size):
    """单块成交不超过 参与率 × 该块成交量（股）；返回截断后的订单。participation<=0 表示不限制。"""
    if participation <= 0:
        return orders
    cap = floor_lots(participation * np.nan_to_num(block_volume_shares, nan=0.), lot_size)
    return np.minimum(orders, cap)


def impact_prices(price, buy, sell, block_volume_shares, impact_coef):
    """平方根冲击：买价 × (1 + c·sqrt(Q/V))、卖价 × (1 - c·sqrt(Q/V))。返回 (成交价, 冲击比例)。"""
    q = np.maximum(buy, sell)
    vol = np.nan_to_num(block_volume_shares, nan=0.)
    part = np.divide(q, vol, out=np.zeros_like(q, dtype=float), where=vol > 0)
    impact = impact_coef * np.sqrt(np.clip(part, 0., 1.))
    sign = np.where(buy > 0, 1., np.where(sell > 0, -1., 0.))
    return price * (1 + sign * impact), impact
