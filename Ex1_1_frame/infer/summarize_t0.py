"""汇总 backtest_t0.py 的分年结果：python summarize_t0.py --input-dir ./output --output-dir ./output

只接受 settings.strategy == 't0' 的结果；输出 summary_t0.csv / summary_t0.md。
总行把各年日收益按时间顺序复利拼接（各年是独立初始化账户，不是一次连续持仓）。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def ir(x):
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.
    return float(x.mean() / sd * np.sqrt(252)) if sd > 1e-12 else float('nan')


def metrics(daily):
    t0 = np.array([r['t0_return'] for r in daily])
    total = np.array([r['total_return'] for r in daily])
    base = np.array([r['base_return'] for r in daily])
    t0_nav = np.cumprod(1 + t0)
    nav = np.r_[1., np.cumprod(1 + total)]
    row = dict(interval=f"{daily[0]['date']}~{daily[-1]['date']}", days=len(daily),
               t0_cum=t0_nav[-1] - 1, t0_bp=t0.mean() * 1e4, t0_ir=ir(t0), t0_win=(t0 > 0).mean(),
               t0_mdd=float((1 - t0_nav / np.maximum.accumulate(t0_nav)).max()),
               total=nav[-1] - 1, base=np.prod(1 + base) - 1,
               mdd=float((1 - nav / np.maximum.accumulate(nav)).max()),
               turnover=np.mean([r['t0_turnover'] for r in daily]),
               gap=np.mean([r['close_gap_weight'] for r in daily]),
               fail=np.mean([r['restore_fail_stocks'] for r in daily]),
               cash=np.mean([r['cash_weight'] for r in daily]),
               impact_bp=np.mean([r.get('impact_cost', 0.) for r in daily]) * 1e4,
               capped=np.mean([r.get('liquidity_capped_value', 0.) for r in daily]),
               liq_short=int(sum(bool(r.get('restore_liquidity_short')) for r in daily)))
    if all(r.get('benchmark_r') is not None for r in daily):
        br = np.array([r['benchmark_r'] for r in daily])
        row.update(index=np.prod(1 + br) - 1, excess=nav[-1] / np.prod(1 + br) - 1, ir_index=ir(total - br))
    return row


HEAD = [('interval', '区间'), ('t0_cum', 'T0累计收益'), ('t0_bp', 'T0日均(bp)'), ('t0_ir', 'T0 IR'),
        ('t0_win', 'T0日胜率'), ('t0_mdd', 'T0最大回撤'), ('total', '账户累计'), ('base', '底仓轨累计'),
        ('index', '中证1000'), ('excess', '相对指数超额'), ('ir_index', '相对指数IR'), ('mdd', '账户最大回撤'),
        ('turnover', 'T0日均双边换手'), ('gap', '收盘缺口'), ('fail', '日均回补失败股数'), ('cash', '平均现金比'),
        ('impact_bp', '冲击成本(bp/日)'), ('capped', '参与率截断金额/净值'), ('liq_short', '回补受流动性限制天数')]
PCT = {'capped', 't0_cum', 't0_win', 't0_mdd', 'total', 'base', 'index', 'excess', 'mdd', 'turnover', 'gap', 'cash'}


def fmt(k, v):
    if isinstance(v, (str, int)) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '—'
    return f'{v:.3%}' if k in PCT else f'{v:.3g}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-dir', default='./output')
    p.add_argument('--output-dir', default='./output')
    p.add_argument('--pattern', default='result_*.json')
    a = p.parse_args()
    rows, all_daily, model = [], [], None
    for path in sorted(Path(a.input_dir).glob(a.pattern)):
        r = json.loads(path.read_text(encoding='utf-8'))
        if r.get('settings', {}).get('strategy') != 't0':
            print(f'跳过非T0结果: {path.name}')
            continue
        daily = r['daily']
        prev = 1.
        for d in daily:   # 指数净值 → 日收益
            bn = d.get('benchmark_nav')
            d['benchmark_r'] = None if bn is None else bn / prev - 1
            prev = bn if bn is not None else prev
        rows.append(metrics(daily))
        all_daily += daily
        model = r['settings'].get('model', model)
    if not rows:
        raise SystemExit('没有找到 T0 回测结果')
    all_daily.sort(key=lambda d: d['date'])
    total = metrics(all_daily)
    total['interval'] += '（分年复利拼接）'
    rows.append(total)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'summary_t0.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow([h for _, h in HEAD])
        for r in rows:
            w.writerow([fmt(k, r.get(k)) for k, _ in HEAD])
    lines = [f'# T0 回测汇总｜模型：{model}', '', '| ' + ' | '.join(h for _, h in HEAD) + ' |',
             '|' + '---|' * len(HEAD)]
    lines += ['| ' + ' | '.join(fmt(k, r.get(k)) for k, _ in HEAD) + ' |' for r in rows]
    lines += ['', '- T0收益 = 回转轨当日盈亏 / 昨收总净值（与训练 daily_t0_returns 同口径）；底仓轨 = 账户收益 − T0收益（含月末调仓费用）。',
              '- 收盘缺口 = 收盘时 |持股−底仓| 市值 / 净值；封板或尾盘成交量不足无法回补时 > 0。',
              '- 冲击成本已计入 T0 收益；参与率截断 = 因单块成交量上限而未成交的订单金额（按参考价）。']
    (out / 'summary_t0.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
