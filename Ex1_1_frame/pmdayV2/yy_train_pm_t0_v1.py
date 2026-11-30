"""
yy_train_pm_t0.py —— 5 分钟级 T0 日内回转训练脚本（PyTorch Lightning）

在原 yy_train_pm_v2.py 基础上改写：
    【原逻辑】 原逻辑，仅加注释
    【T0修改】 为日内回转改动的部分
    【T0新增】 新增部分

一个 episode 的流程（每个样本 = 一个随机底仓 + 若干交易日的 5 分钟行情）：

    数据：Level2 mmap，每日 49 根 bar（第 0 根只供观测，第 1..48 根可交易），121 个通道，Float64
    day 0            : 历史日，只用于提供第一步决策的输入（前一日完整 49 根 bar）和初始估值
    day 1..N         : 交易日，默认 bars_per_block=1 → 每根 5 分钟交易 bar 一步，共 48 步
        第 0..46 步  : 模型看 前一日 49 根 + 当日已完成的 bar → raw_dev → STE 截断 → 下单 → 本 bar VWAP 成交
        第 47 步     : 强制回补（最后一根 bar，含收盘集合竞价），不调用模型，回转轨回到纯现金
        收盘         : 双轨结算
                         底仓轨  base × P，不动，作为基准
                         回转轨  Σ 每笔动作 [Δ股数 × (收盘价 - 成交价) - 费用] + 隔夜携带
                       回转轨盈亏 / 昨收总净值 = 当日 T0 收益（= 相对底仓的超额）

每天最后一步强制完全回转（不受涨跌停/无量限制），收盘后回转轨只剩现金，所以
    超额现金 = 期末现金 - 期初现金 = Σ 每日回转轨盈亏（基准 = 持有底仓不交易，不产生现金）

损失 = -( 日均超额现金(bp，占期初净值)                  （扣除整形成本、涨跌停强制成交惩罚）
          - downside_lambda × 日超额现金的下行波动(bp)    （默认 0 关闭）
          - bound_lambda    × 平均越界软惩罚 )           （raw_dev 超出 [-1,1] 的平方，配合 STE）
"""
import copy
import os.path
import platform
import random
import time
from argparse import Namespace
import sys
import numpy as np

sys.path.append('../')
import torch
import torch.nn.functional as F
from torch import optim
from common_module import yy_common as CM
import yy_param_t0_v1 as PM
from torchinfo import summary
import pytorch_lightning as pl
from pm_model_t0_v1 import (
    PortfolioModel_T0, account_value, initialize_share_account,
    update_state_after_trade, reset_sellable_at_new_day,
    generate_t0_orders, generate_restore_orders, simulate_execution,
    split_tracks, action_pnl_to_close, share_bound_violation, soft_bound_penalty,
    t0_shaping_costs,
)
from common_module.daily_price_limits import DatasetPriceLimits, limit_execution_masks
from common_module.execution_prices import aggregate_vwap
from common_module.reader_tools_V12 import DataReader
from common_module.trading_clock import (
    DATA_BARS_PER_DAY, FIRST_TRADING_BAR, TRADING_BARS_PER_DAY, decision_window,
)


def set_seed(args):
    """按当前毫秒时间设随机种子（每次运行不同，不可复现）。"""
    current_time = int(time.time() * 1000) % (2 ** 31)
    random.seed(current_time)
    np.random.seed(current_time + 1)
    torch.manual_seed(current_time + 2)
    if args.useGPU:
        torch.cuda.manual_seed(current_time + 3)
        if args.multi_device:
            torch.cuda.manual_seed_all(current_time + 4)  # if you are using multi-GPU.


class LightningModel_PM(pl.LightningModule):
    def __init__(self, args: Namespace):
        super().__init__()
        self.optimizer = None
        self.args = args
        self.model = PortfolioModel_T0(args)
        self.try_reload_model()

        # 【mmap】涨跌停价直接取自数据集逐 bar 的 f_p_limit_up / f_p_limit_down（不复权价，无需外部文件）：
        # 涨停禁买、跌停禁卖，只作用于成交，不筛股票池
        self.price_limits = DatasetPriceLimits(args.src_field_list)
        if self.global_rank == 0:
            print('[训练涨跌停] 使用数据集逐 bar 限价；涨停禁买、跌停禁卖；仅作用于成交，不筛股票池', flush=True)

        if self.global_rank == 0:
            if not CM.mark_tmp('check', args.mark):
                CM.mark_tmp('create', args.mark)
                self.model_info = CM.summary_train_info(args, verbose=True)
                summary(self.model, depth=3)

        # 自定义早停：验证 loss 越小越好
        self.stop_checker = CM.EarlyStoppingV2(target_name=['loss'],
                                               target_type=['min'],
                                               patience=args.patience, verbose=False, save_path=args.save_path,
                                               mark=args.mark, save_every_epoch=True, save_every_better=False)
        self.epoch_no_better_count = 0

        # ---------------- 训练集读取器 ----------------
        reader_args = Namespace()
        reader_args.data_name = self.args.dataset_name
        reader_args.data_root = self.args.data_root
        reader_args.scaler_info_path = self.args.scaler_info_path
        reader_args.batch_size = self.args.batch_size
        # 历史日 + episode_len 个交易日；T0 当日回补，不需要次日行情
        reader_args.L = self.args.episode_len + 1
        reader_args.sicount = self.args.M
        reader_args.all_stocks = getattr(self.args, 'all_stocks', False)
        reader_args.day_bar_shape = True   # 样本 [M, L, 49, 121]
        reader_args.shuffle = True
        reader_args.num_workers = self.args.num_workers
        reader_args.stride = self.args.stride
        self.train_reader_args = reader_args
        self.train_combine_data_reader = DataReader.create_data_reader(reader_args)

        # ---------------- 验证集读取器 ----------------
        reader_args_v = copy.deepcopy(reader_args)
        reader_args_v.stride = self.args.valid_stride
        reader_args_v.shuffle = False   # 验证集不打乱：结果可复现，DDP 下 Lightning 的 DistributedSampler 也随之 shuffle=False
        # reader_args_v.sicount = self.args.val_M
        # reader_args_v.batch_size = self.args.val_B
        self.valid_reader_args = reader_args_v
        self.valid_combine_data_reader = DataReader.create_data_reader(reader_args_v)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        """样本 [B,M,D,49,121] Float64 体积很大：留在 CPU，forward_an_episode 按交易日搬到设备。"""
        return batch

    def try_reload_model(self):
        """从 loadcheck 或 save_path/{mark}.pth 加载参数（严格匹配）。"""
        load_path = None
        if self.args.loadcheck != '' and os.path.exists(self.args.loadcheck):
            load_path = self.args.loadcheck
        else:
            save_path = os.path.join(self.args.save_path, f"{self.args.mark}.pth")
            if os.path.exists(save_path):
                load_path = save_path
        if load_path is not None:
            state_dict_pre = torch.load(load_path, map_location='cpu', weights_only=True)
            state_dict_pre = CM.remove_module_prefix(state_dict_pre)
            # 【T0修改】T0 模型没有 budget_head / sell_head，只有 t0_head；
            # 旧 checkpoint 的状态编码器输入维度也不同（3→5、3→4），不能直接加载。
            if not any(k.startswith('t0_head.') for k in state_dict_pre):
                raise ValueError('checkpoint 不含 t0_head；旧模型请用新 mark 从头训练，'
                                 '或只迁移 representation_si.* 的权重（strict=False）')
            bad = [k for k, v in state_dict_pre.items()
                   if torch.is_tensor(v) and v.is_floating_point() and not bool(torch.isfinite(v).all())]
            if bad:
                raise ValueError(f'checkpoint {load_path} 含 NaN/Inf 参数（{len(bad)} 个张量，如 {bad[:3]}）；'
                                 f'请删除该文件或换 --mark 从头训练')
            loadret = self.model.load_state_dict(state_dict_pre, strict=True)
            print(f"{CM.timestr()}****模型参数加载成功:{load_path}****{loadret}")

    def forward_an_episode(self, src_data):
        """
        【T0修改】跑完一个 episode 并返回 loss：逐 bar 决策 + 第 47 步强制回补 + 双轨记账。

        ==================================================================
        一、一句话
        ==================================================================
        给每个样本一份随机底仓，在 N 个交易日里每天按 5 分钟 bar 做 47 次回转决策、
        第 48 根 bar 强制回补；收盘时用双轨记账算出当天 T0 收益；
        N 天 T0 收益的 IR 减去缺口惩罚和越界惩罚，取负作为 loss。

            准备 → 建仓 → for 每天:
                             开盘：重置可卖、记开盘状态
                             for 每步(48):
                                 决策(0..46) 或 强制回补(47)
                                 撮合 → 记一笔动作 → 更新账户 → 诊断
                             收盘：双轨结算、恒等式校验、记缺口
                       → 目标函数 → 指标/明细 → return loss

        ==================================================================
        二、输入
        ==================================================================
        src_data: [B, M, D, 49, C]  Float64，留在 CPU，按交易日搬到设备
            B  样本数；M 股票数；
            49 每日 5 分钟 bar：第 0 根只供观测（开盘前），第 1..48 根是可交易的连续竞价 bar；
            C  121 个原始通道（见 yy_param_t0.src_field_list）
            D  = episode_len + 1：
                 第 0 天        历史日，只提供第一步决策的输入和建仓价
                 第 1..N 天     交易日
        每个交易日用 float64 做撮合/记账（逐 bar 不复权 VWAP f_p_avg 按成交量聚合成成交价、
        不复权收盘价 f_p_close、逐 bar 涨跌停价）；同一天的 fp32 副本只喂模型。

        ==================================================================
        三、每一步的时间对齐（bars_per_block=1）
        ==================================================================
        第 k 步（k = 0..46）：
            模型看到    前一日完整 49 根 bar + 当日原始第 0..k 根 bar（第 0 根是开盘前观测 bar，
                        其后 k 根是已完成的交易 bar），共 50+k 根（trading_clock.decision_window）
            下单参考价  latest_known_price = 最近一根已完成交易 bar 的收盘价（第 0 步为昨收）
            成交价      第 k 个交易 bar（原始第 k+1 根）逐 bar VWAP 的成交量加权平均
        第 0 步看前一日完整 49 根 + 当日开盘前 bar，在当日第一根交易 bar（09:30-09:35）VWAP 成交。
        第 47 步不调模型，在最后一根交易 bar（含尾盘集合竞价）VWAP 强制回补；当日收盘价 = 该 bar 收盘价。
        决策只用已走完的 bar、下一根才成交 → 无未来函数；代价是 5 分钟成交延迟（偏保守）。

        ==================================================================
        四、双轨记账
        ==================================================================
        底仓轨  base_shares，整个 episode 不变、不持现金，就是基准
        回转轨  偏离股数 dev = 持股 - 底仓，以及全部现金
        每笔动作收益从成交时点算到收盘：
            动作收益_k = Δ股数_k × (收盘价 - 成交价_k) - 费用_k        Δ股数 = 买入 - 卖出
        回转轨当日盈亏 = Σ 动作收益 + 隔夜携带
            隔夜携带 = 开盘偏离 × (今收 - 昨收)        正常为 0，只有前一日回补失败才有
        当日 T0 收益 = 回转轨当日盈亏 / 昨收总净值      （= 相对底仓的超额）
        恒等式：回转轨收盘市值 - 开盘市值 ≡ 当日盈亏，不成立直接报错（记账 bug）。

        例：底仓 1000 股，t0_ratio=0.25，买费 5bp，卖费 10bp，收盘 10.1
            步10 正T卖 -250 @10.2  费 2.55  → -250×(10.1-10.2)-2.55 = +22.45
            步30 买回 +250 @10.0  费 1.25  → +250×(10.1-10.0)-1.25 = +23.75
            步47 回补   0                  →  0
            合计 46.2 = 250×(10.2-10.0) - 3.8；单笔受收盘价影响，两笔相加收盘价抵消。

        ==================================================================
        五、目标函数
        ==================================================================
        每天最后一步强制完全回转 → 收盘偏离 = 0，回转轨 = 现金；底仓轨不产生现金。
            daily_cash = 1e4 × (回转轨当日盈亏 - 整形成本 - 涨跌停强制成交惩罚) / 期初净值   [B, N]  单位 bp
                         Σ_N 回转轨当日盈亏 = 期末现金 - 期初现金（restore_ratio=1 时严格相等）
            objective  = mean(daily_cash)
                       - downside_lambda × sqrt(mean(relu(-daily_cash)²))     （下行波动，默认 0）
                       - bound_lambda    × 平均越界软惩罚                     （raw_dev 超出 [-1,1] 的平方）
            loss       = -objective.mean()
        用期初净值做分母：各天的现金可以直接相加，梯度大小不随资金规模变化。

        ==================================================================
        六、梯度路径
        ==================================================================
            loss ← 每日 T0 收益 ← 每笔动作收益 ← Δ股数 ← 撮合（涨跌停掩码、现金等比缩减）
                 ← 股数指令 ← target_dev（STE）← raw_dev ← 模型参数
        ∂动作收益/∂Δ股数 = 收盘价 - 成交价：卖出后收盘更低 → 鼓励多卖；买入后收盘更高 → 鼓励多买。
        费用对成交量有梯度 → 抑制无效交易。
        当前持仓（偏离、现金比）是下一步模型的输入 → 梯度沿 47 步 × N 天回传（可开 --grad_ckpt）。
        base_shares 已 detach，底仓不被梯度改动。

        ==================================================================
        七、输出
        ==================================================================
        返回 loss 标量；同时写入
            self.last_episode_metrics  标量指标（T0/CARRY/TURN/DEV/CASH/GAP/FAIL/SHORT/OUT/BND/记账误差）
            self.last_episode_details  逐日、逐步明细；step_action_pnl [B, 天, 48] 按第 2 维平均
                                       即可看出日内哪个时段的动作在赚钱

        ==================================================================
        八、注意
        ==================================================================
        1. 成交价是块内逐 bar VWAP（--vwap_field，默认 f_p_avg）的成交量加权平均，bar 内逐笔时序未建模；
           无成交量的 bar 不参与，整块无量则不可成交。
        2. 读取器 L = episode_len + 1（历史日 + 交易日），不再多读次日。
        3. 底仓随机、现金比例固定；实盘接入时换成真实底仓，并按 SHORT 指标调 t0_cash_ratio。
        4. 涨跌停判断口径以 common_module.daily_price_limits.limit_execution_masks 为准，
           限价取自数据集逐 bar 的 f_p_limit_up / f_p_limit_down（0 表示该侧不限价）。
        5. 未处理分红送转等公司行为；受影响样本请在上游剔除。
        """
        # ==================================================================
        # 1. 参数检查与准备
        #    - 价格/成交量通道索引合法，且撮合用的是原始（不复权）价
        #    - steps_per_day = 48 / bars_per_block，默认 48；
        #      restore_step = 47 为强制回补步，0..46 共 47 个决策步
        #    - T0 参数：t0_ratio 单票最大偏离、t0_cash_ratio 现金比例、
        #      bound_lambda 越界软惩罚、downside_lambda 下行波动、limit_force_cost 强制成交惩罚
        # ==================================================================
        if not getattr(self.args, 'execution_price_is_raw', False):
            raise ValueError('Confirm raw prices by setting execution_price_is_raw=True')
        
        indices = {}

        for name in ('execution_price_index', 'vwap_index', 'volume_index'):
            index = getattr(self.args, name, None)
            if not isinstance(index, int) or isinstance(index, bool):
                raise ValueError(f'Set args.{name} to its raw data field index')
            indices[name] = index
        device = next(self.model.parameters()).device

        B, M, D, raw_bars, C = src_data.shape

        if raw_bars != DATA_BARS_PER_DAY or C != len(self.args.src_field_list):
            raise ValueError(f'Expected [B,M,D,{DATA_BARS_PER_DAY},{len(self.args.src_field_list)}], '
                             f'received {tuple(src_data.shape)}')
        if any(not 0 <= i < C for i in indices.values()):
            raise ValueError('Price/volume field index is out of range')
        
        price_index = indices['execution_price_index']     # 不复权收盘价：估值、涨跌停校验
        vwap_index = indices['vwap_index']                 # 逐 bar 不复权 VWAP：成交价
        volume_index = indices['volume_index']             # 成交量（股）：VWAP 权重
        episode_days = self.args.episode_len
        bars_per_block = getattr(self.args, 'bars_per_block', 1)
        if not isinstance(episode_days, int) or episode_days < 1:
            raise ValueError('episode_len must be a positive integer')
        
        bars_per_day = TRADING_BARS_PER_DAY                     # 48 根可交易 bar（原始第 1..48 根）
        if (not isinstance(bars_per_block, int) or bars_per_block <= 0
                or bars_per_day % bars_per_block):
            raise ValueError('bars_per_block must be a positive divisor of 48 trading bars')
        steps_per_day = bars_per_day // bars_per_block          # 默认 48
        if steps_per_day < 2:
            raise ValueError('T0 needs at least 2 steps per day (decisions + restore)')
        restore_step = steps_per_day - 1                        # 默认第 47 步强制回补
        decision_steps = steps_per_day - 1
        if D < episode_days + 1:
            raise ValueError(f'Need {episode_days + 1} days (history + decision days), received {D}')
        if self.args.time_step < DATA_BARS_PER_DAY + FIRST_TRADING_BAR + bars_per_day - 2 * bars_per_block:
            raise ValueError('time_step is smaller than the longest decision window')
        capital = getattr(self.args, 'initial_capital', 20_000_000.0)
        if not (np.isfinite(capital) and capital > 0):
            raise ValueError('initial_capital must be positive finite')
        
        # 【T0新增】T0 参数
        t0_ratio = float(getattr(self.args, 't0_ratio', 0.25))
        cash_ratio = float(getattr(self.args, 't0_cash_ratio', 0.10))
        bound_lambda = float(getattr(self.args, 'bound_lambda', 1.0))
        downside_lambda = float(getattr(self.args, 'downside_lambda', 0.0))
        limit_force_cost = float(getattr(self.args, 'limit_force_cost', 0.001))
        if bound_lambda < 0 or downside_lambda < 0 or limit_force_cost < 0:
            raise ValueError('bound_lambda / downside_lambda / limit_force_cost must be >= 0')
        if not 0 < t0_ratio <= 0.5:
            raise ValueError('t0_ratio must be in (0, 0.5]')
        
        # 【T0新增】尾盘回转（训练里始终强制完全回转）
        #   最后一步忽略涨跌停/无量掩码按块价成交；盘中反T 买入受"可回转"约束（超出回转目标的部分必须当日可卖），
        #   T+1 不会留缺口。按涨跌停价/无量强制成交的金额在目标里扣 limit_force_cost，让模型学会避开尾盘封板的股票。
        #   restore_ratio   ：回转目标 = 当日底仓 × restore_ratio（默认 1.0 = 回到底仓）
        #   restore_rebase=1：收盘后把回转目标设为次日底仓（次日"开仓仓位" = 今日回转仓位，无隔夜携带）
        restore_ratio = float(getattr(self.args, 'restore_ratio', 1.0))
        restore_rebase = bool(int(getattr(self.args, 'restore_rebase', 1)))
        if not (np.isfinite(restore_ratio) and restore_ratio >= 0):
            raise ValueError('restore_ratio must be finite and >= 0')
        
        # 【T0新增】递增交易成本参数（整形成本：只进目标函数，不进账本）
        shape_kw = dict(
            dev_c0=float(getattr(self.args, 'dev_cost_c0', 0.0)),
            dev_alpha=float(getattr(self.args, 'dev_cost_alpha', 2.0)),
            dev_levels=int(getattr(self.args, 'dev_cost_levels', 5)),
            dev_form=str(getattr(self.args, 'dev_cost_form', 'exp')),
            dev_threshold=float(getattr(self.args, 'dev_cost_threshold', 0.0)),
            dev_power=float(getattr(self.args, 'dev_cost_power', 2.0)),
            dev_use_fee=bool(int(getattr(self.args, 'dev_cost_use_fee', 0))),
            buy_cost=float(self.args.buy_cost), sell_cost=float(self.args.sell_cost),
            tail_c0=float(getattr(self.args, 'tail_cost_c0', 0.0)),
            tail_rho=float(getattr(self.args, 'tail_cost_rho', 2.0)),
            tail_steps=int(getattr(self.args, 'tail_cost_steps', 6)))
        if not 0 <= shape_kw['tail_steps'] <= restore_step:
            raise ValueError('tail_cost_steps must be in [0, steps_per_day - 1]')

        # 底仓结构：训练时随机（每个样本不同），让模型学会对任意底仓做T。
        # 实盘接入时，把这里换成日频模型/指数增强组合给出的底仓权重即可。
        base_weights = F.softmax(torch.randn(B, M, device=device), dim=1)

        # ==================================================================
        # 2. 取日、取块、取价
        #    load_day        ：把一个交易日搬到设备，float64（撮合/记账）+ float32（喂模型）
        #    raw_block       ：一个执行块 = 第 start 个交易 bar 起的 bars_per_block 根（原始第 1+start.. 根）
        #    last_valid_close：一段 bar 里最后一个有效收盘价 → 维护"截至当前已知最新价"
        #    block_quote     ：本步成交价 = 块内逐 bar VWAP 的成交量加权平均（aggregate_vwap）；
        #                      零成交量 bar 不参与，无量/数据非法时用 fallback 并返回 available=False，撮合时禁止成交
        # ==================================================================
        def load_day(day):
            raw = src_data[:, :, day].to(device=device, dtype=torch.float64)    # [B,M,49,C]
            return raw, raw.to(torch.float32)

        def raw_block(day_raw, start):
            first = FIRST_TRADING_BAR + start
            return day_raw[:, :, first:first + bars_per_block]                  # [B,M,K,C]

        def last_valid_close(prices, fallback):
            """沿 bar 维取最后一个有效（有限且 >0）的原始收盘价，缺失则用 fallback。"""
            result = fallback
            for k in range(prices.shape[2]):
                price = prices[:, :, k].to(torch.float64)
                valid = torch.isfinite(price) & (price > 0)
                result = torch.where(valid, price, result)
            return result

        def block_quote(block, fallback):
            """块内成交量加权 VWAP；返回 (成交价 [B,M], 是否可成交 [B,M])。"""
            return aggregate_vwap(block[..., vwap_index], block[..., volume_index], fallback)

        # ==================================================================
        # 3. 建仓：分出底仓轨和回转轨
        #    previous_close = 第 0 天（交易 bar 1..48）最后一个有效收盘价  [B, M]
        #    initialize_share_account(权重, 价格, 2000万, cash_ratio=0.1)
        #        持股 = 1800万 × 权重 / 价格；现金 = 200万；可卖 = 持股
        #    base_shares = 持股.detach()   底仓轨，整个 episode 不变、不求梯度
        #    split_tracks → 底仓市值 1800万；回转轨 = 200万现金 + 偏离 0
        #    之后一直用到的量：
        #        prev_nav           昨收总净值（每日收益的分母，保留跨日梯度）
        #        prev_base_value    昨收底仓市值（算基准收益）
        #        latest_known_price 截至当前已知最新价（下单参考价）
        #    stat 是诊断累加器，每项 [B]，不参与梯度
        # ==================================================================
        prev_raw, prev32 = load_day(0)
        previous_close = last_valid_close(
            prev_raw[:, :, FIRST_TRADING_BAR:, price_index],
            torch.full((B, M), float('nan'), device=device, dtype=torch.float64))
        
        # 新读取器只按"每天 49 根 bar 齐全"筛股票，全天/长期停牌且没有任何有效价格的股票会留在池里
        # （旧读取器靠 stop_limit 剔除）。这类股票没有可估值的价格：底仓权重置 0、占位价 1.0，
        # 留在截面里但不持仓、不成交，对收益和惩罚都没有贡献；占比过高则说明字段/数据有问题，直接报错。
        usable = torch.isfinite(previous_close) & (previous_close > 0)
        if not bool(usable.all()):
            bad_ratio = 1.0 - usable.double().mean().item()
            limit_ratio = float(getattr(self.args, 'max_unpriced_ratio', 0.5))
            if not bool(usable.any(dim=1).all()) or bad_ratio > limit_ratio:
                bars = prev_raw[:, :, FIRST_TRADING_BAR:, price_index]
                raise ValueError(
                    f'第0天无有效原始收盘价的股票占比 {bad_ratio:.1%}（上限 {limit_ratio:.0%}）；'
                    f'第0天价格通道：非有限占比 {(~torch.isfinite(bars)).double().mean().item():.1%}，'
                    f'<=0 占比 {(torch.isfinite(bars) & (bars <= 0)).double().mean().item():.1%}；'
                    f'请核对 execution_price_index 对应字段（{self.args.src_field_list[price_index]}）与数据')
            self._unpriced_episodes = getattr(self, '_unpriced_episodes', 0) + 1
            if self.global_rank == 0 and (self._unpriced_episodes <= 5 or self._unpriced_episodes % 200 == 0):
                print(f'[建仓] 第0天无有效收盘价的股票 {int((~usable).sum())}/{usable.numel()}'
                      f'（占 {bad_ratio:.1%}）：底仓置 0、占位价 1.0；累计 {self._unpriced_episodes} 个 episode', flush=True)
            base_weights = base_weights * usable.to(base_weights.dtype)
            base_weights = base_weights / base_weights.sum(1, keepdim=True)
            previous_close = torch.where(usable, previous_close, torch.ones_like(previous_close))

        # 底仓 = (1 - cash_ratio) 资金；回转轨初始 = cash_ratio 现金、偏离 0
        share_states = initialize_share_account(base_weights, previous_close, capital, cash_ratio)
        base_shares = share_states['position_shares'].detach().clone()   # 底仓轨：整个 episode 不变
        tracks = split_tracks(share_states, base_shares, previous_close) #把账户拆成两条轨

        # initial_nav / prev _nav / prev _base_v alue ：初始净值、昨收净值（每日收益的分母，保留梯度）、昨收底仓市值
        initial_nav = tracks['nav']
        prev_nav = initial_nav
        prev_base_value = tracks['base_value']

        # 下单参考价，初始等于昨收
        latest_known_price = previous_close

        # 每日 T0 收益、底仓收益、隔夜携带、两种整形成本、收盘缺口、越界惩罚、每步收益、净值
        daily_t0_returns, daily_base_returns, daily_carry_returns = [], [], []
        daily_t0_pnls, daily_limit_costs = [], []     # 【T0新增】超额现金目标：当日回转轨盈亏、强制成交惩罚（金额）
        daily_dev_costs, daily_tail_costs = [], []
        prev_nav_list = []                             # 每日分母（昨收净值），把整形成本换算到期初净值口径     # 【T0新增】递增交易成本（占昨收净值）
        close_gaps, bound_pens, step_pnl_rows, nav_values = [], [], [], []

        # 诊断累加（不参与目标），每项 [B]
        # 诊断累加器（换手、费用、偏离、现金、越界次数、涨跌停被挡等）
        z = lambda: torch.zeros(B, device=device, dtype=torch.float64)
        stat = {k: z() for k in (
            'turnover', 'fee', 'dev_sum', 'cash_sum', 'raw_out', 'bound_violation',
            'restore_cash_short', 'gap', 'fail', 'blocked_buy', 'blocked_sell', 'anomaly', 'forced_limit')}
        stat['dev_max'] = z()
        stat['cash_min'] = torch.full((B,), float('inf'), device=device, dtype=torch.float64)
        ledger_err = 0.0

        # ==================================================================
        # 4. 日循环：trade_day = 1..N
        # ==================================================================
        for day_offset in range(episode_days):
            # 读今天的数据
            trade_day = day_offset + 1
            cur_raw, cur32 = load_day(trade_day)     # 当日 float64 / float32；prev_raw / prev32 是前一日

            # ---- 4.1 开盘 ----
            if day_offset > 0:
                # T+1：昨日买入的股票今日变为可卖（第 1 天建仓时已全部可卖，跳过）
                share_states = reset_sellable_at_new_day(share_states) # 可卖股数 = 当前持股，即昨天买的今天变成可卖（T+1）
            
            # 开盘时回转轨状态，收盘结算要用：
            #   dev_open      = 持股 - 底仓，正常为 0，前一日回补失败时不为 0（隔夜携带）
            #   t0_value_open = 开盘回转轨市值（按昨收估值），用于恒等式校验
            #   actions       = 当日每一笔动作 (Δ股数, 成交价, 逐股费用)
            #   bound_pen_day = 当日越界软惩罚累加
            dev_open = share_states['position_shares'] - base_shares # 开盘偏离. 正常是 0，昨天尾盘没补回才不为 0.
            t0_value_open = split_tracks(share_states, base_shares, previous_close)['t0_value'] # 用昨收估值的开盘回转轨市值，收盘时用来校验恒等式.
            actions = []                     # 当日每一步的 (Δ股数, 成交价, 逐股费用)
            bound_pen_day = z()
            dev_cost_day, tail_cost_day = z(), z()   # 【T0新增】当日递增成本（金额，带梯度）
            limit_cost_day = z()                     # 【T0新增】当日涨跌停/无量强制成交惩罚（金额，带梯度）

            # 【T0新增】当日尾盘回转目标股数（默认 = 底仓）
            restore_target = base_shares if restore_ratio == 1.0 else (base_shares * restore_ratio).detach()

            # ---- 4.2 步循环：step = 0..47 ----
            #   第 k 步：模型看 前一日完整 49 根 + 当日开盘前 bar + 已完成的 k 根交易 bar（decision_window），
            #            参考价 = 第 k-1 个交易 bar 收盘价，成交价 = 第 k 个交易 bar 的 VWAP → 无未来函数，5 分钟延迟
            for step in range(steps_per_day):
                start = step * bars_per_block  # 这一步从第几根交易 bar 开始
                reference_price = latest_known_price     # 只含已完成 bar 的信息

                if step == restore_step:

                    # ---- 4.2.1 强制回补（第 47 步）----
                    # 不调用模型，按差额直接下单：
                    #   持股 < 底仓（正T 卖出未买回）→ 买入差额
                    #   持股 > 底仓（反T 买入未卖出）→ 卖出差额（不超过可卖股数）
                    # 在当日收盘价成交；正常成交后偏离 = 0，回转轨只剩现金。
                    # 被涨跌停挡住或现金不足 → 留下收盘缺口，次日继续回补。
                    orders = generate_restore_orders(share_states, base_shares, reference_price,
                                                     target_shares=restore_target)
                else:
                    # ---- 4.2.2 决策（第 0..46 步）----
                    # 模型内部：
                    #   ① 编码 50+start 根 bar 行情 → 每只股票一个表征 [B, M, D]
                    #   ② 拼入账户状态：持仓占比、可卖占比、相对底仓偏离、底仓占比、现金比、距强制回补时间
                    #   ③ 每只股票输出 raw_dev
                    #   ④ target_dev = ste_clamp(raw_dev)：前向截断到 [-1,1]，反向梯度直通
                    # 输入：前一交易日完整 49 根 bar + 当日开盘前 bar + 已完成的 start 根交易 bar
                    #       （窗口总从前一日第 0 根开始，位置嵌入与日内时刻一一对应）

                    input_seq = decision_window(prev32, cur32, start) # 拼接昨天完整 49 根 + 今天第 0..start 根（开盘前 bar + 已完成的 start 根交易 bar），长度 50+start，没有未来信息

                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=(device.type == 'cuda')):
                        # 传入行情、账户状态、底仓、参考价、时间信息。
                        # 模型内部：编码行情得到 [ B,M,D] ，拼上持仓、账户、时间特征，每只股票输出一个 raw_dev ，
                        # 再用 STE截断成 target_dev ∈ [ - 1,1] （前向截断，反向梯度直通）
                        logits, policy = self.model(
                            input_seq, states=share_states, base_shares=base_shares,
                            reference_price=reference_price, start_bar=start,
                            bars_per_block=bars_per_block, bars_per_day=bars_per_day,
                            t0_ratio=t0_ratio)
                    
                    # 上下界：target_dev 已 STE 截断（硬约束）；raw_dev 越界部分平方累加（软约束）
                    # raw_dev 超出 [-1,1] 的部分取平方再取均值，作为软约束，配合 STE 把输出拉回界内
                    if not bool(torch.isfinite(policy['raw_dev']).all()):
                        # 【NaN 诊断】定位是参数坏了、输入坏了还是前向数值溢出
                        bad_params = [n for n, p_ in self.model.named_parameters() if not bool(torch.isfinite(p_).all())]
                        raise FloatingPointError(
                            f'模型输出 raw_dev 含 NaN/Inf：day={trade_day} step={step} '
                            f'非有限输出 {int((~torch.isfinite(policy["raw_dev"])).sum())}/{policy["raw_dev"].numel()}；'
                            f'非有限参数 {len(bad_params)} 个{bad_params[:3]}；'
                            f'输入非有限占比 {(~torch.isfinite(input_seq)).float().mean().item():.2%}')
                    bound_pen_day = bound_pen_day + soft_bound_penalty(policy['raw_dev'])

                    # 目标偏离 → 股数指令（看到本根 bar 行情之前冻结）：
                    #   目标股数 = 底仓 × (1 + t0_ratio × target_dev)   ∈ [底仓(1-r), 底仓(1+r)]
                    #   卖出     = min(max(持股 - 目标, 0), 可卖股数)   ← T+1：当日买的不能卖
                    #   买入     = max(目标 - 持股, 0)
                    orders = generate_t0_orders(
                        share_states, base_shares, policy, reference_price, t0_ratio,
                        restore_target=restore_target)

                    # 统计越界输出的比例
                    with torch.no_grad():
                        stat['raw_out'] += (policy['raw_dev'].detach().abs() > 1).double().mean(1)

                # ---- 4.2.3 撮合 ----
                #   ① block_quote 取成交价
                #   ② limit_execution_masks：封涨停不能买、封跌停不能卖、无成交量两边都不能交易
                #   ③ simulate_execution：
                #        先成交卖单、扣卖出费用、所得进现金；
                #        再成交买单，总额（含费）超过现金时所有买单按同一比例 buy_scale 缩减；
                #        返回实际成交股数、逐股费用、成交后现金、换手率
                #   被挡住的指令不成交；若发生在第 47 步就留下收盘缺口。
                #   限价取自本块各 bar 的 f_p_limit_up / f_p_limit_down；零成交量 bar 不参与限价判断
                block = raw_block(cur_raw, start) # 取本步要成交的 bar
                fill_price, available = block_quote(block, latest_known_price) # 成交价 = 块内 VWAP
                limit_upper, limit_lower, limit_present = self.price_limits.lookup(block) # 取这些 bar 的涨跌停价
                block_volume = block[..., volume_index]

                # 得到 can_buy / can_sell。涨停禁买、跌停禁卖，无量或限价异常时两边都禁止； limit_reasons 记录被挡的原因
                can_buy, can_sell, limit_reasons = limit_execution_masks(
                    block[..., price_index], fill_price, available,
                    limit_upper, limit_lower, limit_present,
                    getattr(self.args, 'limit_anomaly', 'block'),
                    bar_has_volume=torch.isfinite(block_volume) & (block_volume > 0))
                
                if step == restore_step:
                    # 【T0新增】强制完全回转：不受涨跌停/无量限制，按块 VWAP（无量时用最新已知价）成交
                    exec_buy, exec_sell = None, None
                else:
                    exec_buy, exec_sell = can_buy, can_sell

                # 先卖后买。卖单按掩码成交，扣卖出费用，所得进现金；
                # 买单的总额（含费）如果超过现金，所有买单按同一比例 buy _scale 缩减。
                # 返回实际成交股数、逐股费用、成交后现金、换手等
                trade_info = simulate_execution(
                    share_states=share_states, orders=orders,
                    execution_price=fill_price, can_buy=exec_buy, can_sell=exec_sell,
                    buy_cost=self.args.buy_cost, sell_cost=self.args.sell_cost)
                
                # 【T0新增】递增交易成本：用成交前持股 + 实际成交股数算
                #   ① 偏离靠近 ±t0_ratio 边界时，远离底仓的成交边际成本递增
                #   ② 强制回补前最后 n 步，朝底仓回转的成交成本逐步翻倍（含第 47 步）
                # 成交价和账本不变，只在目标函数里扣除
                # 之前讨论中双轨的关键 + 
                shaping = t0_shaping_costs(
                    share_states['position_shares'], trade_info,
                    restore_target if step == restore_step else base_shares,
                    step, restore_step, t0_ratio, **shape_kw)
                
                if step == restore_step:
                    # 【T0新增】本来会被涨跌停/无量挡住、被强制成交的金额 × limit_force_cost
                    forced_value = ((trade_info['buy_shares'] * (~can_buy.bool()).double()
                                     + trade_info['sell_shares'] * (~can_sell.bool()).double())
                                    * trade_info['fill_price']).sum(1)
                    limit_cost_day = limit_cost_day + limit_force_cost * forced_value
                    with torch.no_grad():
                        stat['forced_limit'] += forced_value.detach() / orders['decision_value'].squeeze(1).double()
                dev_cost_day = dev_cost_day + shaping['dev_cost'] # 边界成本：偏离越接近 ±t0_ratio，往外推的边际费率按指数递增，朝底仓方向走不收
                tail_cost_day = tail_cost_day + shaping['tail_cost'] # 尾盘成本：回补前最后 tail_steps 步里，朝底仓回转的成交按 1,2,4,8… 倍收费，逼模型早点回转，不要拖到最后

                # ---- 4.2.4 记一笔动作并更新账户 ----
                # 回转轨记一笔动作：Δ股数 = 买入 - 卖出（收盘时按"成交时点→收盘"结算）
                # 账户更新：持股 += 买入 - 卖出；可卖 -= 卖出（买入不增加可卖 = T+1）；现金 = 成交后现金
                # 然后用刚走完的这根 bar 更新 latest_known_price，作为下一步的参考价
                actions.append((trade_info['buy_shares'] - trade_info['sell_shares'],
                                trade_info['fill_price'], trade_info['fees_by_stock']))
                share_states = update_state_after_trade(share_states, trade_info) # 持股 += 买−卖；可卖 −= 卖（买入不增加可卖，这就是 T+1）；现金 = 成交后现金
                latest_known_price = last_valid_close(block[..., price_index], reference_price) # 这一块走完了，它的收盘价成为下一步的参考价

                # ---- 4.2.5 诊断（no_grad，不影响梯度）----
                #   偏离 |dev| 市值/净值（平均、最大）；现金比（平均、最小）；股数越界（应恒为 0）；
                #   换手、费用；被涨停挡住的买单、被跌停挡住的卖单；第 47 步是否因现金不足缩减买单
                with torch.no_grad():
                    decision_value = orders['decision_value'].squeeze(1).double()
                    tr = split_tracks({k: v.detach() for k, v in share_states.items()},
                                      base_shares, fill_price)
                    stat['dev_sum'] += tr['dev_weight']
                    stat['dev_max'] = torch.maximum(stat['dev_max'], tr['dev_weight'])
                    stat['cash_sum'] += tr['cash_weight']
                    stat['cash_min'] = torch.minimum(stat['cash_min'], tr['cash_weight'])
                    stat['bound_violation'] += share_bound_violation(
                        share_states, base_shares, t0_ratio).double()
                    stat['turnover'] += trade_info['turnover'].detach()
                    stat['fee'] += trade_info['fees'].detach().squeeze(1) / decision_value
                    buy_ref = orders['order_buy_shares'].detach() * fill_price
                    sell_ref = orders['order_sell_shares'].detach() * reference_price
                    stat['blocked_buy'] += (buy_ref * limit_reasons['at_limit_up']).sum(1) / decision_value
                    stat['blocked_sell'] += (sell_ref * limit_reasons['at_limit_down']).sum(1) / decision_value
                    stat['anomaly'] += torch.stack([limit_reasons[k] for k in (
                        'missing_limits', 'invalid_limits', 'invalid_quotes',
                        'price_outside_limits')]).any(0).sum(1)
                    if step == restore_step:
                        # 强制回补时现金不够，买单被等比缩减
                        stat['restore_cash_short'] += (trade_info['buy_scale'] < 1 - 1e-9).double()

            # ---- 4.3 收盘：双轨结算 ----
            #   day_close  = 第 47 根 bar 走完后的 latest_known_price
            #   动作收益_k = Δ股数_k × (收盘价 - 成交价_k) - 费用_k      step_pnl [B, 48]
            #   隔夜携带   = 开盘偏离 × (今收 - 昨收)                   正常为 0
            #   t0_pnl     = Σ 动作收益 + 隔夜携带
            #   恒等式     回转轨收盘市值 - 开盘市值 ≡ t0_pnl（代数严格成立，不成立即记账 bug，报错）
            #   当日 T0 收益 = t0_pnl / 昨收总净值；底仓轨收益 = 基准
            #   收盘缺口   = |偏离| 市值 / 净值（带梯度，进惩罚项）
            day_close = latest_known_price # 最后一块走完后的价格就是今天的收盘价
            tracks = split_tracks(share_states, base_shares, day_close) # 用收盘价重新 split_tracks；净值非正或非有限直接报错

            if not bool((torch.isfinite(tracks['nav']) & (tracks['nav'] > 0)).all()):
                raise ValueError('Nonpositive/nonfinite daily NAV; stop the episode')
            
            # 回转轨：每笔动作从成交时点算到收盘
            # 对每一笔动作计算 Δ 股数×( 收盘价−成交价) −费用 ，按股票求和，得到 [ B, 步数]
            step_pnl = torch.stack([action_pnl_to_close(d, p, f, day_close).sum(1)
                                    for d, p, f in actions], 1)          # [B, steps]
            action_pnl = step_pnl.sum(1) # 全天合计

            # 隔夜携带：开盘时还没回补的偏离（前一日回补失败）× 今日价格变化
            carry_pnl = (dev_open * (day_close - previous_close)).sum(1) # 昨天没补回的偏离今天带来的盈亏
            t0_pnl = action_pnl + carry_pnl

            # 恒等式：回转轨市值变化 == Σ动作收益 + 携带（不成立说明记账有错）
            # 回转轨收盘市值 − 开盘市值 必须等于 t0_pnl，相对误差 >1e-8 就报 双轨记账不平
            with torch.no_grad():
                err = ((tracks['t0_value'] - t0_value_open - t0_pnl).abs() / prev_nav).max().item()
                ledger_err = max(ledger_err, err)
                if err > 1e-8:
                    raise ValueError(f'双轨记账不平：相对误差 {err:.2e}')
            
            daily_t0_pnls.append(t0_pnl)                                # 【T0新增】超额现金目标用（金额）
            daily_limit_costs.append(limit_cost_day)
            daily_t0_returns.append(t0_pnl / prev_nav)                 # 今天的 T0 超额，带梯度
            prev_nav_list.append(prev_nav)
            daily_dev_costs.append(dev_cost_day / prev_nav)            # 【T0新增】整形成本，不进账本
            daily_tail_costs.append(tail_cost_day / prev_nav)
            daily_carry_returns.append((carry_pnl / prev_nav).detach()) 
            daily_base_returns.append((tracks['base_value'] / prev_base_value - 1).detach()) # 底仓收益
            step_pnl_rows.append((step_pnl / prev_nav.unsqueeze(1)).detach()) # 每步收益
            
            # 收盘缺口 = 收盘时 |持仓 - 回转目标| 市值 / 净值（正常为 0；回补失败 > 0；目标默认 = 底仓）
            gap_shares = share_states['position_shares'] - restore_target
            gap_weight = (gap_shares.abs() * day_close).sum(1) / tracks['nav']
            close_gaps.append(gap_weight) # 收盘时 |偏离| 市值占比（带梯度，进惩罚项）
            bound_pens.append(bound_pen_day / decision_steps)
            with torch.no_grad():
                stat['gap'] += gap_weight.detach()
                stat['fail'] += (gap_shares.detach().abs()
                                 > 1e-6 * restore_target.clamp_min(1.0)).sum(1)
            nav_values.append(tracks['nav'].detach())

            # 滚动到下一天： prev _nav （保留梯度）、 prev _base_v alue 、 prev ious_close 、 prev _raw/prev 32 都换成今天的
            prev_nav = tracks['nav']                 # 保留跨日梯度
            prev_base_value = tracks['base_value']
            if restore_rebase and restore_target is not base_shares:
                # 【T0新增】次日底仓 = 今日回转目标：(目标-旧底仓)×收盘价 从回转轨转入底仓轨，总净值不变；
                # 回转成交相对收盘价的滑点和费用已计入今日 T0 收益
                base_shares = restore_target
                prev_base_value = (base_shares * day_close).sum(1)
            previous_close = day_close
            prev_raw, prev32 = cur_raw, cur32        # 当日成为下一日的"前一日"

        # ==================================================================
        # 5. 目标函数：超额现金
        #    每天强制完全回转 → 收盘回转轨只剩现金，Σ 当日回转轨盈亏 = 期末现金 - 期初现金（基准不产生现金）。
        #    daily_cash [B, days] = 1e4 × (回转轨盈亏 - 整形成本 - 强制成交惩罚) / 期初净值   （bp）
        #    objective = mean(daily_cash) - downside_lambda × 下行波动 - bound_lambda × 越界惩罚
        #    梯度：∂动作收益/∂Δ股数 = 收盘价 - 成交价 → 卖后收盘更低则鼓励多卖，买后收盘更高则鼓励多买；
        #          费用对成交量有梯度 → 抑制无效交易；持仓是下一步输入 → 梯度沿 47 步×N 天回传。
        # ==================================================================
        excess = torch.stack(daily_t0_returns, 1)       # [B, days] 回转轨日收益（占昨收净值，汇报用）
        dev_costs = torch.stack(daily_dev_costs, 1)
        tail_costs = torch.stack(daily_tail_costs, 1)
        nav0 = initial_nav.unsqueeze(1)
        prev_nav_hist = torch.stack(prev_nav_list, 1)
        cash_pnl = torch.stack(daily_t0_pnls, 1)                     # [B, days] 当日现金增量（金额）
        limit_costs = torch.stack(daily_limit_costs, 1) / nav0
        excess_cash = cash_pnl.sum(1) / initial_nav                  # [B] 期末现金 - 期初现金，占期初净值（真实账本）
        shaping_costs = dev_costs * prev_nav_hist / nav0 + tail_costs * prev_nav_hist / nav0
        daily_cash = 1e4 * (cash_pnl / nav0 - shaping_costs - limit_costs)   # bp，进目标
        gaps = torch.stack(close_gaps, 1)
        bound_pen = torch.stack(bound_pens, 1)

        objective = daily_cash.mean(1)
        if downside_lambda > 0:
            objective = objective - downside_lambda * torch.relu(-daily_cash).square().mean(1).add(1e-12).sqrt()
        objective = objective - bound_lambda * bound_pen.mean(1)
        with torch.no_grad():
            # 【监控】目标各组成项（仅打印，不参与梯度）；下行波动无论 lambda 是否为 0 都统计
            mon_downside_bp = torch.relu(-daily_cash.detach()).square().mean(1).add(1e-12).sqrt()
            if bool((gaps.detach() > 1e-9).any()) and self.global_rank == 0:
                print(f'[回转] 强制回转后仍有收盘缺口（现金不足）：最大 {gaps.max().item():.3%}，'
                      f'可调大 t0_cash_ratio 或检查 restore_ratio', flush=True)

        # ==================================================================
        # 6. 输出
        #    last_episode_metrics：标量指标，训练/验证时跨进程汇总并打印
        #    last_episode_details：逐日、逐步明细；step_action_pnl [B, 天, 48] 按第 2 维平均
        #                          可看出日内哪个时段的动作在赚钱
        #    返回 loss = -objective.mean()
        # ==================================================================
        n_steps = episode_days * steps_per_day
        mean_ = lambda x: x.mean().detach().double()
        self.last_episode_metrics = {
            'daily_excess_cash': mean_(excess_cash) / episode_days,   # 日均超额现金（占期初净值）
            'daily_limit_force_cost': mean_(limit_costs),
            'daily_forced_limit_value': stat['forced_limit'].mean() / episode_days,
            'daily_t0_alpha': mean_(excess), # 日均 T0 alpha
            'daily_carry': mean_(torch.stack(daily_carry_returns, 1)), # 携带
            'daily_dev_cost': mean_(dev_costs), # 两种成本
            'daily_tail_cost': mean_(tail_costs),
            'daily_turnover': stat['turnover'].mean() / episode_days, # 换手
            'daily_fee_rate': stat['fee'].mean() / episode_days, # 费率
            'mean_dev_weight': stat['dev_sum'].mean() / n_steps, # 偏离
            'max_dev_weight': stat['dev_max'].mean(),
            'mean_cash_weight': stat['cash_sum'].mean() / n_steps, # 现金
            'min_cash_weight': stat['cash_min'].mean(),
            'close_gap_weight': stat['gap'].mean() / episode_days, # 缺口
            'restore_fail_stocks': stat['fail'].mean() / episode_days, # 回补失败数
            'restore_cash_short': stat['restore_cash_short'].mean() / episode_days,
            'raw_out_ratio': stat['raw_out'].mean() / (episode_days * decision_steps),
            'bound_violation': stat['bound_violation'].mean() / n_steps, # 越界
            'bound_penalty': mean_(bound_pen),
            'daily_limit_blocked_buy': stat['blocked_buy'].mean() / episode_days, # 涨跌停被挡
            'daily_limit_blocked_sell': stat['blocked_sell'].mean() / episode_days,
            'daily_limit_anomaly_stock_blocks': stat['anomaly'].mean() / episode_days,
            'ledger_error': torch.tensor(ledger_err, dtype=torch.float64, device=device), # 记账误差
            'final_nav': (tracks['nav'] / initial_nav).mean().detach(), # 最终净值
            # 【监控】loss = -(obj_cash_bp - downside_lambda*obj_downside_bp - bound_lambda*bound_penalty)
            'obj_cash_bp': mean_(daily_cash),                 # 进目标的日均现金(bp，已扣整形成本与强制成交惩罚)
            'obj_downside_bp': mean_(mon_downside_bp),        # 日现金下行波动(bp)
            'obj_downside_term': mean_(mon_downside_bp) * downside_lambda,
            'obj_bound_term': mean_(bound_pen) * bound_lambda,
        }
        # 仅诊断副本
        self.last_episode_details = {
            'daily_t0_returns': excess.detach(),                       # [B, days]
            'daily_excess_cash_bp': (1e4 * cash_pnl / nav0).detach(),  # [B, days] 当日现金增量（bp，占期初净值）
            'excess_cash': excess_cash.detach(),                       # [B] 期末现金 - 期初现金，占期初净值
            'daily_base_returns': torch.stack(daily_base_returns, 1),  # 底仓轨（基准）
            'daily_carry_returns': torch.stack(daily_carry_returns, 1),
            'daily_dev_costs': dev_costs.detach(),                     # [B, days] 边界递增成本
            'daily_tail_costs': tail_costs.detach(),                   # [B, days] 尾部递增成本
            # 每一步动作收益（成交时点→收盘，占昨收净值）：可按日内时段统计哪里赚钱
            'step_action_pnl': torch.stack(step_pnl_rows, 1),          # [B, days, steps]
            'daily_close_gap': gaps.detach(),
            'daily_nav': torch.stack(nav_values, 1) / initial_nav.detach().unsqueeze(1),
            'steps_per_day': steps_per_day,
            'base_shares': base_shares,
            'final_shares': share_states['position_shares'].detach(),
        }
        return -objective.mean()

    # 跨进程汇总的指标（按样本数加权）
    _trade_metric_names = (
        'daily_excess_cash', 'daily_limit_force_cost', 'daily_forced_limit_value',
        'daily_t0_alpha', 'daily_carry', 'daily_dev_cost', 'daily_tail_cost',
        'daily_turnover', 'daily_fee_rate',
        'mean_dev_weight', 'max_dev_weight', 'mean_cash_weight', 'min_cash_weight',
        'close_gap_weight', 'restore_fail_stocks', 'restore_cash_short',
        'raw_out_ratio', 'bound_violation',
        'daily_limit_blocked_buy', 'daily_limit_blocked_sell', 'daily_limit_anomaly_stock_blocks',
        # 【监控】目标组成项与净值
        'obj_cash_bp', 'obj_downside_bp', 'obj_downside_term', 'bound_penalty', 'obj_bound_term',
        'final_nav', 'ledger_error',
    )

    def monitor_line(self, stage, epoch, loss, batch=None, eta=None, extra=''):
        """
        【监控】统一单行、key=value 格式（仅 rank0 打印），供 looklog 过滤/对齐：
          [MON] 时间 stage=Train|Val|TrainB|ValB ep=当前/总 [bat=当前/总] loss=... <各指标> [lr=...] [eta=秒] [best=1]
        stage 带 B 的是 epoch 内的批次进度（累计平均），不带 B 的是 epoch 汇总。
        字段（bp 均为占净值的基点/日）：
          cash 进目标的日均现金 | down 下行波动 | downT down×lambda | bnd 越界惩罚 | bndT bnd×lambda
          loss ≈ -(cash - downT - bndT)
          xcash 真实账本日均超额现金 | t0 回转轨alpha | carry 隔夜携带 | dev/tail 偏离/回转递增成本
          force 强制成交惩罚 | forcedV 强制成交金额占比 | fee 费率 | turn 日双边换手
          devW/devMax 偏离均值/最大 | cashW/cashMin 现金比 | gap 收盘缺口 | fail 回补失败数 | short 现金不足天比
          out 原始输出越界比 | bviol 股数越界次数 | blkB/blkS 涨停挡买/跌停挡卖 | nav 期末净值 | lerr 记账误差
        """
        totals = getattr(self, f'_{stage.lower()}_trade_totals')
        v = dict(zip(self._trade_metric_names, totals[:-1] / totals[-1]))
        bp = lambda k: v[k] * 1e4
        # ep 与总轮数分开写（ep=6 tot=500），这样 grep "/总轮数" 只会命中可读的进度/汇总行，不会混入这些长行
        head = f"[MON] {CM.timestr()} stage={stage}{'B' if batch else ''} ep={epoch} tot={self.args.train_epochs}"
        if batch:
            head += f" bat={batch[0]}/{batch[1]}"
        body = (f" loss={loss:.6f}"
                f" cash={v['obj_cash_bp']:.3f} down={v['obj_downside_bp']:.3f} downT={v['obj_downside_term']:.3f}"
                f" bnd={v['bound_penalty']:.4g} bndT={v['obj_bound_term']:.4g}"
                f" xcash={bp('daily_excess_cash'):.3f} t0={bp('daily_t0_alpha'):.3f} carry={bp('daily_carry'):.3f}"
                f" dev={bp('daily_dev_cost'):.3f} tail={bp('daily_tail_cost'):.3f}"
                f" force={bp('daily_limit_force_cost'):.3f} forcedV={v['daily_forced_limit_value']:.4%}"
                f" fee={v['daily_fee_rate']:.4%} turn={v['daily_turnover']:.2%}"
                f" devW={v['mean_dev_weight']:.2%} devMax={v['max_dev_weight']:.2%}"
                f" cashW={v['mean_cash_weight']:.2%} cashMin={v['min_cash_weight']:.2%}"
                f" gap={v['close_gap_weight']:.3%} fail={v['restore_fail_stocks']:.2f} short={v['restore_cash_short']:.1%}"
                f" out={v['raw_out_ratio']:.1%} bviol={v['bound_violation']:.2f}"
                f" blkB={v['daily_limit_blocked_buy']:.2f} blkS={v['daily_limit_blocked_sell']:.2f}"
                f" nav={v['final_nav']:.5f} lerr={v['ledger_error']:.2e}")
        try:
            lr = self.trainer.optimizers[0].param_groups[0]['lr']
            body += f" lr={lr:.3e}"
        except Exception:
            pass
        if eta is not None:
            body += f" eta={eta}s"
        self.output_info(head + body + extra)

    def collect_trade_metrics(self, stage, batch_size, reset=False):
        """跨所有进程按样本数加权汇总诊断指标，与 loss 无关。"""
        values = torch.stack([self.last_episode_metrics[k].detach().double()
                              for k in self._trade_metric_names])
        packet = torch.cat([values * batch_size, values.new_tensor([batch_size])])
        combined = self.all_gather(packet).reshape(-1, len(packet)).sum(0).cpu().numpy()
        name = f'_{stage}_trade_totals'
        if reset:
            setattr(self, name, np.zeros_like(combined))
        getattr(self, name)[:] += combined

    def trade_metrics_text(self, stage):
        """
        【T0】打印：
          CASH+  日均超额现金(bp，占期初净值，真实账本) = (期末现金 - 期初现金) / 期初净值 / 天数
          FORCED 尾盘按涨跌停/无量强制成交的金额占净值（日均），括号内为目标里扣的惩罚
          T0     回转轨日收益(bp，真实账本)，其中 CARRY 为隔夜携带(bp)
          SHAPE  递增交易成本(bp，占昨收净值)：dev=偏离靠近边界，tail=尾部回转；只进目标函数
          TURN   日双边换手
          DEV    偏离：|持股-底仓| 市值/净值，全步平均 / 每个 episode 最大值的平均
          CASH   现金比：全步平均 / 每个 episode 最小值的平均
          GAP    收盘缺口占比；FAIL 日均回补失败股票数；SHORT 强制回补现金不足的天数占比
          OUT    模型原始输出越过 [-1,1] 的比例（软约束在起作用的程度）；BND 股数越界次数（应为 0）
          OBJ    【监控】目标组成：cash 进目标的日均现金(bp) / down 下行波动(bp) / bnd 越界软惩罚；loss≈-(cash-λd·down-λb·bnd)
          NAV    【监控】episode 期末净值 / 期初净值
        """
        totals = getattr(self, f'_{stage}_trade_totals')
        v = dict(zip(self._trade_metric_names, totals[:-1] / totals[-1]))
        return (f"  CASH+: {v['daily_excess_cash'] * 1e4:.3f}bp/日"
                f"  FORCED: {v['daily_forced_limit_value']:.3%}(惩罚 {v['daily_limit_force_cost'] * 1e4:.3f}bp)"
                f"  T0: {v['daily_t0_alpha'] * 1e4:.3f}bp(CARRY {v['daily_carry'] * 1e4:.3f})"
                f"  SHAPE: dev {v['daily_dev_cost'] * 1e4:.3f}bp/tail {v['daily_tail_cost'] * 1e4:.3f}bp"
                f"  TURN: {v['daily_turnover']:.3%}"
                f"  DEV: {v['mean_dev_weight']:.3%}/{v['max_dev_weight']:.3%}"
                f"  CASH: {v['mean_cash_weight']:.2%}/{v['min_cash_weight']:.2%}"
                f"  GAP: {v['close_gap_weight']:.3%}  FAIL: {v['restore_fail_stocks']:.1f}"
                f"  SHORT: {v['restore_cash_short']:.1%}"
                f"  OUT: {v['raw_out_ratio']:.1%}  BND: {v['bound_violation']:.2f}"
                f"  OBJ: cash {v['obj_cash_bp']:.3f}bp/down {v['obj_downside_bp']:.3f}bp/bnd {v['bound_penalty']:.3g}"
                f"  NAV: {v['final_nav']:.5f}")

    def training_step(self, batch, batch_idx):
        tb = self.trainer.num_training_batches
        epoch = self.trainer.current_epoch + 1 + self.args.epno
        if batch_idx == 0:
            self.start_time = time.time()
            self.train_batch_loss = []
            self.train_batch_value = []
        showbatch = CM.make_fit_showbatch(None, tb)
        batch_loss = self.forward_an_episode(batch)
        self.collect_trade_metrics('train', batch.shape[0], reset=(batch_idx == 0))
        avg_loss = self.all_gather(batch_loss).mean().item()
        self.train_batch_loss.append(avg_loss)
        rb = batch_idx + 1
        CM.mark_tmp('clear', self.args.mark)
        if self.trainer.is_global_zero and (rb % showbatch == 0 or rb == tb):
            rtime = time.time() - self.start_time  # 到目前为止的耗时S
            rtime = rtime / rb  # 平均每Batch耗时S
            rtime = round(rtime * (tb - rb))  # 剩余用时
            avg_loss = sum(self.train_batch_loss) / len(self.train_batch_loss)
            self.output_info(
                f"{CM.timestr()}TrainEpoch:{epoch}/{self.args.train_epochs}:Batch:{rb}/{tb}:loss:{avg_loss:.6f}"
                f"{self.trade_metrics_text('train')}"
                f":time:{rtime}s")
        return {'loss': batch_loss}

    def on_before_optimizer_step(self, optimizer):
        """
        【NaN 防护】DDP all-reduce 之后各卡梯度一致：任一梯度非有限（NaN/Inf）就整步跳过——
        把所有梯度置 None，Adam 会跳过这些参数，参数保持不变，避免一步把权重写成 NaN。
        之后 Lightning 再按 --grad_clip 做梯度范数裁剪。
        """
        grads = [p.grad for p in self.parameters() if p.grad is not None]
        if grads and not all(bool(torch.isfinite(g).all()) for g in grads):
            for p in self.parameters():
                p.grad = None
            self._skipped_nonfinite_steps = getattr(self, '_skipped_nonfinite_steps', 0) + 1
            if self.trainer.is_global_zero:
                print(f'{CM.timestr()}[NaN防护] 梯度含 NaN/Inf，跳过本步更新（累计 {self._skipped_nonfinite_steps} 步）',
                      flush=True)

    def on_train_epoch_end(self):
        epoch_loss = sum(self.train_batch_loss) / len(self.train_batch_loss)
        self.train_batch_loss = []
        self.output_info(
            f"{CM.timestr()}MPE_Train:{self.trainer.current_epoch + 1 + self.args.epno}/{self.args.train_epochs}:loss:{epoch_loss:.6f}"
            f"{self.trade_metrics_text('train')}")
        self.monitor_line('Train', self.trainer.current_epoch + 1 + self.args.epno, epoch_loss)
        self.monitor_epoch_line(self.trainer.current_epoch + 1 + self.args.epno, epoch_loss)

    def on_train_epoch_start(self):
        # 【监控】记录 epoch 开始时间（只用于打印耗时）
        now = time.time()
        self._mon_epoch_t0 = now
        if not hasattr(self, '_mon_run_t0'):
            self._mon_run_t0 = now

    def monitor_epoch_line(self, epoch, train_loss):
        """
        【监控】每个 epoch 一行总览（仅 rank0）：Train 与本轮 Val 合并，附最优、耗时。
          [MON] 时间 stage=Epoch ep=当前/总 trloss=.. valoss=.. best=1/0 bestloss=.. bestep=.. nobetter=..
                trxcash=.. vaxcash=.. vat0=.. vadev=.. vatail=.. vaturn=.. lr=.. eptime=秒 elapsed=小时
        Lightning 中验证在 on_train_epoch_end 之前跑完，所以这里能拿到同一轮的 Val 结果。
        """
        if not self.trainer.is_global_zero:
            return
        def stage_v(stage):
            totals = getattr(self, f'_{stage}_trade_totals', None)
            if totals is None or totals[-1] <= 0:
                return None
            return dict(zip(self._trade_metric_names, totals[:-1] / totals[-1]))
        tv, vv = stage_v('train'), stage_v('val')
        mv = getattr(self, '_mon_last_val', None)
        line = f"[MON] {CM.timestr()} stage=Epoch ep={epoch}/{self.args.train_epochs} trloss={train_loss:.6f}"
        if mv is not None and mv['epoch'] == epoch:
            line += (f" valoss={mv['loss']:.6f} best={mv['best']} bestloss={mv['bestloss']:.6f}"
                     f" bestep={mv['bestep']} nobetter={mv['nobetter']}")
        else:
            line += " valoss=- best=-"
        if tv is not None:
            line += f" trxcash={tv['daily_excess_cash'] * 1e4:.3f} trturn={tv['daily_turnover']:.2%}"
        if vv is not None and mv is not None and mv['epoch'] == epoch:
            line += (f" vaxcash={vv['daily_excess_cash'] * 1e4:.3f} vat0={vv['daily_t0_alpha'] * 1e4:.3f}"
                     f" vadev={vv['daily_dev_cost'] * 1e4:.3f} vatail={vv['daily_tail_cost'] * 1e4:.3f}"
                     f" vaturn={vv['daily_turnover']:.2%} vadevW={vv['mean_dev_weight']:.2%}")
        try:
            line += f" lr={self.trainer.optimizers[0].param_groups[0]['lr']:.3e}"
        except Exception:
            pass
        now = time.time()
        t0 = getattr(self, '_mon_epoch_t0', None)
        if t0 is not None:
            line += f" eptime={round(now - t0)}s elapsed={(now - self._mon_run_t0) / 3600:.2f}h"
        self.output_info(line)

    def validation_step(self, batch, batch_idx):
        tb = self.trainer.num_val_batches[0]
        epoch = self.trainer.current_epoch + 1 + self.args.epno
        if batch_idx == 0:
            self.start_time = time.time()
            self.val_batch_loss = []
        showbatch = CM.make_fit_showbatch(None, tb)
        batch_loss = self.forward_an_episode(batch)
        self.collect_trade_metrics('val', batch.shape[0], reset=(batch_idx == 0))
        avg_loss = self.all_gather(batch_loss).mean().item()
        self.val_batch_loss.append(avg_loss)
        rb = batch_idx + 1
        if self.trainer.is_global_zero and (rb % showbatch == 0 or rb == tb):
            rtime = time.time() - self.start_time
            rtime = rtime / rb
            rtime = round(rtime * (tb - rb))
            avg_loss = sum(self.val_batch_loss) / len(self.val_batch_loss)
            self.output_info(
                f"{CM.timestr()}ValEpoch:{epoch}/{self.args.train_epochs}:Batch:{rb}/{tb}:loss:{avg_loss:.6f}"
                f"{self.trade_metrics_text('val')}"
                f":time:{rtime}s")

    def on_validation_epoch_end(self):
        epoch = self.trainer.current_epoch + 1 + self.args.epno
        epoch_loss = sum(self.val_batch_loss) / len(self.val_batch_loss)
        self.val_batch_loss = []
        addinfo = ''
        if not self.trainer.is_global_zero:
            return
        # 早停检查（并保存模型）
        get_better = self.stop_checker([epoch_loss], epoch, self.model, rank=0)
        if get_better:
            self.epoch_no_better_count = 0
            addinfo += "***"
        # else:
        #     self.epoch_no_better_count += 1
        #     if self.epoch_no_better_count >= self.args.lr_patience:
        #         self.adjust_learning_rate_dynamic()
        #         self.epoch_no_better_count = 0
        if self.stop_checker.early_stop:
            print(f"{CM.timestr()}****Early stopping****")
            self.trainer.should_stop = True

        self.output_info(
            f"{CM.timestr()}MPE_Val:{epoch}/{self.args.train_epochs}:loss:{epoch_loss:.6f}"
            f"{self.trade_metrics_text('val')}"
            f"{addinfo}")
        # 【监控】记下本轮 Val 结果，供 on_train_epoch_end 的 Epoch 总览行使用
        prev = getattr(self, '_mon_last_val', None)
        if prev is None or get_better or epoch_loss < prev['bestloss']:
            bestloss, bestep = epoch_loss, epoch
        else:
            bestloss, bestep = prev['bestloss'], prev['bestep']
        self._mon_last_val = {'epoch': epoch, 'loss': epoch_loss, 'best': 1 if get_better else 0,
                              'bestloss': bestloss, 'bestep': bestep, 'nobetter': self.stop_checker.counter}
        self.monitor_line('Val', epoch, epoch_loss,
                          extra=f" best={1 if get_better else 0} nobetter={self.stop_checker.counter}")

    def save_test_result(self, trade_process, last_value, cmark='C0', fvlist=None):
        """把测试过程追加写入 ./TMP_test_process_{cmark}_{rank}.txt（当前未调用）。"""
        rank = self.trainer.global_rank
        filename = f"./TMP_test_process_{cmark}_{rank}.txt"
        with open(filename, 'a') as file:
            B = len(trade_process)
            for i in range(B):
                if fvlist is not None:
                    data_list = [trade_process[i], last_value[i], fvlist[i]]
                else:
                    data_list = [trade_process[i], last_value[i]]
                file.write(str(data_list) + '\n')

    def configure_optimizers(self):
        self.optimizer = optim.Adam(self.parameters(), lr=self.args.learning_rate, weight_decay=self.args.weight_decay)
        return self.optimizer

    def adjust_learning_rate_dynamic(self):
        current_lr = self.optimizer.param_groups[0]['lr']
        new_lr = current_lr * self.args.lr_decay
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr
        self.output_info(f'{CM.timestr()}Updating learning rate to {new_lr:.7f}')

    def output_info(self, info):
        """只在主进程打印。"""
        if self.trainer.is_global_zero:
            print(info)

    def train_dataloader(self):
        d_loader = self.train_combine_data_reader.create_data_loader(
            self.args.train_date_area[0], self.args.train_date_area[1], refresh=True, stride_shift=True)
        if self.trainer.is_global_zero:
            totalBatchs = len(d_loader)
            # 原文件这里打印的是全局变量 args，脚本外导入时会报错；改为读取器参数
            print(f"训练集参数配置：{self.train_reader_args}")
            print(f"{CM.timestr()}***训练集总Batch数:{totalBatchs},batchSize:{self.args.batch_size},总样本数:{self.args.batch_size * totalBatchs}")
        return d_loader

    def val_dataloader(self):
        d_loader = self.valid_combine_data_reader.create_data_loader(
            self.args.valid_date_area[0], self.args.valid_date_area[1], refresh=True, stride_shift=False)
        if self.trainer.is_global_zero:
            totalBatchs = len(d_loader)
            print(f"验证集参数配置：{self.valid_reader_args}")
            print(f"{CM.timestr()}***验证集总Batch数:{totalBatchs},batchSize:{self.args.batch_size},总样本数:{self.args.batch_size * totalBatchs}")
        return d_loader


if __name__ == "__main__":
    args = PM.get_args(run_mode='train', model='PM_T0', mark='T0_R1')
    if args.RUN_MODE == 'train':
        print(f"{CM.timestr()}***训练集时段:{args.train_date_area}***")
        print(f"{CM.timestr()}***单独验证模式--验证区间:{args.valid_date_area}***")
        print(f"{CM.timestr()}***递增成本: dev({args.dev_cost_form} c0={args.dev_cost_c0} u0={args.dev_cost_threshold} "
              f"alpha={args.dev_cost_alpha} levels={args.dev_cost_levels} p={args.dev_cost_power} use_fee={args.dev_cost_use_fee}) "
              f"tail(c0={args.tail_cost_c0} rho={args.tail_cost_rho} steps={args.tail_cost_steps})***")
        print(f"{CM.timestr()}***T0: ratio={args.t0_ratio} cash={args.t0_cash_ratio} "
              f"bars_per_block={args.bars_per_block}(每日{48 // args.bars_per_block}步,最后一步强制回补) "
              f"目标=超额现金 downside_lambda={args.downside_lambda} bound_lambda={args.bound_lambda} "
              f"limit_force_cost={args.limit_force_cost} grad_ckpt={args.grad_ckpt}***")
        if args.epno > 0:
            print(f"{CM.timestr()}***继续训练，从{args.epno + 1}轮开始***")
    if args.useGPU:
        torch.set_float32_matmul_precision('medium')
    set_seed(args)

    pm_model = LightningModel_PM(args)

    # 单机：CPU 或一张/多张 GPU
    if args.useGPU:
        devices = args.device_list  # list[int]
        accelerator = "cuda"
    else:
        accelerator = "cpu"
        devices = 1
    is_windows = platform.system() == 'Windows'   # Windows 下只跑 1 个 batch 冒烟
    trainer = pl.Trainer(num_nodes=args.num_node,
                         logger=False,
                         num_sanity_val_steps=0,
                         max_epochs=1 if is_windows else args.train_epochs,
                         accelerator=accelerator,
                         devices=devices,
                         enable_progress_bar=False,
                         log_every_n_steps=0,
                         # 每个决策步都会用到全部参数（编码器、三个状态编码器、t0_head），没有条件分支跳过参数，
                         # 所以不需要 find_unused_parameters（它每步要多遍历一次计算图）
                         strategy='auto' if is_windows else 'ddp',
                         precision='bf16-mixed',
                         accumulate_grad_batches=args.agb,
                         gradient_clip_val=args.grad_clip if args.grad_clip > 0 else None,
                         gradient_clip_algorithm='norm',
                         reload_dataloaders_every_n_epochs=1,
                         limit_train_batches=1 if is_windows else None,
                         limit_val_batches=1 if is_windows else None,
                         )
    if args.RUN_MODE == 'train':
        trainer.fit(model=pm_model)
        print(f"{CM.timestr()}TrainingDone.")
