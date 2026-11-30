"""
pm_model_t0.py —— 5 分钟级 T0 日内回转模型 + 股数制账户撮合工具

在原 pm_model.py 基础上改写。原模型是"日内多次主动调仓"策略：每个决策块输出
买入分配 / 买入预算 / 卖出比例，持仓可以长期偏离。改为 T0 日内回转后：

    1. 基于股数记账，股数有上下界：
          下界 base × (1 - r) ≤ 持股 ≤ 上界 base × (1 + r)，r = t0_ratio
    2. 上下界不越界，两层保证：
          ① 软约束：模型原始输出 raw_dev 超出 [-1,1] 的部分平方惩罚（训练脚本里加到 loss）
          ② STE 硬约束：前向 clamp 到 [-1,1]，反向梯度直通（不因截断而消失）
    3. 双轨记账：
          底仓轨  base_shares，全天不动，不持现金 —— 就是基准
          回转轨  偏离股数 dev = 持股 - 底仓，以及全部现金 t0_cash
       每笔动作的收益从成交时点算到收盘：
          动作收益 = Δ股数 × (收盘价 - 成交价) - 该笔费用
       回转轨当日盈亏 = Σ 动作收益 + 隔夜携带（昨日未回补的偏离 × 今日价格变化）
    4. 每根 5 分钟 bar 决策一次，最后一根（第 47 步）强制回补，回转轨回到纯现金。
       数据为 Level2 mmap（每日 49 根 bar，第 0 根仅观测、第 1..48 根可交易，121 通道），
       决策输入 = 前一日完整 49 根 + 当日已完成的 bar，长度 50..97 随步数增长。
    5. A股 T+1 由账户里的 sellable_shares 保证：当日买入的股票当日不可卖，
       所以正T 只能卖昨日已有的底仓，反T 的回补也只能卖昨日已有的底仓。

标注说明：
    【原逻辑】 与原文件一致，仅加注释
    【T0修改】 为日内回转改动的部分
    【T0新增】 新增的函数 / 模块
"""

import math
from argparse import Namespace
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from common_module.data_normalizer import DataNormalizer as DataNormalizer


# =====================================================================
# 【原逻辑】二阶段注意力：先在时间维做自注意力，再在股票截面维做自注意力
# =====================================================================
class TwoStageAttentionLayer(nn.Module):
    """
    The Two Stage Attention (TSA) Layer 二阶段注意力+股票方向自注意力
    input/output shape: [B, M, L, D]  (batch, 股票数, bar 数, 特征维)
    """

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        # 第一阶段：每只股票各自在 L 根 bar 上做时序自注意力
        time_attention = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.time_encoder = nn.TransformerEncoder(
            encoder_layer=time_attention,
            num_layers=1,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        # 第二阶段：同一根 bar 上，M 只股票之间做截面自注意力
        stock_attention = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.stock_encoder = nn.TransformerEncoder(
            encoder_layer=stock_attention,
            num_layers=1,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

    def forward(self, x, mask=None):
        # x: [B, M, L, D]；mask: [B, M, L]，True 表示 padding（停牌/缺数据）
        B, M, L, D = x.shape

        # ---- 时间维：把 (B, M) 合并为序列批次 ----
        time_x = x.reshape(B * M, L, D)
        time_mask = mask.reshape(B * M, L) if mask is not None else None

        time_out = self.masked_encode(self.time_encoder, time_x, time_mask)
        time_out = time_out.reshape(B, M, L, D)

        # ---- 截面维：把 (B, L) 合并为序列批次，序列方向是 M 只股票 ----
        stock_x = time_out.permute(0, 2, 1, 3).reshape(B * L, M, D)
        stock_mask = mask.permute(0, 2, 1).reshape(B * L, M) if mask is not None else None

        stock_out = self.masked_encode(self.stock_encoder, stock_x, stock_mask)

        return stock_out.reshape(B, L, M, D).permute(0, 2, 1, 3)

    @staticmethod
    def masked_encode(encoder, x, mask):
        """带 padding mask 的编码，处理"整行全是 padding"导致 softmax 全 -inf → NaN 的情况。"""
        if mask is None:
            return encoder(x)

        # 全屏蔽行暂时开放一个位置，避免 attention softmax 全为 -inf。
        all_padding = mask.all(dim=-1)
        safe_mask = mask.clone()
        safe_mask[:, 0] &= ~all_padding

        # 清除 padding 输入，临时开放的位置也使用零向量。
        x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        out = encoder(x, src_key_padding_mask=safe_mask)

        # key_padding_mask 不会自动清零 query 的输出，这里手动清零。
        return out.masked_fill(mask.unsqueeze(-1), 0.0)


# =====================================================================
# 【原逻辑】堆叠若干个 TSA 层
# =====================================================================
class Encoder(nn.Module):

    def __init__(self, blocks, d_model, n_heads, d_ff, dropout):
        super().__init__()

        self.encode_blocks = nn.ModuleList([
            TwoStageAttentionLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(blocks)
        ])
        # 【T0新增】逐 bar 决策时每个交易日要前向 47 次，计算图很大；
        # 打开后用梯度检查点换显存（反向时重算前向，约慢 30%）
        self.use_checkpoint = False

    def forward(self, x, mask=None):
        for block in self.encode_blocks:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                x = cp.checkpoint(block, x, mask, use_reentrant=False)
            else:
                x = block(x, mask)
        return x


# =====================================================================
# 【原逻辑】单股票表征：[B, M, L, C] → [B, M, D]
#   输入嵌入 + 位置嵌入 + 日内分钟嵌入 → TSA 编码 → 时间维注意力池化
# =====================================================================
class StockRep(nn.Module):
    """
    单股票表征模型，输入为[B,M,L,C]，其中B为batch size，L为输入序列长度，C为通道数
    输出为[B,M,d_model]
    """

    def __init__(self, seq_len, channels, d_model, layers, dropout):
        super().__init__()
        self.channels = channels  # 通道数（已剔除 mask_channel 后的特征数）
        self.seq_len = seq_len  # 位置嵌入容量（前一日 49 + 当日开盘前 1 + 当日连续竞价 48 = 98），实际输入长度 ≤ 它
        self.d_model = d_model  # 隐藏层维度
        self.elayers = layers  # encoder层数

        # 逐 bar 的特征升维
        self.input_embedding = nn.Sequential(nn.Linear(self.channels, self.d_model * 4),
                                    nn.GELU(),
                                    nn.Linear(self.d_model * 4, d_model))

        # 序列位置嵌入（第几根 bar）
        self.pos_embedding = nn.Parameter(torch.randn(1, 1, self.seq_len, d_model))
        # 日内时刻嵌入：f_d_bar_idx 取值 0..48（0 是开盘前观测 bar，也是真实数据，不再作为 padding），
        # 区分开盘/午盘/尾盘；padding 由成交量判定，不靠嵌入下标
        self.minute_embedding = nn.Embedding(num_embeddings=49, embedding_dim=d_model)

        self.pre_norm = nn.LayerNorm(d_model)  # PP任务用

        # Encoder
        self.encoder = Encoder(blocks=self.elayers, d_model=d_model, n_heads=4, d_ff=d_model * 2, dropout=dropout)

        # 时间维注意力池化：给每根 bar 打分，softmax 加权求和
        self.norm = nn.LayerNorm(d_model)
        self.score = nn.Sequential(nn.Linear(d_model, int(d_model ** 0.5)),
                                  nn.GELU(),
                                  nn.Linear(int(d_model ** 0.5), 1))
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, x_seq, minute_id, mask=None):
        """
        x_seq: [B, M, L, C] 归一化后的特征，L ≤ seq_len；minute_id: [B, M, L]；mask: [B, M, L]
        """
        L = x_seq.shape[2]
        if L > self.seq_len:
            raise ValueError(f'输入长度 {L} 超过位置嵌入容量 {self.seq_len}')

        x_seq = self.input_embedding(x_seq)  # [B, M, L, D]

        # 窗口总是从前一日第 0 根 bar 开始，位置下标与日内时刻一一对应（不随步数滑动）
        x_seq += self.pos_embedding[:, :, :L]
        x_seq += self.minute_embedding(minute_id)
        x_seq = self.pre_norm(x_seq)

        # 编码器
        enc_out = self.encoder(x_seq, mask)  # [B, M, L, D]

        score = self.score(self.norm(enc_out)).squeeze(-1)
        logits = score / self.temperature.clamp(min=1e-4)

        if mask is not None:
            logits = logits.masked_fill(mask, float('-inf'))

            # 全 padding 股票先使用有限 logits，避免 softmax 产生 NaN。
            all_padding = mask.all(dim=-1, keepdim=True)
            logits = logits.masked_fill(all_padding, 0.0)

        attn = torch.softmax(logits, dim=-1)

        if mask is not None:
            attn = attn.masked_fill(mask, 0.0)
            enc_out = enc_out.masked_fill(mask.unsqueeze(-1), 0.0)

        encode_x = torch.sum(enc_out * attn.unsqueeze(-1), dim=-2)

        return encode_x  # [B, M, D]


class _InwardSTEClamp(torch.autograd.Function):
    """
    【T0新增】"只放行向内梯度"的直通截断：
        前向  = clamp(x, low, high)
        反向  界内：梯度原样通过（与普通 STE 相同）
              越过上界 x>high：只放行让 x 变小的梯度（梯度下降里 g>0），挡住继续往外推的 g<0
              越过下界 x<low ：只放行让 x 变大的梯度（g<0），挡住 g>0
    普通 STE 在界外仍把"再多买/多卖一点更赚"的梯度传给 x，而截断后的下单量其实不会再变，
    x 会被一路推到几十上百，软约束惩罚随之爆炸；这里切断外推，只保留把 x 拉回界内的信号。
    """
    @staticmethod
    def forward(ctx, x, low, high):
        ctx.save_for_backward(x)
        ctx.low, ctx.high = low, high
        return x.clamp(low, high)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        g = torch.where(x > ctx.high, g.clamp_min(0), g)
        g = torch.where(x < ctx.low, g.clamp_max(0), g)
        return g, None, None


# =====================================================================
# 【T0修改】T0 回转策略网络
#   市场表征 [B,M,D] + 持仓状态 16 + 账户 8 + 时间 8 → 每只股票一个目标偏离 target_dev
# =====================================================================
class PortfolioModel_T0(nn.Module):
    # 【T0修改】状态特征维度：比原模型多"相对底仓偏离""底仓权重"两项
    STOCK_FEATS = 5
    ACCOUNT_FEATS = 2
    # 【T0修改】时间特征多一项"距尾盘回补还有多久"
    TIME_FEATS = 4

    def __init__(self, args: Namespace):
        super().__init__()
        self.M = args.M  # 资产数（仅记录；实际 M 由输入决定）
        self.d_model = args.d_model
        self.time_step = args.time_step
        self.minute_index = args.minute_index
        self.fractional_shares = True  # 允许碎股（不按 100 股取整）
        # 【T0新增】截断方式：inward=只放行向内梯度（默认，防止输出越界失控）；plain=原始 STE
        self.ste_mode = str(getattr(args, 'ste_mode', 'inward'))
        if self.ste_mode not in ('inward', 'plain'):
            raise ValueError("ste_mode must be 'inward' or 'plain'")
        # 原始 121 通道 → 价格相对化（复权价族 / 窗口末尾有量 bar 的复权收盘价）→ ENUM / 样本内均值方差
        # → 剔除 mask_channel；无成交量的 bar 由归一化器按 volume_field 自动当作 padding
        self.data_normalizer = DataNormalizer(
            args.scaler_info_path, args.priceRelatedField, args.mask_channel,
            base_price_field=getattr(args, 'base_price_field', 'f_p_close_adj'),
            price_base_fields=getattr(args, 'price_base_fields', None) or None,
            volume_field=getattr(args, 'volume_field', 'f_v_trd_vol'))
        if self.data_normalizer.volume_index is None:
            raise ValueError('归一化器没有成交量字段，无法判定 padding')
        self.volume_index = self.data_normalizer.volume_index

        # 【原逻辑】单股票特征编码器（与账户状态无关，可缓存）
        self.representation_si = StockRep(seq_len=self.time_step,
                                          channels=len(args.src_field_list) - len(args.mask_channel),
                                          d_model=self.d_model,
                                          layers=args.layers,
                                          dropout=args.dropout)

        # 【T0修改】轻量后融合：市场 D + 持仓 16 + 账户 8 + 时间 8
        self.state_encoder = nn.Sequential(nn.Linear(self.STOCK_FEATS, 16), nn.GELU(), nn.Linear(16, 16))
        self.account_encoder = nn.Sequential(nn.Linear(self.ACCOUNT_FEATS, 8), nn.GELU(), nn.Linear(8, 8))
        self.time_encoder = nn.Sequential(nn.Linear(self.TIME_FEATS, 8), nn.GELU(), nn.Linear(8, 8))
        fused_dim = self.d_model + 32

        # 【T0修改】唯一输出头：每只股票一个标量 raw_dev（以 t0_ratio 为单位的目标偏离）
        #   → STE clamp 到 [-1,1] 得到 target_dev（硬约束）；raw_dev 越界部分由训练脚本软惩罚。
        # 原模型的 head(买入分配) / budget_head(买入预算) / sell_head(卖出比例) 全部移除。
        self.t0_head = nn.Sequential(nn.LayerNorm(fused_dim),
                                     nn.Linear(fused_dim, self.d_model * 4),
                                     nn.GELU(),
                                     nn.Linear(self.d_model * 4, 1))
        # 末层小初始化：训练初期 target_dev ≈ 0，即"几乎不做T、持有底仓"，
        # 从基准附近开始学习，避免一上来大幅换手被成本打穿。
        # 不能全零：target 恰好等于持仓时 relu 两侧梯度都为 0，会卡死。
        nn.init.normal_(self.t0_head[-1].weight, std=0.01)
        nn.init.zeros_(self.t0_head[-1].bias)
        # 【T0新增】梯度检查点开关（见 Encoder.use_checkpoint）
        self.representation_si.encoder.use_checkpoint = bool(getattr(args, 'grad_ckpt', False))

    def encode_market(self, input_seq):
        """
        【原逻辑】与账户状态无关的市场表征；回放账户前可先算好缓存。
        input_seq: [B, M, L, 121] 原始（未归一化）通道，前一日 49 根 + 当日已完成的 bar，L ≤ time_step。
        """
        # 无成交量（或非有限）的 bar 是 padding：不参与归一化统计和注意力
        volume = input_seq[..., self.volume_index]
        padding_mask = ~torch.isfinite(volume) | (volume <= 0)
        minute_id = torch.nan_to_num(input_seq[..., self.minute_index]).round().long().clamp(0, 48)
        x = self.data_normalizer(input_seq, padding_mask)
        return self.representation_si(x, minute_id, padding_mask)

    @staticmethod
    def decision_features(states, base_shares, reference_price, start_bar, bars_per_block,
                          bars_per_day=48, t0_ratio=0.25):
        """
        【T0修改】下单前已知的账户/时间上下文（梯度可沿账户历史回传）。

        stock   [B,M,5]: 持仓市值占比、可卖市值占比、可卖比例、相对底仓偏离、底仓市值占比
        account [B,2]  : 现金占比、当日不可卖（今日买入）市值占比
        time    [B,4]  : 当前步起点、步长、是否开盘第一步、距第 47 步强制回补的剩余时间
        """
        if (not isinstance(start_bar, int) or not isinstance(bars_per_block, int)
                or not isinstance(bars_per_day, int) or bars_per_day <= 0
                or bars_per_block <= 0 or bars_per_day % bars_per_block
                or start_bar < 0 or start_bar + bars_per_block > bars_per_day
                or start_bar % bars_per_block):
            raise ValueError('Invalid decision start/block/day length')
        # 账户计算用 fp64，同时保留沿历史决策回传的梯度。
        with torch.autocast(device_type=reference_price.device.type, enabled=False):
            price = reference_price.double()
            q = states['position_shares'].double()
            sellable = states['sellable_shares'].double()
            cash = states['cash'].double()
            base = base_shares.double()
            if (price.ndim != 2 or price.shape[1] == 0 or q.shape != price.shape
                    or sellable.shape != q.shape or base.shape != q.shape
                    or cash.shape != (q.shape[0], 1)):
                raise ValueError('Context expects shares/prices [B,M] and cash [B,1]')
            if (not all(bool(torch.isfinite(v).all()) for v in (price, q, sellable, cash, base))
                    or bool((price <= 0).any()) or bool((q < 0).any())
                    or bool((sellable < 0).any()) or bool((sellable > q).any())
                    or bool((cash < 0).any()) or bool((base < 0).any())):
                raise ValueError('Invalid pre-order account context')
            value = q * price
            sell_value = sellable * price
            nav = cash + value.sum(1, keepdim=True)
            if bool((nav <= 0).any()):
                raise ValueError('Context NAV must be positive')
            count = q.shape[1]  # 实际 M，与 args.M 无关；乘 count 让等权时特征 ≈ log2
            fraction = torch.where(q > 0, sellable / q.clamp_min(1e-12), 0.)
            # 【T0新增】相对底仓的偏离，以 t0_ratio 为单位：-1=正T打满，+1=反T打满
            deviation = ((q - base) / (t0_ratio * base).clamp_min(1e-12)).clamp(-2., 2.)
            deviation = torch.where(base > 0, deviation, torch.zeros_like(deviation))
            base_value = base * price
            stock = torch.stack([torch.log1p(count * value / nav),
                                 torch.log1p(count * sell_value / nav),
                                 fraction,
                                 deviation,
                                 torch.log1p(count * base_value / nav)], dim=-1)
            account = torch.cat([cash / nav, (value - sell_value).sum(1, keepdim=True) / nav], dim=-1)
            # 【T0新增】距强制回补步起点的剩余时间（0 表示下一步就是强制回补）
            to_restore = (bars_per_day - bars_per_block - start_bar - bars_per_block) / bars_per_day
            time = price.new_tensor([start_bar / bars_per_day, bars_per_block / bars_per_day,
                                     float(start_bar == 0), max(to_restore, 0.)]).expand(q.shape[0], -1)
        return stock.float(), account.float(), time.float()

    @staticmethod
    def ste_clamp(x, low=-1.0, high=1.0):
        """
        【T0新增】直通估计（Straight-Through Estimator）硬截断：
            前向  = clamp(x, low, high)      —— 指令一定不越界
            反向  = 恒等，∂out/∂x = 1        —— 越界后梯度不会像 tanh 饱和那样消失
        越界后梯度仍可能继续把 x 往外推，所以要配合软约束惩罚把 x 拉回界内。
        """
        return x + (x.clamp(low, high) - x).detach()

    def forward_from_market(self, market_rep, *, states, base_shares, reference_price,
                            start_bar, bars_per_block, bars_per_day=48, t0_ratio=0.25):
        """
        【T0修改】输出 logits 与 policy：
            policy['raw_dev']    [B,M] 未截断的目标偏离（给软约束用）
            policy['target_dev'] [B,M] STE 截断到 [-1,1] 的目标偏离（给下单用）
        """
        stock, account, time = self.decision_features(
            states, base_shares, reference_price, start_bar, bars_per_block, bars_per_day, t0_ratio)
        if market_rep.shape != (*reference_price.shape, self.d_model):
            raise ValueError('Market representation must have shape [B,M,d_model]')
        m = market_rep.shape[1]
        # 不开 autocast（如 .double()）时与参数 dtype 对齐
        dtype = self.state_encoder[0].weight.dtype
        stock_rep = self.state_encoder(stock.to(dtype=dtype))
        account_rep = self.account_encoder(account.to(dtype=dtype)).unsqueeze(1).expand(-1, m, -1)
        time_rep = self.time_encoder(time.to(dtype=dtype)).unsqueeze(1).expand(-1, m, -1)
        fused = torch.cat([market_rep, stock_rep, account_rep, time_rep], dim=-1)
        logits = self.t0_head(fused).squeeze(-1)          # [B, M]
        with torch.autocast(device_type=logits.device.type, enabled=False):
            raw_dev = logits.float().double()
            clamp = _InwardSTEClamp.apply(raw_dev, -1.0, 1.0) if self.ste_mode == 'inward' else self.ste_clamp(raw_dev)
            policy = {'raw_dev': raw_dev, 'target_dev': clamp}
        return logits, policy

    def forward(self, input_seq, *, states, base_shares, reference_price, start_bar,
                bars_per_block, bars_per_day=48, t0_ratio=0.25):
        """
        input_seq: [B, M, L, 121] 前一日完整 49 根 bar + 当日已完成的 bar（无未来信息），L = 50 + 已完成交易 bar 数
        返回 (logits, policy)；policy 交给 generate_t0_orders 转为股数指令。
        T+1、现金、涨跌停等硬约束在 generate_t0_orders / simulate_execution 中执行。
        """
        return self.forward_from_market(self.encode_market(input_seq), states=states,
            base_shares=base_shares, reference_price=reference_price,
            start_bar=start_bar, bars_per_block=bars_per_block,
            bars_per_day=bars_per_day, t0_ratio=t0_ratio)


# 兼容旧名字：训练脚本里仍可写 PortfolioModel_SMV2
PortfolioModel_SMV2 = PortfolioModel_T0


# =====================================================================
# 账户工具函数
# 账户状态 states = {
#     'position_shares': [B,M] 当前持股数,
#     'sellable_shares': [B,M] 当前可卖股数（T+1：昨日及以前买入的部分）,
#     'cash':            [B,1] 现金 }
# =====================================================================
def account_value(states, price):
    """【原逻辑】账户总市值 = 现金 + Σ 股数 × 价格；价格变化不改变股数。"""
    return states['cash'] + (states['position_shares'] * price).sum(1, keepdim=True)


def update_state_after_trade(states, trade_info):
    """
    【原逻辑】成交后更新账户。
    买入只增加 position_shares，不增加 sellable_shares —— 这就是 A 股 T+1。
    不转 long、不 detach：保留跨时间步的梯度。
    """
    return {
        'position_shares': states['position_shares'] + trade_info['buy_shares'] - trade_info['sell_shares'],
        'sellable_shares': states['sellable_shares'] - trade_info['sell_shares'],
        'cash': trade_info['cash_after'],
    }


def reset_sellable_at_new_day(states):
    """【原逻辑】新交易日开盘：昨日买入的股票变为可卖。"""
    return {**states, 'sellable_shares': states['position_shares'].clone()}


def initialize_share_account(weights, price, initial_capital=20_000_000.0, cash_ratio=0.0):
    """
    用给定权重构造"继承的底仓"，按起始价估值、不计买入费用；全部可卖。
    这不是模拟一次历史买入。

    【T0修改】新增 cash_ratio：保留一部分现金作为反T（先买后卖）的资金，
    以及正T 回补时价格上涨导致的资金缺口缓冲。
    """
    if not 0.0 <= cash_ratio < 1.0:
        raise ValueError('cash_ratio must be in [0, 1)')
    price = price.to(torch.float64)
    capital = price.new_full((price.shape[0], 1), initial_capital)
    weights = weights.to(torch.float64)
    if not bool((torch.isfinite(weights) & (weights >= 0)).all()):
        raise ValueError('Initial weights must be finite and nonnegative')
    mass = weights.sum(1, keepdim=True)
    if not bool((mass > 0).all()):
        raise ValueError('Initial weights need positive mass')
    weights = weights / mass
    shares = capital * (1.0 - cash_ratio) * weights / price
    return {
        'position_shares': shares,
        'sellable_shares': shares.clone(),
        'cash': (capital - (shares * price).sum(1, keepdim=True)).clamp_min(0),
    }


def _check_account(states, ref):
    q, sellable = states['position_shares'], states['sellable_shares']
    if not bool((torch.isfinite(ref) & (ref > 0)).all()):
        raise ValueError('Invalid reference prices')
    if (q.shape != ref.shape or sellable.shape != ref.shape
            or not bool((torch.isfinite(q) & torch.isfinite(sellable)
                         & (q >= sellable) & (sellable >= 0)).all())):
        raise ValueError('Invalid shares or sellable inventory')


def generate_t0_orders(states, base_shares, policy, reference_price, t0_ratio=0.25, restore_target=None):
    """
    【T0新增】把 target_dev 转为本步的买卖股数指令（在看到本步行情之前冻结）。

        target = base × (1 + t0_ratio × target_dev)        目标持股，必在股数上下界 [base(1-r), base(1+r)] 内
                                                            （target_dev 已经 STE 截断到 [-1,1]）
        卖出   = min(max(持仓 - target, 0), 可卖股数)       T+1：只能卖昨日已有的股
        买入   = max(target - 持仓, 0)                      现金不足时由 simulate_execution 等比缩减

    同一块内先卖后买，正T 卖出的资金可以给其他股票的反T 使用。

    【T0新增】restore_target [B,M]（尾盘回转目标股数）不为 None 时，加"可回转"约束：
        买入后持股超出回转目标的部分，必须能用当日剩余可卖股数在尾盘卖掉
            持股 + 买入 - 回转目标 ≤ 可卖 - 卖出
        避免 T+1 让尾盘卖不回去（与回测 t0_execution.t0_orders 的 restorable_only 一致）。
    """
    ref = reference_price.double()
    dev = policy['target_dev'].double()
    base = base_shares.double()
    if dev.shape != ref.shape or base.shape != ref.shape:
        raise ValueError('Invalid policy shapes')
    if not bool((torch.isfinite(dev) & (dev >= -1) & (dev <= 1)).all()):
        raise ValueError('target_dev must be finite and in [-1,1]')
    _check_account(states, ref)
    q, sellable = states['position_shares'], states['sellable_shares']
    target = base * (1.0 + t0_ratio * dev)
    sell = torch.minimum(torch.relu(q - target), sellable)
    buy = torch.relu(target - q)
    if restore_target is not None:
        buy = torch.minimum(buy, torch.relu(sellable - sell + restore_target.double() - q))
    return dict(order_buy_shares=buy, order_sell_shares=sell,
                target_shares=target, decision_value=account_value(states, ref))


def generate_restore_orders(states, base_shares, reference_price, target_shares=None):
    """
    【T0新增】尾盘回补：不调用模型，直接把持仓拉回底仓。
    target_shares [B,M] 不为 None 时拉回到给定的回转目标股数（不必等于底仓），默认 = 底仓。
        持仓 < 底仓（正T 未买回）→ 买入差额
        持仓 > 底仓（反T 未卖出）→ 卖出差额（受可卖股数限制）
    涨停买不回 / 跌停卖不出 / 现金不足时会留下"收盘缺口"，次日继续回补，并计入缺口惩罚。
    """
    ref = reference_price.double()
    base = (base_shares if target_shares is None else target_shares).double()
    _check_account(states, ref)
    q, sellable = states['position_shares'], states['sellable_shares']
    if base.shape != q.shape or not bool((torch.isfinite(base) & (base >= 0)).all()):
        raise ValueError('回转目标股数必须有限、非负且与持仓同形')
    buy = torch.relu(base - q)
    sell = torch.minimum(torch.relu(q - base), sellable)
    return dict(order_buy_shares=buy, order_sell_shares=sell,
                target_shares=base.expand_as(q), decision_value=account_value(states, ref))


def simulate_execution(share_states, orders, execution_price,
                       can_buy=None, can_sell=None,
                       buy_cost=0.0005, sell_cost=0.0010):
    """
    【原逻辑】按已实现价格和涨跌停掩码撮合（T0 沿用"股数指令"分支）。

    1. 先结算卖出：被跌停/停牌屏蔽的卖单不成交、不产生现金；
    2. 卖出净额 + 原有现金 → 买入预算；买单总额（含费）超过预算时整体等比缩减；
    3. 买卖都用同一块的 VWAP 近似价成交（不是逐笔时序撮合）；
    4. 全部为 PyTorch 运算，梯度是原生 autograd 导数，没有取整、没有直通估计。
    必须传入生成订单时用的同一个"交易前"账户状态。
    """
    states = share_states
    fill = execution_price.to(torch.float64)
    if not (0 <= buy_cost < 1 and 0 <= sell_cost < 1):
        raise ValueError('invalid cost rates')
    if not bool((torch.isfinite(fill) & (fill > 0)).all()):
        raise ValueError('execution_price must contain positive finite raw prices')
    q = states['position_shares']
    decision_value = orders['decision_value']
    # 掩码只影响实际成交，不影响已提交的指令。
    buy = orders['order_buy_shares']
    sell = orders['order_sell_shares']
    if can_buy is not None:
        buy = torch.where(can_buy.bool(), buy, torch.zeros_like(buy))
    if can_sell is not None:
        sell = torch.where(can_sell.bool(), sell, torch.zeros_like(sell))
    if not bool((torch.isfinite(states['cash']) & (states['cash'] >= 0)).all()):
        raise ValueError('Execution requires finite nonnegative starting cash')

    # ---- 先结算实际卖出；被屏蔽的卖单不产生可用资金 ----
    sell_amount = sell * fill
    sell_fee = sell_amount.sum(1, keepdim=True) * sell_cost
    cash_after_sell = states['cash'] + sell_amount.sum(1, keepdim=True) - sell_fee

    # ---- 买入：不超过指令，也不超过含费现金预算 ----
    requested_unmasked = orders['order_buy_shares']
    if 'buy_allocation' in orders:
        # 原模型的"预算×分配"分支；T0 下单函数不提供 buy_allocation，不会走这里。
        buy = orders['buy_fraction'] * cash_after_sell * orders['buy_allocation'] / ((1 + buy_cost) * fill)
        requested_unmasked = buy
        if can_buy is not None:
            buy = torch.where(can_buy.bool(), buy, torch.zeros_like(buy))
        # 被屏蔽的分配留在现金，不重新分配。
    requested_buy = buy
    required_cash = (requested_buy * fill).sum(1, keepdim=True) * (1 + buy_cost)
    # 现金不足时所有买单等比缩减；buy_scale < 1 即"现金不够"（强制回补时会造成缺口）
    buy_scale = (cash_after_sell / required_cash.clamp_min(1e-12)).clamp(0, 1)
    buy = (requested_buy * buy_scale).clamp_min(0)
    buy_amount = buy * fill
    buy_fee = buy_amount.sum(1, keepdim=True) * buy_cost
    fees = buy_fee + sell_fee
    # 【T0新增】逐股费用，双轨记账里把费用归到每一笔动作上
    fees_by_stock = buy_amount * buy_cost + sell_amount * sell_cost
    cash_after = cash_after_sell - buy_amount.sum(1, keepdim=True) - buy_fee
    # 只截掉机器舍入误差，真实透支直接报错。
    tolerance = 32 * torch.finfo(cash_after.dtype).eps * cash_after_sell.abs().clamp_min(1)
    if not bool((torch.isfinite(cash_after) & (cash_after >= -tolerance)).all()):
        raise ValueError('Buy fills exceeded available cash')
    cash_after = cash_after.clamp_min(0)
    after_q = q + buy - sell
    value_before = account_value(states, fill)
    value_after = cash_after + (after_q * fill).sum(1, keepdim=True)
    if not bool((torch.isfinite(value_after) & (value_after > 0)).all()):
        raise ValueError('Nonpositive/nonfinite post-fill NAV; stop the episode')
    trade_info = {
        **orders,
        'requested_buy_shares': requested_unmasked,
        'buy_shares': buy, 'sell_shares': sell,
        'cash_after': cash_after,
        'fees': fees,
        'fees_by_stock': fees_by_stock,
        'fill_price': fill,
        'buy_scale': buy_scale.squeeze(1),
        # 两者用同一 VWAP 估值：value_before - value_after == fees
        'value_before': value_before, 'value_after': value_after,
        'turnover': ((buy_amount + sell_amount).sum(1, keepdim=True)
                     / decision_value).squeeze(1),
    }
    return trade_info


# =====================================================================
# 【T0新增】双轨记账：底仓轨 + 回转轨
# =====================================================================
def split_tracks(states, base_shares, price):
    """
    把总账户拆成两条轨（只是拆分，总和不变）：
        底仓轨 base_value = Σ base × P                    （不交易、不持现金）
        回转轨 t0_value   = cash + Σ (持股 - base) × P     （偏离股数 + 全部现金）
        总净值            = base_value + t0_value
    返回 dict：base_value [B]、t0_value [B]、dev_shares [B,M]、t0_cash [B]、
              dev_weight [B]（|偏离| 市值 / 总净值）、cash_weight [B]（现金比）
    """
    price = price.double()
    dev = states['position_shares'] - base_shares
    base_value = (base_shares * price).sum(1)
    t0_cash = states['cash'].squeeze(1)
    t0_value = t0_cash + (dev * price).sum(1)
    nav = base_value + t0_value
    return {
        'base_value': base_value, 't0_value': t0_value, 'nav': nav,
        'dev_shares': dev, 't0_cash': t0_cash,
        'dev_weight': (dev.abs() * price).sum(1) / nav,
        'cash_weight': t0_cash / nav,
    }


def action_pnl_to_close(delta_shares, fill_price, fees_by_stock, close_price):
    """
    每笔动作的收益，从成交时点算到收盘：
        动作收益 = Δ股数 × (收盘价 - 成交价) - 费用
    Δ股数 = 买入 - 卖出（正T 卖出为负，买回为正）。
    例：正T 以 p1 卖 s 股、以 p2 买回 s 股 → -s(Pc-p1) + s(Pc-p2) = s(p1-p2)，与收盘价无关。
    输入 [B,M]，返回逐股 [B,M]（保留梯度）。
    """
    return delta_shares * (close_price.double() - fill_price.double()) - fees_by_stock


def share_bound_violation(states, base_shares, t0_ratio, tol=1e-9):
    """
    股数上下界检查：持股应在 [base(1-r), base(1+r)]。
    返回越界股票数 [B]。正常应恒为 0；只有前一日回补失败留下的缺口叠加当日操作才可能 >0。
    """
    q = states['position_shares'].detach()
    lo = base_shares * (1 - t0_ratio) * (1 - tol) - tol
    hi = base_shares * (1 + t0_ratio) * (1 + tol) + tol
    return ((q < lo) | (q > hi)).sum(1)


def soft_bound_penalty(raw_dev):
    """软约束：raw_dev 超出 [-1,1] 的部分平方，按股票取均值 → [B]。"""
    return torch.relu(raw_dev.abs() - 1.0).square().mean(1)


# =====================================================================
# 【T0新增】递增交易成本（训练用整形成本，不进入账本）
#   ① 边界成本：做T把偏离推向 ±t0_ratio 边界时，边际成本逐级递增
#   ② 尾部成本：强制回补前最后 n 步，回转（朝底仓方向）的成交，成本逐步翻倍
# 成交价和账本不变（回转仍按原价成交，双轨记账恒等式不受影响）；
# 成本只在目标函数里从当日 T0 收益中扣除。
# =====================================================================
def t0_shaping_costs(q_before, trade_info, base_shares, step, restore_step, t0_ratio,
                     dev_c0=0.0, dev_alpha=2.0, dev_levels=5,
                     dev_form='exp', dev_threshold=0.0, dev_power=2.0,
                     dev_use_fee=False, buy_cost=0.0, sell_cost=0.0,
                     tail_c0=0.0, tail_rho=2.0, tail_steps=6):
    """
    q_before   [B,M] 本步成交前的持股（update_state_after_trade 之前传入）
    trade_info      simulate_execution 的返回（用实际成交股数 buy_shares / sell_shares、fill_price）
    返回 {'dev_cost': [B], 'tail_cost': [B]}，单位是金额，调用方再除以昨收净值。

    记 d = (持股 - 底仓) / (t0_ratio × 底仓)，即以 t0_ratio 为单位的偏离，u = |d| ∈ [0,1]。
    一只股票一步内只买或只卖，所以偏离沿一条直线移动，可能中途穿过 0。

    ① 边界成本（只对"远离底仓"的那一段收费，朝底仓走不收）
        记 v = relu(u - u0)，u0 = dev_threshold ∈ [0,1)：偏离不超过阈值时不加价，超过后非线性递增。
        边际额外费率 m(u)（加在正常买卖费率之上）：
            记档宽 w = (1 - u0) / levels（阈值到边界分成 levels 档），n(u) = v / w ∈ [0, levels]
            dev_form='exp'   m(u) = dev_c0 × (alpha^(v/w) - 1)            阶梯的连续拟合，档左端点处与阶梯相等
                             u0=0、alpha=2、levels=5 时 u=1 处 = 31 × dev_c0（原逻辑）
            dev_form='step'  m(u) = dev_c0 × (alpha^ceil(v/w) - 1)        精确阶梯：第 n 档总费率 = c0·alpha^n
                             u0=0.5、levels=5、alpha=2 即手写方案：0-50% ×1，50-60% ×2，…，90-100% ×32
            dev_form='power' m(u) = dev_c0 × (v / (1 - u0))^p，p = dev_power
                             u=1 处 = dev_c0，即 dev_c0 是"打满偏离时的额外费率"
        成本 = 单位股数 × 成交价 × ∫ m(u) du = 单位股数 × 成交价 × dev_c0 × [F(u1) - F(u0)]，闭式：
            exp   F(u) = expm1(k·v)/k - v，k = ln(alpha)/w
            step  F(u) = Σ_j (alpha^j - 1) × clamp(v - (j-1)w, 0, w)    （最后一档不封顶）
            power F(u) = (1 - u0)/(p+1) × (v/(1 - u0))^(p+1)
            同侧移动：relu(F(u1) - F(u0))；穿过 0：F(u1)（回到 0 的那段不收）
            单位股数 = t0_ratio × 底仓

    ② 尾部成本（只对"朝底仓方向"的成交收费，逼模型早点回转而不是拖到最后）
        最后 tail_steps 步（含第 restore_step 步强制回补），第 m 步（m=1..tail_steps）费率
            tail_c0 × tail_rho^(m-1)，tail_steps=6、rho=2 时为 1,2,4,8,16,32 × tail_c0
        成本 = 费率 × 回转股数 × 成交价；回转股数：同侧 relu(|dev0| - |dev1|)，穿过 0 为 |dev0|
        新开偏离不在这里收费：它迟早要回转，会在后面几步被收。
    c0 = 0 即关闭对应成本。
    dev_use_fee=True 时边界成本的 c0 改用该笔的实际费率（买 buy_cost / 卖 sell_cost），
        即总费率 = 原始费率 × alpha^n，"原始费用"就是 c0（与 dev_c0 无关，dev_c0 只作开关之外不再使用）。
    """
    fill = trade_info['fill_price'].double()
    base = base_shares.double()
    q0 = q_before.double()
    q1 = q0 + trade_info['buy_shares'].double() - trade_info['sell_shares'].double()
    dsh0, dsh1 = q0 - base, q1 - base            # 偏离股数（成交前 / 成交后）
    cross = (dsh0 * dsh1) < 0
    zeros = torch.zeros_like(fill)
    out = {'dev_cost': fill.new_zeros(fill.shape[0]), 'tail_cost': fill.new_zeros(fill.shape[0])}

    if dev_c0 > 0 or dev_use_fee:
        if dev_alpha <= 1 or dev_levels <= 0:
            raise ValueError('dev_cost_alpha must be > 1 and dev_cost_levels > 0')
        unit = (t0_ratio * base).clamp_min(1e-12)
        u0, u1 = dsh0.abs() / unit, dsh1.abs() / unit
        if not 0 <= dev_threshold < 1:
            raise ValueError('dev_cost_threshold must be in [0, 1)')
        width = (1.0 - dev_threshold) / dev_levels           # 每档宽度（以 t0_ratio 为单位）
        if dev_form == 'exp':
            k = dev_levels * math.log(dev_alpha) / (1.0 - dev_threshold)   # = ln(alpha)/w
            G = lambda u: torch.expm1(k * torch.relu(u - dev_threshold)) / k - torch.relu(u - dev_threshold)
        elif dev_form == 'step':
            def G(u):
                v = torch.relu(u - dev_threshold)
                total = torch.zeros_like(v)
                for j in range(1, int(dev_levels) + 1):
                    seg = (v - (j - 1) * width).clamp_min(0)
                    if j < dev_levels:
                        seg = seg.clamp_max(width)
                    total = total + (dev_alpha ** j - 1) * seg
                return total
        elif dev_form == 'power':
            if dev_power <= 0:
                raise ValueError('dev_cost_power must be > 0')
            span = 1.0 - dev_threshold
            G = lambda u: span / (dev_power + 1) * (torch.relu(u - dev_threshold) / span) ** (dev_power + 1)
        else:
            raise ValueError(f'Unknown dev_cost_form: {dev_form}')
        outward = torch.where(cross, G(u1), torch.relu(G(u1) - G(u0)))
        if dev_use_fee:   # 原始费用 = 该笔实际费率：买入用 buy_cost，卖出用 sell_cost
            rate = torch.where(trade_info['buy_shares'].double() > 0,
                               fill.new_tensor(buy_cost), fill.new_tensor(sell_cost))
        else:
            rate = dev_c0
        cost = torch.where(base > 0, unit * fill * rate * outward, zeros)
        out['dev_cost'] = cost.sum(1)

    level = step - (restore_step - tail_steps)   # 第几步（1..tail_steps），<1 表示不在尾部窗口
    if tail_c0 > 0 and tail_steps > 0 and level >= 1:
        inward = torch.where(cross, dsh0.abs(), torch.relu(dsh0.abs() - dsh1.abs()))
        out['tail_cost'] = (tail_c0 * tail_rho ** (level - 1) * inward * fill).sum(1)
    return out
