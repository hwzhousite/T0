"""
yy_param_t0.py —— T0 日内回转训练参数

在原 yy_param_v2.py 基础上改写：
    【原逻辑】 原参数，仅加注释
    【T0修改】 默认值为 T0 调整
    【T0新增】 T0 专用参数
"""
import copy
import os
import platform
import json

import torch
from common_module import yy_common as CM
from common_module.mmap_tick_cache import DEFAULT_ROOT
from common_module.reader_tools_V12 import DATASET_NAME
from common_module.trading_clock import (INTRADAY_POSITION_CAPACITY, TRADING_BARS_PER_DAY,
                                         max_decision_history)
import argparse


def get_args(run_mode='train', episode_len=20, model='PM_T0', loadcheck='', mark='', M=200):
    parser = argparse.ArgumentParser(description='Portfolio Parameter (T0)')

    # ------------------------------------------------------------------
    # 运行 / 设备
    # ------------------------------------------------------------------
    parser.add_argument('--num_node', type=int, default=1, help='lt训练时使用的节点数')
    parser.add_argument('--gpu_num', type=int, default=0, help='使用的卡数；7=除最后一张外全部，8=全部')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size of train input data')
    parser.add_argument('--agb', type=int, default=1, help='梯度累积步数 accumulate_grad_batches')
    parser.add_argument('--model', type=str, default=model, help='当前训练的模型')
    parser.add_argument('--price_target', type=str, default='5m', help='价格目标[open,935,5m,60m,day]（本框架未使用）')
    parser.add_argument('--RUN_MODE', type=str, default=run_mode, help='当前训练模式[train,check]')
    parser.add_argument('--mark', type=str, default=mark, help='实验名，决定 checkpoint 文件名')
    parser.add_argument('--loadcheck', type=str, default=loadcheck, help='load check point')
    parser.add_argument('--save_path', type=str, default="./output", help='模型保存目录')
    parser.add_argument('--epno', type=int, default=0, help='训练起始轮数，用于中断后接续训练')

    # ------------------------------------------------------------------
    # 序列 / 决策节奏
    # ------------------------------------------------------------------
    # 【mmap】决策输入 = 前一日完整 49 根 bar + 当日已完成的 bar（含第 0 根开盘前 bar），长度 50..97 随步数增长；
    #   time_step 是位置嵌入容量（49 + 1 + 48 = 98），不再等于每日 bar 数。
    parser.add_argument('--time_step', type=int, default=INTRADAY_POSITION_CAPACITY,
                        help='位置嵌入容量；须 ≥ 最长决策窗口 98 - 2×bars_per_block，默认 98')
    # 【T0修改】默认 1：每根 5 分钟 bar 决策一次 → 每日 48 步（只有 48 根连续竞价 bar 可交易），
    #   第 0..46 步由模型决策，第 47 步（最后一根 bar，含收盘集合竞价）强制回补。
    #   计算量约为原默认 16（每日 3 步）的 16 倍，建议配合 --grad_ckpt 和较短 episode_len。
    parser.add_argument('--bars_per_block', type=int, default=1,
                        help='每步包含几根5分钟交易bar；须整除48；最后一步固定为强制回补')
    parser.add_argument('--episode_len', type=int, default=episode_len, help='每个 episode 的交易天数')
    parser.add_argument('--stride', type=int, default=1, help='训练样本滑动步长（天）')
    parser.add_argument('--stride_val', type=int, default=1, help='stride')
    parser.add_argument('--d_model', type=int, default=32, help='dimension of model')
    # 【T0修改】T0 的基准必须是"底仓买入持有"，T0 超额 = 做T账户 - 不做T账户
    parser.add_argument('--benchmark_mode', type=str, default='buy_and_hold',
                        help='T0 只支持 buy_and_hold（持有同一底仓、同样现金、不交易）')
    # 【T0修改】目标函数固定为超额现金（每天强制完全回转后的 期末现金 - 期初现金），原 ir/return/mean_variance 已删除
    parser.add_argument('--downside_lambda', type=float, default=0.0,
                        help='超额现金目标的下行波动惩罚系数：日超额现金(bp)负值部分的均方根；0 关闭')
    parser.add_argument('--M', type=int, default=M, help='资产组合中的股票数量；all_stocks模式下不限制实际股票数')
    parser.add_argument('--all_stocks', '--all-stocks', action='store_true',
                        help='训练和验证均使用每个窗口全部合格股票，忽略M；要求batch_size=1')
    parser.add_argument('--val_M', type=int, default=2500, help='验证时每个样本中的股票数')
    parser.add_argument('--val_B', type=int, default=1, help='验证时 batch 大小')

    # ------------------------------------------------------------------
    # 成本 / 资金 / 涨跌停
    # ------------------------------------------------------------------
    # 注：一次回转 = 一买一卖，按默认值成本 0.0005+0.0010 = 15bp，门槛较高。
    #     实盘常见：佣金约 1~2.5bp(双边) + 过户费 0.1bp + 印花税 5bp(卖出) + 滑点。
    #     如需贴近实盘可改为 --buy_cost 0.0002 --sell_cost 0.0007，滑点另计。
    parser.add_argument('--buy_cost', type=float, default=0.0005, help='买入成本（比例，含滑点）')
    parser.add_argument('--sell_cost', type=float, default=0.001, help='卖出成本（比例，含印花税和滑点）')
    parser.add_argument('--initial_capital', type=float, default=20_000_000.0, help='初始资金')
    # 【mmap】涨跌停直接读数据集每根 bar 的 f_p_limit_up / f_p_limit_down，不再读外部限价表和 stock_info
    parser.add_argument('--limit_anomaly', choices=['block', 'error'], default='block',
                        help='限价缺失/非法/价格超界：block双侧禁成交并汇总计数；error报错')
    parser.add_argument('--data_root', type=str, default=DEFAULT_ROOT,
                        help='Level2 5 分钟 mmap 数据根目录（含 metadata.json / scaler_info.json）')
    parser.add_argument('--vwap_field', type=str, default='f_p_avg',
                        help='撮合用的逐 bar 不复权 VWAP 字段；块内按成交量聚合（aggregate_vwap）')
    parser.add_argument('--layers', type=int, default=2, help='TSA 编码层数')

    # ------------------------------------------------------------------
    # 【T0新增】日内回转参数
    # ------------------------------------------------------------------
    parser.add_argument('--t0_ratio', type=float, default=0.25,
                        help='单票日内最大偏离底仓比例 r：持仓始终在 [base(1-r), base(1+r)]；须 ≤0.5 保证可回补')
    parser.add_argument('--t0_cash_ratio', type=float, default=0.10,
                        help='初始资金中保留为现金的比例：反T 资金 + 正T 回补时价格上涨的缓冲')
    parser.add_argument('--bound_lambda', type=float, default=1.0,
                        help='上下界软约束系数：模型原始输出 raw_dev 超出 [-1,1] 部分的平方惩罚')
    # 递增交易成本：只用于目标函数（整形成本），不改成交价和账本
    parser.add_argument('--dev_cost_c0', type=float, default=0.0001,
                        help='边界成本单位费率 c0（比例）；边际额外费率 = c0·(alpha^(levels·u)-1)，u=|偏离|/t0_ratio；0 关闭')
    parser.add_argument('--dev_cost_alpha', type=float, default=2.0, help='边界成本逐级放大倍数 alpha（>1）')
    parser.add_argument('--dev_cost_levels', type=int, default=5, help='边界成本档数 n：u=1 处边际费率 = c0·(alpha^n-1)')
    parser.add_argument('--dev_cost_form', choices=['exp', 'step', 'power'], default='exp',
                        help='偏离加价形式（v=relu(u-u0)，档宽 w=(1-u0)/levels）：exp = c0·(alpha^(v/w)-1) 阶梯的连续拟合；'
                             'step = c0·(alpha^ceil(v/w)-1) 精确阶梯；power = c0·(v/(1-u0))^p')
    parser.add_argument('--dev_cost_threshold', type=float, default=0.0,
                        help='偏离加价阈值 u0 ∈ [0,1)：|偏离|/t0_ratio 不超过 u0 时不加价')
    parser.add_argument('--dev_cost_use_fee', type=int, choices=[0, 1], default=0,
                        help='1=边界成本的 c0 用该笔实际费率（买 buy_cost/卖 sell_cost），总费率 = 原始费率 × alpha^n')
    parser.add_argument('--dev_cost_power', type=float, default=2.0,
                        help='power 形式的指数 p（>0；越大越像硬墙）')
    parser.add_argument('--tail_cost_c0', type=float, default=0.0001,
                        help='尾部回转成本单位费率 c0（比例）；0 关闭')
    parser.add_argument('--tail_cost_rho', type=float, default=2.0, help='尾部回转成本逐步放大倍数 rho（≥1）')
    parser.add_argument('--tail_cost_steps', type=int, default=6,
                        help='尾部窗口步数 n（含第 47 步强制回补），第 m 步费率 = c0·rho^(m-1)')
    # 【T0新增】尾盘回转选项
    parser.add_argument('--limit_force_cost', type=float, default=0.001,
                        help='尾盘强制回转时，本会被涨跌停/无量挡住的成交金额 × 该费率，从超额现金目标里扣除（不进账本）；0 关闭')
    parser.add_argument('--restore_ratio', type=float, default=1.0,
                        help='尾盘回转目标 = 当日底仓 × 该比例；1.0 = 回到底仓（原逻辑）')
    parser.add_argument('--restore_rebase', type=int, choices=[0, 1], default=1,
                        help='1=收盘后回转目标成为次日底仓；0=底仓不变（次日开盘带缺口/隔夜携带）')
    parser.add_argument('--ste_mode', choices=['inward', 'plain'], default='inward',
                        help='输出截断的反向方式：inward=越界后只放行把输出拉回界内的梯度（防越界失控）；plain=原始 STE')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='梯度范数裁剪阈值（防止跨 K步×N天 反传的梯度爆炸把权重写成 NaN）；0 关闭')
    parser.add_argument('--grad_ckpt', action='store_true',
                        help='编码器梯度检查点：逐 bar 决策计算图很大时用时间换显存')

    # Add by ZenithHorizon
    parser.add_argument('--valid_episode_len', type=int, default=10, help='验证 episode 长度（当前未使用）')
    parser.add_argument('--valid_stride', type=int, default=5, help='valid stride')
    parser.add_argument('--stride_shift', type=bool, default=True, help='shift stride')

    # ------------------------------------------------------------------
    # 优化
    # ------------------------------------------------------------------
    parser.add_argument('--num_workers', type=int, default=2, help='data loader num workers')
    parser.add_argument('--train_epochs', type=int, default=1000, help='train epochs')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0005, help='optimizer learning rate')
    parser.add_argument('--lr_decay', type=float, default=0.985, help='学习率衰减率')
    parser.add_argument('--lr_patience', type=int, default=3, help='连续几个epoch未优化时，学习率衰减')
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout rate')
    parser.add_argument('--GPU', type=str, default='A',
                        help='[a|A|0,1,2..], A表示全部，a表示除最后一个卡之外的卡，0,1,2...表示具体卡号')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='optimizer weight decay')
    parser.add_argument('--kfold', type=int, default=1, help='k-fold 序号（从1开始）；0 表示不使用 k-fold')

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 参数合法性
    # ------------------------------------------------------------------
    if args.all_stocks and args.batch_size != 1:
        parser.error('--all_stocks 要求 --batch_size=1；可用 --agb 设置梯度累积')
    # 【T0新增】
    if not 0 < args.t0_ratio <= 0.5:
        parser.error('--t0_ratio 须在 (0, 0.5]：超过 0.5 时先正T再反T可能卖不回底仓')
    if not 0 <= args.t0_cash_ratio < 1:
        parser.error('--t0_cash_ratio 须在 [0, 1)')
    if TRADING_BARS_PER_DAY % args.bars_per_block or TRADING_BARS_PER_DAY // args.bars_per_block < 2:
        parser.error('--bars_per_block 须整除 48，且每日至少 2 步（≥1 决策步 + 1 强制回补步）')
    if args.time_step < max_decision_history(args.bars_per_block):
        parser.error(f'--time_step 须 ≥ 最长决策窗口 {max_decision_history(args.bars_per_block)}')
    if args.episode_len < 2:
        parser.error('--episode_len 须 ≥ 2（读取器要求 历史日 + 至少 2 个决策日，且 IR 至少需要 2 个日收益）')
    if args.dev_cost_c0 < 0 or args.tail_cost_c0 < 0:  # noqa
        parser.error('--dev_cost_c0 / --tail_cost_c0 须 ≥ 0')
    if args.dev_cost_alpha <= 1 or args.dev_cost_levels <= 0:
        parser.error('--dev_cost_alpha 须 > 1 且 --dev_cost_levels 须 > 0')
    if not 0 <= args.dev_cost_threshold < 1 or args.dev_cost_power <= 0:
        parser.error('--dev_cost_threshold 须在 [0,1)，--dev_cost_power 须 > 0')
    if args.tail_cost_rho < 1 or not 0 <= args.tail_cost_steps <= TRADING_BARS_PER_DAY // args.bars_per_block - 1:
        parser.error('--tail_cost_rho 须 ≥ 1；--tail_cost_steps 须在 [0, 每日步数-1]')
    if args.benchmark_mode != 'buy_and_hold':
        parser.error('T0 模式下 --benchmark_mode 只能是 buy_and_hold')

    if args.gpu_num == 7:
        args.GPU = 'a'
    elif args.gpu_num == 8:
        args.GPU = 'A'
    if args.stride_val == 0:
        args.stride_val = args.stride

    # 相对路径统一转为相对本文件所在目录
    main_path = os.path.dirname(os.path.abspath(__file__))
    if args.loadcheck.startswith('./'):
        args.loadcheck = os.path.join(main_path, args.loadcheck[2:])
    if args.save_path.startswith('./'):
        args.save_path = os.path.join(main_path, args.save_path[2:])

    # 接续训练且未指定 loadcheck 时，自动加载同名 checkpoint
    if args.loadcheck == '' and args.RUN_MODE == 'train' and args.mark != '' and args.epno > 0:
        args.loadcheck = os.path.join(str(args.save_path), f"{args.mark}.pth")

    # ------------------------------------------------------------------
    # 数据集：Level2 5 分钟 mmap（tick121-mmap-f64-v1），样本 [M, L, 49, 121]，Float64
    #   每日 49 根 bar：第 0 根只提供观测（开盘前），第 1..48 根为可交易的连续竞价 bar；
    #   股票池由读取器按"窗口内每天 49 根 bar 齐全且非北交所"自动确定，不再有 jiaoji_mode / stop_limit。
    #   成交量 f_v_trd_vol 单位是股；无成交量的 bar 由归一化器自动视为 padding。
    # ------------------------------------------------------------------
    args.dataset_name = DATASET_NAME
    args.scaler_info_path = os.path.join(args.data_root, 'scaler_info.json')

    # k 折：[训练区间, 验证区间, 第二验证区间]
    # 数据从 2015 年开始，训练起点统一为 20150101（原 20100104 早于数据起点）；
    # 扩展窗口：每折训练区间向后延伸，验证区间为紧随其后的 1~2 年，第二验证区间取验证区间的最后一年。
    k_fold_dates = [
        [[20150101, 20191231], [20200101, 20211231], [20210101, 20211231]],
        [[20150101, 20211231], [20220101, 20231231], [20230101, 20231231]],
        [[20150101, 20221231], [20230101, 20241231], [20240101, 20241231]],
        [[20150101, 20231231], [20240101, 20251231], [20250101, 20251231]],
        [[20150101, 20251231], [20260101, 20260531], [20260101, 20260531]],
    ]
    if args.RUN_MODE == 'train' and args.kfold > 0:
        assert args.kfold <= len(k_fold_dates)
        args.train_date_area, args.valid_date_area, args.valid_date_area_2 = k_fold_dates[args.kfold - 1]
        print(f"K-fold trainging, K=#{args.kfold}")

    args.train_data_param = {args.dataset_name: ''}
    args.valid_data_param = {args.dataset_name: ''}
    args.test_data_param = {args.dataset_name: ''}

    # 121 个通道，顺序以 scaler_info.json 为准（读取器会校验与数据集 metadata 的字段顺序一致）
    with open(args.scaler_info_path, encoding='utf-8-sig') as stream:
        args.src_field_list = list(json.load(stream))
    if len(args.src_field_list) != 121:
        parser.error(f'{args.scaler_info_path}: 应有 121 个字段，实际 {len(args.src_field_list)}')
    field = args.src_field_list.index                                           # 字段缺失直接报错
    args.execution_price_index = field('f_p_close')    # 撮合/估值用不复权收盘价
    args.vwap_index = field(args.vwap_field)           # 逐 bar 不复权 VWAP（块内按成交量聚合成成交价）
    args.volume_index = field('f_v_trd_vol')           # 成交量（股）：VWAP 权重、padding 判定
    args.amount_index = field('f_v_trd_amt')           # 成交额
    args.open_price_index = field('f_p_open_adj')      # 复权开盘价（模型特征）
    args.close_price_index = field('f_p_close_adj')    # 复权收盘价（模型特征）
    args.minute_index = field('f_d_bar_idx')           # 日内第几根 bar：0..48，用于分钟嵌入
    # 需做价格相对化的字段：复权价族，统一除以窗口末尾最后一根有量 bar 的复权收盘价
    args.priceRelatedField = ['f_p_open_adj', 'f_p_high_adj', 'f_p_low_adj', 'f_p_close_adj',
                              'f_p_prev_close_adj', 'f_p_avg_adj']
    args.base_price_field = 'f_p_close_adj'
    args.price_base_fields = {}        # 价格字段 -> 基准字段；为空则全部用 base_price_field
    args.volume_field = 'f_v_trd_vol'
    # 不进入模型的通道：
    #   标识/时钟   f_d_code_int, f_d_code_id, f_d_bar_ps, f_d_bar_idx（只用来做分钟嵌入）
    #   仅撮合用    不复权价族、涨跌停价（模型看不到限价）、复权因子
    #   scaler 为 NONE 的未归一化标记位  f_s_is_suspend, f_s_is_st, f_s_padding_flag, f_s_trd_sz_unstable_day
    args.mask_channel = [
        'f_d_code_int', 'f_d_code_id', 'f_d_bar_ps', 'f_d_bar_idx',
        'f_p_open', 'f_p_high', 'f_p_low', 'f_p_close', 'f_p_prev_close', 'f_p_avg',
        'f_p_limit_up', 'f_p_limit_down', 'f_p_adj_factor',
        'f_s_is_suspend', 'f_s_is_st', 'f_s_padding_flag', 'f_s_trd_sz_unstable_day',
    ]
    args.fractional_shares = True     # 允许碎股，不按 100 股取整
    args.execution_price_is_raw = True  # f_p_close / f_p_avg 均为不复权价

    # ------------------------------------------------------------------
    # 运行环境
    # ------------------------------------------------------------------
    args.sm_stock_code = None  # 资产组合中的股票代码
    args.shuffle = True  # 是否shuffle数据集
    args.fast_running_its = 0  # 0=正常训练；>0 时只跑这么多个 batch，用于快速跑通流程
    args.useGPU = False
    args.device = 'cpu'
    args.multi_device = False
    args.device_list = []
    if torch.cuda.is_available():
        args.useGPU = True
        args.device_list = CM.make_device_list(args.GPU)
        args.multi_device = len(args.device_list) > 1
        args.device = 'cuda:' + str(args.device_list[0])
        if args.model.startswith('PP_') and args.RUN_MODE == 'check':
            args.device_list = [0]
            args.multi_device = False
            args.device = 'cuda:0'

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    if args.mark == '':
        args.mark = f"{args.model}_{CM.timestr(1)}"
    if args.RUN_MODE == 'train':
        CM.save_base_args(args)   # 保存本次训练的基础参数，便于复现

    return args


# def try_load_mark_args(args, load_model_file):
#     model_base_args = ["model", "time_step", "d_model",
#                        "price_target", "DS", "cross_stock_attn",
#                        "global_stock_space", "firstWeight", "ci",
#                        "layers"]
#     if load_model_file != '':
#         # 加载模型基础参数
#         base_args = CM.load_base_args(load_model_file)
#         if base_args is not None:
#             for base_arg_name in base_args.keys():
#                 if base_arg_name in model_base_args:
#                     setattr(args, base_arg_name, base_args[base_arg_name])
#     return args


def adjust_learning_rate_dynamic(optimizer, args, printout=True, rank=0, g_single_gpu=0):
    """
    动态调整学习率：按 args.lr_decay 乘性衰减
    :param optimizer: 优化器
    :param args: 参数
    :param printout: 是否打印信息
    :param rank: 进程id
    :param g_single_gpu: 单卡训练时负责打印的进程号
    """

    current_lr = optimizer.param_groups[0]['lr']
    new_lr = current_lr * args.lr_decay
    for param_group in optimizer.param_groups:
        param_group['lr'] = new_lr
    if printout and rank == g_single_gpu:
        print(f'{CM.timestr()}Updating learning rate to {new_lr:.7f}')
