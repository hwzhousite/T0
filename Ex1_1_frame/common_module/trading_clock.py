"""49 observed bars per day; only the 48 continuous-session bars are tradable."""
import torch


DATA_BARS_PER_DAY = 49
TRADING_BARS_PER_DAY = 48
FIRST_TRADING_BAR = 1
INTRADAY_POSITION_CAPACITY = DATA_BARS_PER_DAY + FIRST_TRADING_BAR + TRADING_BARS_PER_DAY


def decision_window(previous_day, current_day, completed_trading_bars):
    """Full previous session followed by today through the last completed bar."""
    if (previous_day.shape != current_day.shape or previous_day.ndim < 2
            or previous_day.shape[-2] != DATA_BARS_PER_DAY):
        raise ValueError('Decision history expects matching 49-bar day tensors')
    if (not isinstance(completed_trading_bars, int)
            or not 0 <= completed_trading_bars < TRADING_BARS_PER_DAY):
        raise ValueError('Completed continuous-session bars must be in 0..47')
    raw_start = FIRST_TRADING_BAR + completed_trading_bars
    return torch.cat([previous_day, current_day[..., :raw_start, :]], dim=-2)


def max_decision_history(bars_per_block):
    """Longest prefix ends immediately before the penultimate execution block."""
    if bars_per_block <= 0 or TRADING_BARS_PER_DAY % bars_per_block or bars_per_block >= TRADING_BARS_PER_DAY:
        raise ValueError('A schedule needs at least two equal execution blocks')
    return DATA_BARS_PER_DAY + FIRST_TRADING_BAR + TRADING_BARS_PER_DAY - 2 * bars_per_block
