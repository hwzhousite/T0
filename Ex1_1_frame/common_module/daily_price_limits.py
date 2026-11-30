"""Execution limits read directly from unnormalized Level2 dataset fields."""
import torch


class DatasetPriceLimits:
    """Extract the current block's raw limit prices, with no external file lookup."""

    def __init__(self, fields):
        self.fields = list(fields)
        self.upper_index = self.fields.index('f_p_limit_up')
        self.lower_index = self.fields.index('f_p_limit_down')

    def lookup(self, raw_bars):
        """Return per-bar upper/lower/presence tensors from [..., bars, channels]."""
        if raw_bars.ndim < 2 or raw_bars.shape[-1] != len(self.fields):
            raise ValueError('Limit extraction expects raw bars with the configured field count')
        upper = raw_bars[..., self.upper_index].double()
        lower = raw_bars[..., self.lower_index].double()
        present = ~torch.isnan(upper) & ~torch.isnan(lower)
        return upper, lower, present


def limit_execution_masks(prices, fill_price, available, upper, lower, present,
                          anomaly_policy='block', *, bar_has_volume=None):
    """Compare raw closes/VWAP to the dataset's limits for the same block.

    prices: [B,M,K]; fill_price/available: [B,M]. Limits/present may be
    [B,M,K] or [B,M] (broadcast over the block). Valid limits must be
    consistent across traded bars; zero is an unlimited boundary on that side.
    No future bar is used to repair missing data. Zero-volume bars are ignored.
    This is settlement information, read only after orders have been fixed.
    """
    if anomaly_policy not in ('block', 'error'):
        raise ValueError('limit_anomaly must be block or error')
    prices, fill_price = prices.double(), fill_price.double()
    if (prices.ndim < 1 or prices.shape[-1] == 0
            or prices.shape[:-1] != fill_price.shape or available.shape != fill_price.shape):
        raise ValueError('Price block and fill/availability shapes do not match')

    def per_bar(value):
        if value.shape == fill_price.shape:
            return value.unsqueeze(-1).expand_as(prices)
        if value.shape != prices.shape:
            raise ValueError('Limit tensors must match the price block or portfolio shape')
        return value

    upper, lower = per_bar(upper.double()), per_bar(lower.double())
    traded = torch.ones_like(prices, dtype=torch.bool) if bar_has_volume is None else per_bar(bar_has_volume.bool())
    present = (per_bar(present.bool()) | ~traded).all(-1)
    available = available & traded.any(-1)
    first = traded.long().argmax(-1, keepdim=True)
    upper_ref, lower_ref = upper.gather(-1, first).squeeze(-1), lower.gather(-1, first).squeeze(-1)
    tolerance = torch.maximum(torch.full_like(upper, 1e-7),
                              4 * torch.finfo(torch.float32).eps * torch.maximum(upper, lower))
    tolerance_ref = tolerance.gather(-1, first).squeeze(-1)
    valid_values = ((torch.isfinite(upper) & torch.isfinite(lower)
                     & (upper >= 0) & (lower >= 0)
                     & ((upper == 0) | (lower == 0) | (upper >= lower))) | ~traded).all(-1)
    consistent = ((((upper - upper_ref.unsqueeze(-1)).abs() <= tolerance)
                   & ((lower - lower_ref.unsqueeze(-1)).abs() <= tolerance)) | ~traded).all(-1)
    valid_limits = present & valid_values & consistent
    valid_quotes = ((torch.isfinite(prices) & (prices > 0)) | ~traded).all(-1)
    valid_quotes &= torch.isfinite(fill_price) & (fill_price > 0)
    outside = (traded & (((upper > 0) & (prices > upper + tolerance))
                         | ((lower > 0) & (prices < lower - tolerance)))).any(-1)
    outside |= ((upper_ref > 0) & (fill_price > upper_ref + tolerance_ref)
                | (lower_ref > 0) & (fill_price < lower_ref - tolerance_ref))
    reasons = {
        'missing_limits': available & ~present,
        'invalid_limits': available & present & ~valid_limits,
        'invalid_quotes': available & ~valid_quotes,
        'price_outside_limits': available & valid_limits & valid_quotes & outside,
    }
    anomaly = torch.stack(list(reasons.values())).any(0)
    if anomaly_policy == 'error' and bool(anomaly.any()):
        counts = {key: int(mask.sum().item()) for key, mask in reasons.items()}
        raise ValueError(f'Training limit anomaly: {counts}')
    usable = available & ~anomaly
    at_up = usable & (upper_ref > 0) & (fill_price >= upper_ref - tolerance_ref)
    at_down = usable & (lower_ref > 0) & (fill_price <= lower_ref + tolerance_ref)
    return usable & ~at_up, usable & ~at_down, dict(
        **reasons, at_limit_up=at_up, at_limit_down=at_down)
