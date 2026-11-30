"""Aggregate raw Level2 bar VWAPs into a settlement-period VWAP."""
import torch


def aggregate_vwap(bar_vwap, volume, fallback):
    """Return (VWAP, available) for [..., bars] inputs; volume is in shares.

    Zero-volume bars, including their forward-filled prices, do not contribute.
    Positive volume with an invalid VWAP makes the entire block unavailable.
    """
    if (bar_vwap.shape != volume.shape or volume.ndim < 1 or volume.shape[-1] == 0
            or fallback.shape != volume.shape[:-1]):
        raise ValueError('VWAP/volume block and fallback shapes do not match')
    bar_vwap, volume, fallback = bar_vwap.double(), volume.double(), fallback.double()
    valid_volume = torch.isfinite(volume) & (volume >= 0)
    traded = valid_volume & (volume > 0)
    valid_price = torch.isfinite(bar_vwap) & (bar_vwap > 0)
    weights = torch.where(traded, volume, 0.)
    total = weights.sum(-1)
    available = valid_volume.all(-1) & (~traded | valid_price).all(-1) & (total > 0)
    numerator = (torch.where(traded & valid_price, bar_vwap, 0.) * weights).sum(-1)
    quote = numerator / total.clamp_min(torch.finfo(total.dtype).tiny)
    return torch.where(available, quote, fallback), available
