"""D2 311-field Float64 daily bars, joined by symbol AND exchange trading date.

Missing sessions are never replaced by a later stock observation.
"""
import json
import os
from pathlib import Path
import numpy as np

DEFAULT_DAILY_ROOT = '/data/yy_data/qd/train/wd_311f_20260819/wd_311f_260821'
DEFAULT_CALENDAR = '/data/raw_generated_data/tushare_data/cfg/calendar.json'
CONFIG = json.loads(Path(__file__).with_name('daily_fields.json').read_text())


class DailyStore:
    def __init__(self, root=DEFAULT_DAILY_ROOT, calendar=DEFAULT_CALENDAR):
        self.root = Path(root)
        self.fields = CONFIG['src_field_list']
        scaler = json.loads((self.root/'scaler_info.json').read_text(encoding='utf-8-sig'))
        if list(scaler) != self.fields:
            raise ValueError('Daily dataset/scaler must have the D2 311-field order')
        self.calendar = np.array(sorted(int(d) for d in json.loads(Path(calendar).read_text())), dtype=np.int64)
        index = json.loads((self.root/'index.json').read_text())
        first = min(span[0] for span in index.values())
        last = max(span[1] for span in index.values())
        self.calendar = self.calendar[(self.calendar >= first) & (self.calendar <= last)]
        self._cache = {}
        self._dates = {}
        self._pid = os.getpid()

    def _stock(self, code):
        if self._pid != os.getpid():
            self._cache, self._pid = {}, os.getpid()
        if code not in self._cache:
            path = self.root/'bin_data'/f'{code}.bin'
            if not path.is_file():
                self._cache[code] = None
            else:
                if path.stat().st_size % (311*8):
                    raise ValueError(f'{path}: not a Float64 311-field file')
                x = np.memmap(path, mode='r', dtype=np.float64).reshape(-1,311)
                # Keep compact dates after evicting a mapping. A full-market
                # replay otherwise rescans every stock's entire file every day.
                if code not in self._dates:
                    dates = (x[:,5]*10000+x[:,6]*100+x[:,7]).astype(np.int32)
                    if not len(dates) or np.any(np.diff(dates) <= 0):
                        raise ValueError(f'{path}: unordered/duplicate daily dates')
                    self._dates[code] = dates
                # Bound open mappings/descriptors in long-lived data workers.
                if len(self._cache) >= 512:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[code] = x, self._dates[code]
        return self._cache[code]

    def _positions(self, days):
        positions = np.searchsorted(self.calendar, days)
        if (not len(days) or np.any(positions >= len(self.calendar))
                or not np.array_equal(self.calendar[positions], days)
                or np.any(np.diff(positions) != 1)):
            raise ValueError('Daily dates must be consecutive covered exchange sessions')
        return positions

    def _read_dates(self, codes, dates):
        result = np.zeros((len(codes), len(dates), len(self.fields)), dtype=np.float32)
        for i, code in enumerate(codes):
            item = self._stock(code)
            if item is None:
                continue
            x, stock_dates = item
            rows = np.searchsorted(stock_dates, dates)
            valid = rows < len(stock_dates)
            valid[valid] &= stock_dates[rows[valid]] == dates[valid]
            result[i,valid] = x[rows[valid]]
        return result

    def read(self, codes, cutoff_days, lookback):
        positions = self._positions(cutoff_days)
        start = positions[0] + 1 - lookback
        if lookback < 1 or start < 0:
            raise ValueError('Insufficient daily history for the requested lookback')
        return self._read_dates(codes, self.calendar[start:positions[-1]+1])
