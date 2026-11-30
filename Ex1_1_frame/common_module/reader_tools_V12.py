"""Training reader for the stock/day-indexed tick121 Float64 mmap snapshot.

Each sample is [M,L,49,121]: one history day, then decision days.
Only indexes are loaded at startup. Feature windows are copied once into owned
batch tensors; raw mmap arrays remain read-only and are reopened per worker.
"""
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .daily_data import DailyStore
from .mmap_tick_cache import MmapDataset, DEFAULT_ROOT, FORMAT

DATASET_NAME = 'tick_121f_mmap'


class DatasetConfig:
    def get_config(self, dataset_name, data_root=None, scaler_file=None):
        if dataset_name != DATASET_NAME:
            raise ValueError(f'Expected data_name={DATASET_NAME}, got {dataset_name}')
        root = Path(data_root or DEFAULT_ROOT).resolve()
        dataset = MmapDataset(root)
        scaler = Path(scaler_file) if scaler_file else root/'scaler_info.json'
        with scaler.open(encoding='utf-8-sig') as stream:
            fields = list(json.load(stream))
        if len(fields) != 121 or fields != dataset.fields:
            raise ValueError('scaler field order differs from mmap dataset fields')
        return dict(data_root=str(root), scaler_file=str(scaler.resolve()),
                    channels=121, period='five_minute', bars_per_day=49,
                    bar0_value=0, accuracy='d', raw_data='Y', format=FORMAT,
                    fields=fields, snapshot_id=dataset.info['snapshot_id'],
                    first=int(dataset.calendar[0]), last=int(dataset.calendar[-1]))


class MmapWindowDataset(Dataset):
    def __init__(self, root, calendar, symbols, windows, samples, length,
                 stock_count, all_stocks=False, day_bar_shape=True, next_open_bars=0,
                 daily_store=None, daily_lookback=None):
        self.root = root
        self.calendar = calendar
        self.symbols = symbols
        self.windows = windows
        self.samples = samples
        self.length = length
        self.stock_count = stock_count
        self.all_stocks = all_stocks
        self.day_bar_shape = day_bar_shape
        self._mmap = None
        self._pid = None
        self.next_open_bars = next_open_bars
        self.daily_store = daily_store
        self.daily_lookback = daily_lookback

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_mmap'] = state['_pid'] = None
        return state

    def selected_stocks(self, idx):
        start, group = self.samples[idx]
        ids = self.windows[start]
        if not self.all_stocks:
            begin = group*self.stock_count
            ids = (ids[-self.stock_count:] if begin+self.stock_count > len(ids)
                   else ids[begin:begin+self.stock_count])
        return ids

    def __getitem__(self, idx):
        if self._mmap is None or self._pid != os.getpid():
            self._mmap = MmapDataset(self.root)
            self._pid = os.getpid()
        start, _ = self.samples[idx]
        days = self.calendar[start:start+self.length]
        ids = self.selected_stocks(idx)
        # Own the output buffer, allowing transforms without mutating mmap data.
        values = np.empty((len(ids), self.length, 49, 121), dtype=np.float64)
        codes = [self.symbols[int(sid)] for sid in ids]
        for row, code in enumerate(codes):
            window = self._mmap.read_window(code, days)
            np.copyto(values[row], window)
        tensor = torch.from_numpy(values)
        if not self.next_open_bars and self.daily_store is None:
            return tensor if self.day_bar_shape else tensor.flatten(1, 2)
        batch = {'intraday': tensor}
        if self.daily_store is not None:
            histories = self.daily_store.read(codes, days[:-1], self.daily_lookback)
            batch['daily'] = torch.from_numpy(histories)
        if self.next_open_bars:
            # The extra session supplies only the last decision's opening mark.
            next_day = self.calendar[start + self.length]
            boundary = 1 + self.next_open_bars
            next_open = np.full((len(ids), boundary, values.shape[-1]), np.nan, dtype=values.dtype)
            for row, code in enumerate(codes):
                bars = self._mmap.get_day(code, next_day)
                if bars is not None:
                    np.copyto(next_open[row], bars[:boundary])
            batch['next_open'] = torch.from_numpy(next_open)
        return batch


class StockDataReader:
    def __init__(self, args):
        self.args = copy.deepcopy(args)
        self.args.all_stocks = getattr(args, 'all_stocks', False)
        self.args.day_bar_shape = getattr(args, 'day_bar_shape', True)
        if self.args.all_stocks and args.batch_size != 1:
            raise ValueError('all_stocks requires batch_size=1')
        if args.L < 3 or args.sicount < 1 or args.stride < 1 or args.num_workers < 0:
            raise ValueError('Need history + decision days, positive M/stride, nonnegative workers')
        if getattr(args, 'jiaoji_mode', '') or getattr(args, 'zero_check_cols', None):
            raise ValueError('mmap reader uses actual stock-day coverage; legacy suspend/zero scans are unsupported')
        config = DatasetConfig().get_config(args.data_name, getattr(args, 'data_root', None),
                                            getattr(args, 'scaler_info_path', None))
        self.args.data_root = config['data_root']
        self.args.scaler_file = config['scaler_file']
        self.args.channels, self.args.bars_per_day = 121, 49
        self.args.accuracy, self.args.bar0_value = 'd', 0
        dataset = MmapDataset(self.args.data_root)
        self.symbols = tuple(dataset.symbols)
        self.all_dates_list = np.array(dataset.calendar, copy=True)
        self.all_dates_index = {int(day): i for i, day in enumerate(self.all_dates_list)}
        self.need_day_len = args.L
        self.next_open_bars = getattr(args, 'next_open_bars', 0)
        self.daily_store = None
        if getattr(args, 'daily_data_root', None):
            self.daily_store = DailyStore(args.daily_data_root, args.daily_calendar)
            positions = {int(day): i for i, day in enumerate(self.daily_store.calendar)}
            self.daily_positions = np.array([positions.get(int(day), -1) for day in self.all_dates_list])
        self.stride_offset = -1
        self._window_cache = {}
        # A listing interval alone is insufficient: reject holes/partial days
        # anywhere in the episode. True zero-volume bars are still kept.
        self.eligible = np.asarray(dataset.lookup >= 0)
        beijing = np.array([symbol.upper().endswith('.BJ') for symbol in self.symbols], dtype=bool)
        self.eligible[beijing] = False
        for year in dataset.manifest['shards']:
            cols = np.flatnonzero(self.all_dates_list//10000 == int(year))
            if not len(cols):
                continue
            rows = np.asarray(dataset.lookup[:, cols])
            counts = dataset.shard(year)['bar_counts']
            self.eligible[:, cols] &= counts[np.maximum(rows, 0)] == 49
        print(f'[mmap训练] {self.args.data_root} snapshot={config["snapshot_id"]} '
              f'股票={len(self.symbols)} 交易日={len(self.all_dates_list)} '
              f'范围={config["first"]}..{config["last"]}；只加载索引，特征按需读取', flush=True)

    def _windows(self, first, last):
        key = (first, last)
        if key not in self._window_cache:
            windows = {}
            minimum = 1 if self.args.all_stocks else self.args.sicount
            lookahead_days = int(self.next_open_bars > 0)
            for start in range(len(self.all_dates_list) - self.need_day_len + 1 - lookahead_days):
                # All decision days and the final valuation session stay inside the split.
                if self.all_dates_list[start + 1] < first:
                    continue
                if self.all_dates_list[start + self.need_day_len - 1 + lookahead_days] > last:
                    break
                if self.daily_store is not None:
                    cutoffs = self.daily_positions[start:start + self.need_day_len - 1]
                    if cutoffs[0] + 1 < self.args.daily_lookback or np.any(np.diff(cutoffs) != 1):
                        continue
                ids = np.flatnonzero(self.eligible[:, start:start+self.need_day_len].all(1)).astype(np.int32)
                if len(ids) >= minimum:
                    windows[start] = ids
            self._window_cache[key] = windows
        return self._window_cache[key]

    def create_data_loader(self, start_time, end_time, refresh=False, stride_shift=True):
        started = time.perf_counter()
        if start_time > end_time or end_time > self.all_dates_list[-1]:
            raise ValueError('Invalid split or split ends beyond mmap snapshot')
        windows = self._windows(start_time, end_time)
        if stride_shift:
            self.stride_offset = (self.stride_offset+1) % self.args.stride
        offset = self.stride_offset if stride_shift else 0
        selected = list(windows)[offset::self.args.stride]
        # Match the old random stock-group sampling; all_stocks retains order.
        sampled = {i: (np.random.permutation(windows[i]) if refresh and not self.args.all_stocks
                       else windows[i]) for i in selected}
        samples = []
        for start, ids in sampled.items():
            groups = 1 if self.args.all_stocks else (len(ids)+self.args.sicount-1)//self.args.sicount
            samples.extend((start, group) for group in range(groups))
        if not samples:
            raise ValueError(f'No episodes in [{start_time},{end_time}] with history + '
                             f'{self.need_day_len-1} decision days, M={self.args.sicount}, '
                             f'all_stocks={self.args.all_stocks}')
        dataset = MmapWindowDataset(self.args.data_root, self.all_dates_list,
            self.symbols, sampled, samples, self.need_day_len, self.args.sicount,
            self.args.all_stocks, self.args.day_bar_shape, self.next_open_bars,
            self.daily_store, getattr(self.args, 'daily_lookback', None))
        loader = DataLoader(dataset, batch_size=self.args.batch_size, shuffle=self.args.shuffle,
            num_workers=self.args.num_workers,
            prefetch_factor=1 if self.args.num_workers else None)
        print(f'[mmap训练] split={start_time}..{end_time} 窗口={len(sampled)} '
              f'样本={len(samples)} batch={len(loader)} 初始化={time.perf_counter()-started:.2f}s', flush=True)
        return loader


class DataReader:
    @staticmethod
    def create_data_reader(args):
        return StockDataReader(args)


class CheckData:
    """Optional tensor/date alignment checks using the snapshot's own calendar."""
    def __init__(self, *, args):
        self.args = args
        config = DatasetConfig().get_config(args.data_name, getattr(args, 'data_root', None),
                                            getattr(args, 'scaler_info_path', None))
        self.fields = config['fields']
        self.calendar = MmapDataset(config['data_root']).calendar

    def validation_data_minute(self, tensor, *, start_time=0, end_time=99999999,
                               look_back_windows=None):
        length = look_back_windows or self.args.L
        if not getattr(self.args, 'day_bar_shape', True):
            tensor = tensor.reshape(tensor.shape[0], tensor.shape[1], length, 49, 121)
        if tensor.ndim != 5 or tuple(tensor.shape[2:]) != (length, 49, 121):
            raise ValueError('Expected [B,M,L,49,121]')
        idx = self.fields.index
        dates = (tensor[..., idx('f_d_year')]*10000 + tensor[..., idx('f_d_month')]*100
                 + tensor[..., idx('f_d_day')]).long()
        expected = torch.arange(49, device=tensor.device).view(1,1,1,49)
        if not bool((tensor[..., idx('f_d_bar_idx')] == expected).all()):
            raise ValueError('Invalid bar order')
        if not bool((dates == dates[:, :1, :, :1]).all()):
            raise ValueError('Stock/bar dates differ')
        for batch in dates[:, 0, :, 0].cpu().numpy():
            begin = int(np.searchsorted(self.calendar, batch[0]))
            if not np.array_equal(self.calendar[begin:begin+length], batch):
                raise ValueError('Nonconsecutive trading dates')
            if batch[1] < start_time or batch[-1] > end_time:
                raise ValueError('Decision or label dates outside split')
