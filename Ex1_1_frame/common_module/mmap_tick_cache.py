"""Read-only stock/day-indexed Float64 mmap dataset for backtests and future training."""
import json,time
from pathlib import Path
from collections import OrderedDict
from collections.abc import Mapping
import numpy as np

FORMAT='tick121-mmap-f64-v1'
DEFAULT_ROOT='/data/ch_tick_121f_5m_mmap_2015_2026'


class MmapDataset:
    def __init__(self,root):
        self.root=Path(root);self.info=json.loads((self.root/'metadata.json').read_text())
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.info['format']!=FORMAT or self.manifest['snapshot_id']!=self.info['snapshot_id'] or self.manifest['state']!='complete':
            raise ValueError('mmap cache is incomplete or mixed')
        self.fields=self.info['fields'];self.symbols=self.info['symbols'];self.sid={c:i for i,c in enumerate(self.symbols)}
        self.calendar=np.load(self.root/'calendar.npy',mmap_mode='r');self.lookup=np.load(self.root/'lookup.npy',mmap_mode='r')
        if self.lookup.shape!=(len(self.symbols),len(self.calendar)):raise ValueError('Global lookup shape differs')
        self.cali={int(d):i for i,d in enumerate(self.calendar)};self._shards={}
    def shard(self,year):
        year=str(year)
        if year not in self.manifest['shards']:raise ValueError(f'Year not in mmap cache: {year}')
        if year not in self._shards:
            directory=self.root/year
            self._shards[year]={name:np.load(directory/(name+'.npy'),mmap_mode='r',allow_pickle=False)
                for name in ('features','versions','present','dates','stock_offsets','bar_counts','raw_counts')}
        return self._shards[year]
    def locate(self,symbol,day):
        sid=self.sid.get(symbol);cali=self.cali.get(int(day))
        if sid is None or cali is None:return None
        row=int(self.lookup[sid,cali])
        return None if row<0 else (self.shard(int(day)//10000),row)
    def get_day(self,symbol,day,*,strict=False,copy=False):
        item=self.locate(symbol,day)
        if item is None:return None
        shard,row=item
        if strict and int(shard['bar_counts'][row])!=49:
            missing=np.flatnonzero(~shard['present'][row]).tolist()
            raise ValueError(f'{symbol}/{day}: missing bars {missing}')
        value=shard['features'][row]
        return np.array(value,copy=True) if copy else value
    def read_window(self,symbol,days,*,fill_missing=False,return_present=False):
        """Training building block; no existing DataReader is modified.

        Returns [days,49,121] Float64 and optionally [days,49] physical-row mask.
        Contiguous same-year windows are views; other windows are gathered once.
        """
        days=[int(day) for day in days]
        if not days:raise ValueError('Empty requested window')
        locations=[self.locate(symbol,int(day)) for day in days]
        if any(item is None for item in locations) and not fill_missing:raise KeyError('Missing stock-day in window')
        if all(item is not None for item in locations):
            shards=[int(d)//10000 for d in days];rows=[item[1] for item in locations]
            if len(set(shards))==1 and rows==list(range(rows[0],rows[0]+len(rows))):
                shard=locations[0][0];values=shard['features'][rows[0]:rows[-1]+1];present=shard['present'][rows[0]:rows[-1]+1]
                return (values,present) if return_present else values
        values=np.full((len(days),49,121),np.nan);present=np.zeros((len(days),49),dtype=bool)
        indices=[self.fields.index(n) for n in ('f_d_code_int','f_d_year','f_d_month','f_d_day','f_d_bar_idx')]
        for i,(day,item) in enumerate(zip(days,locations)):
            if item is None:
                keys=[int(symbol[:6]),int(day)//10000,int(day)//100%100,int(day)%100,np.arange(49)]
                for col,key in zip(indices,keys):values[i,:,col]=key
            else:
                shard,row=item;values[i]=shard['features'][row];present[i]=shard['present'][row]
        return (values,present) if return_present else values


class StockHistory(Mapping):
    def __init__(self,dataset,sid,first,last,strict):
        self.dataset=dataset;self.sid=sid;self.symbol=dataset.symbols[sid];self.first=first;self.last=last;self.strict=strict
        self.cache=OrderedDict()
    def __getitem__(self,day):
        day=int(day)
        if day<self.first or day>self.last:raise KeyError(day)
        if day in self.cache:
            self.cache.move_to_end(day);return self.cache[day]
        value=self.dataset.get_day(self.symbol,day,strict=self.strict)
        if value is None:raise KeyError(day)
        self.cache[day]=value
        if len(self.cache)>3:self.cache.popitem(last=False)
        return value
    def __iter__(self):
        d=self.dataset;begin=np.searchsorted(d.calendar,self.first);end=np.searchsorted(d.calendar,self.last,side='right')
        present=d.lookup[self.sid,begin:end]>=0
        return iter(int(v) for v in d.calendar[begin:end][present])
    def __len__(self):return sum(1 for _ in self)


class MmapMarket(dict):
    pass


def read_metadata(args):
    d=MmapDataset(args.local_data_dir);args.local_snapshot=d.info['snapshot_id']
    return dict(source={**d.info['source'],'protocol':'numpy-mmap','local_root':str(d.root.resolve())},
        symbols=d.symbols,days=[int(x) for x in d.calendar],fields=d.fields,snapshot_id=d.info['snapshot_id'],format=FORMAT)


def load_market_data(args,first,last,include_codes=None):
    from l2_data import FIELDS
    started=time.monotonic();d=MmapDataset(args.local_data_dir)
    if d.fields!=FIELDS:raise ValueError('mmap fields differ from model/data adapter')
    if first<int(d.calendar[0]) or last>int(d.calendar[-1]):raise ValueError('Requested dates outside mmap calendar')
    begin=np.searchsorted(d.calendar,first);end=np.searchsorted(d.calendar,last,side='right')
    candidate=[i for i,c in enumerate(d.symbols) if not (args.exclude_bj and c.endswith('.BJ'))
               and (include_codes is None or c in include_codes)]
    market=MmapMarket();market.dataset=d
    raw=unique=partial=0
    for sid in candidate:
        rows=d.lookup[sid,begin:end]
        if not (rows>=0).any():continue
        history=StockHistory(d,sid,first,last,args.missing_bars=='error')
        market[d.symbols[sid]]=history
        selected_days=d.calendar[begin:end]
        for year in np.unique(selected_days[rows>=0]//10000):
            selected_rows=rows[(rows>=0)&(selected_days//10000==year)]
            shard=d.shard(int(year));counts=shard['bar_counts'][selected_rows]
            raw+=int(shard['raw_counts'][selected_rows].sum());unique+=int(counts.sum());partial+=int((counts!=49).sum())
            if args.missing_bars=='error' and (counts!=49).any():
                bad=selected_rows[np.flatnonzero(counts!=49)[0]];day=int(shard['dates'][bad])
                d.get_day(d.symbols[sid],day,strict=True)
    if not market:raise ValueError('No eligible mmap stock-days')
    args.local_snapshot=d.info['snapshot_id']
    args.local_read_stats=dict(format=FORMAT,raw_rows=raw,unique_rows=unique,stocks=len(market),
        days_with_missing_bars=partial,seconds=time.monotonic()-started,
        heap_features_preloaded=False,years=sorted(int(y) for y in d._shards))
    print(f'[本地mmap] 股票={len(market)} 最新行={unique:,} 缺bar股票日={partial} '
          f'索引加载={args.local_read_stats["seconds"]:.2f}s；按需读取Float64视图',flush=True)
    return market
