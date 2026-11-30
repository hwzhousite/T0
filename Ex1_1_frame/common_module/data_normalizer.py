import copy
import json
import os

import torch
import torch.nn as nn


class DataNormalizer(nn.Module):
    def __init__(
        self,
        scaler_file,
        priceFieldList,
        mask_channels,
        extra_orignal_fields=None,
        base_price_field='close',
        eps=1e-8,
        price_base_fields=None,
        volume_field=None,
    ):
        """
        Args:
            scaler_file: 字段scaler配置文件；其key顺序必须与输入通道一致。
            priceFieldList: 需要除以窗口末尾基准价的价格量纲字段。
            mask_channels: 标准化完成后从输出中删除的字段。
            price_base_fields: 可选的价格字段->基准字段映射；未指定时沿用base_price_field。
            volume_field: 成交量字段；默认自动识别f_v_trd_vol，无量bar不参与归一化。

        处理顺序：价格相对化 -> ENUM -> 样本内均值方差
        -> 删除mask_channels。
        """
        super().__init__()

        assert os.path.exists(scaler_file)

        with open(scaler_file, "r", encoding="utf-8") as stream:
            self.scaler = json.load(stream)
        self.src_field_list = list(self.scaler.keys())
        if volume_field is None and 'f_v_trd_vol' in self.src_field_list:
            volume_field = 'f_v_trd_vol'
        self.volume_index = self.src_field_list.index(volume_field) if volume_field is not None else None

        self.priceFieldList = list(priceFieldList)
        self.eps = eps

        self.keep_original_list = copy.deepcopy(priceFieldList)
        self.keep_original_list += extra_orignal_fields if extra_orignal_fields else []

        self.price_index = [self.src_field_list.index(f) for f in self.priceFieldList]

        self.base_price_index = self.src_field_list.index(base_price_field)
        price_base_fields = {} if price_base_fields is None else dict(price_base_fields)
        unknown = set(price_base_fields) - set(self.priceFieldList)
        if unknown:
            raise ValueError(f'Price base mapping contains non-price fields: {sorted(unknown)}')
        self.price_base_fields = {
            field: price_base_fields.get(field, base_price_field)
            for field in self.priceFieldList
        }
        self.register_buffer(
            'price_base_index',
            torch.tensor([self.src_field_list.index(self.price_base_fields[field])
                          for field in self.priceFieldList], dtype=torch.long),
            persistent=False,
        )

        self.enum_index = []
        self.mms_index = []

        enum_min = []
        enum_scale = []

        for i, field in enumerate(self.src_field_list):
            info = self.scaler[field]

            if field in self.keep_original_list:
                continue

            if info[0] == "ENUM":
                self.enum_index.append(i)
                enum_min.append(info[1])
                enum_scale.append(info[2] - info[1] + 1)

            elif info[0] == "MMS":
                self.mms_index.append(i)

        self.register_buffer(
            "enum_min",
            torch.tensor(enum_min, dtype=torch.float32)
            if len(enum_min) else torch.empty(0)
        )

        self.register_buffer(
            "enum_scale",
            torch.tensor(enum_scale, dtype=torch.float32)
            if len(enum_scale) else torch.empty(0)
        )
        
        keep_mask = torch.ones(len(self.src_field_list), dtype=torch.bool)

        for field in mask_channels:
            keep_mask[self.src_field_list.index(field)] = False

        self.register_buffer("keep_mask", keep_mask)

    def _resolve_padding_mask(self, x, padding_mask):
        """Always exclude no-volume Level2 bars, including direct normalizer calls."""
        if padding_mask is not None:
            if padding_mask.shape != x.shape[:-1]:
                raise ValueError('padding_mask must match the input batch/stock/time dimensions')
            padding_mask = padding_mask.to(device=x.device, dtype=torch.bool)
        if self.volume_index is not None:
            volume = x[..., self.volume_index]
            no_volume = ~torch.isfinite(volume) | (volume <= 0)
            padding_mask = no_volume if padding_mask is None else padding_mask | no_volume
        return padding_mask

    def _normalize_price(self, x, padding_mask=None):
        if self.base_price_index is None or len(self.price_index) == 0:
            return x

        if padding_mask is None:
            padding_mask = self._resolve_padding_mask(x, None)
        # 每只股票独立回找：成交量有效且收盘价为正、有限的最后一根bar。
        # 原始价/复权价分别回找同口径收盘价，赋值前一次性取得所有分母。
        bases = x[..., self.price_base_index]
        valid = torch.isfinite(bases) & (bases > 0)
        if padding_mask is not None:
            valid &= (~padding_mask).unsqueeze(-1)
        positions = torch.arange(x.shape[2], device=x.device).view(1, 1, -1, 1)
        last = torch.where(valid, positions, -1).amax(dim=2, keepdim=True)
        observed = (torch.ones_like(last, dtype=torch.bool) if padding_mask is None
                    else (~padding_mask).any(dim=2, keepdim=True).unsqueeze(-1))
        missing_base = (last < 0) & observed
        base = bases.gather(2, last.clamp_min(0))
        # 无基准时先使用安全分母，并清除对应分子中的NaN/Inf，保证梯度有限。
        base = torch.where(last >= 0, base, torch.ones_like(base))
        prices = torch.where(last >= 0, x[..., self.price_index], 0.0)
        normalized = prices / (base + self.eps) - 1.0
        # 有量但整窗找不到有效收盘基准：对应价格族的归一化结果固定为1。
        # 无量bar仍由forward中的padding逻辑统一清零。
        x[..., self.price_index] = torch.where(missing_base, 1.0, normalized)
        return x

    def _normalize_enum(self, x):
        if len(self.enum_index) == 0:
            return x

        tmp = x[..., self.enum_index]
        tmp = (tmp - self.enum_min) / self.enum_scale
        x[..., self.enum_index] = tmp
        return x

    def _normalize_mms(self, x, padding_mask=None):
        if len(self.mms_index) == 0:
            return x

        tmp = x[..., self.mms_index]

        # 与参考实现一致：低精度输入使用float32累计统计量。
        work = tmp.float() if tmp.dtype in (
            torch.float16, torch.bfloat16
        ) else tmp
        dims = (1, 2)
        if padding_mask is None:
            mean = work.mean(dim=dims, keepdim=True)
            std = work.std(dim=dims, keepdim=True, unbiased=False)
            normalized = (work - mean) / (std + self.eps)
        else:
            valid = (~padding_mask).unsqueeze(-1)
            count = valid.sum(dim=dims, keepdim=True).clamp_min(1)
            values = work.masked_fill(~valid, 0.0)
            mean = values.sum(dim=dims, keepdim=True) / count
            centered = (work - mean).masked_fill(~valid, 0.0)
            var = centered.square().sum(dim=dims, keepdim=True) / count
            # 避免全padding或有效值恒定时，sqrt(0)产生不稳定梯度。
            std = var.clamp_min(self.eps ** 2).sqrt()
            normalized = centered / (std + self.eps)

        x[..., self.mms_index] = normalized.to(tmp.dtype)
        return x

    def forward(self, data_batch, padding_mask=None):
        """
        data_batch: [B,M,L,C]
        padding_mask: 可选bool张量[B,M,L]，True表示padding。
        自动按成交量补充padding；价格基准使用最后一个有量且收盘价有效的bar。
        有成交但整窗缺少有效基准时，对应价格通道输出1；原始价/复权价独立处理。
        padding不参与MMS统计，最终所有保留通道在padding位置均为0。
        """
        x = data_batch.clone()
        padding_mask = self._resolve_padding_mask(x, padding_mask)

        # 使用最后一个有效bar的收盘价；全padding股票随后全部清零。
        x = self._normalize_price(x, padding_mask)
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        x = self._normalize_enum(x)
        x = self._normalize_mms(x, padding_mask)

        x = x[..., self.keep_mask]
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return x
