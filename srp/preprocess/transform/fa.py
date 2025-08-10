import copy
from typing import Tuple, Dict, Optional, List
import pydantic
import numpy as np
import pandas as pd
import logging
from dbinfer_bench import DBBColumnDType

from ...device import DeviceInfo
from .base import (
    ColumnTransform,
    column_transform,
    ColumnData,
    RDBData,
)

logger = logging.getLogger(__name__)
logger.setLevel('DEBUG')

class FATransformConfig(pydantic.BaseModel):
    max_len: int = 8

@column_transform
class FATransform(ColumnTransform):
    config_class = FATransformConfig
    name = "fa"
    input_dtype = DBBColumnDType.fa_t
    output_dtypes = [DBBColumnDType.fa_t]
    output_name_formatters : List[str] = ["{name}"]

    def __init__(self, config : FATransformConfig):
        super().__init__(config)

    def fit(
        self,
        column : ColumnData,
        device : DeviceInfo
    ) -> None:
        pass

    def transform(
        self,
        column : ColumnData,
        device : DeviceInfo
    ) -> List[ColumnData]:
        if column.data.ndim > 1:
            if column.data.shape[-2] ==2:
                logger.debug(f"Data is already processed with FATransform, skip it.")
            else:
                raise ValueError("FATransform only supports 1D data.")

        max_len = self.config.max_len
        feat = column.data

        feat[pd.Series(feat).isna()] = ''
        feat = [l.split('|') if l else [] for l in feat]
        cats, freqs = [], []
        unique_values = set()
        for line in feat:
            if len(line) == 0:
                cats.append([])
                freqs.append([])
                continue
            unique_elements, counts = np.unique(line, return_counts=True)
            if len(counts) > max_len:
                top_pos = np.argpartition(counts, -max_len)[-max_len:]
                unique_elements = unique_elements[top_pos]
                counts = counts[top_pos]
                sorted_pos = np.argsort(-counts)
                unique_elements = unique_elements[sorted_pos]
                counts = counts[sorted_pos]
            frequency = counts / np.sum(counts)
            cats.append(unique_elements)
            freqs.append(frequency)
            unique_values.update(unique_elements)

        mapping = {v: i for i, v in enumerate(unique_values)}
        pad_value = len(unique_values)
        logger.debug(f"Pad value: {pad_value}")
        pad_length = min(max_len, len(unique_values), max(map(len, cats)))
        logger.debug(f"Pad length: {pad_length}")

        if pad_length <= 1:
            logger.debug(f"Pad length is too small, return a 1D zero vector.")
            return [ColumnData(column.metadata, np.zeros(len(feat)))]
        new_cat = np.ones((len(cats), pad_length), dtype=int) * pad_value
        new_freq = np.zeros((len(freqs), pad_length))
        new_freq[:,0] = 1
        for i, line in enumerate(cats):
            line = [mapping[v] for v in line]
            new_cat[i, :len(line)] = line
            new_freq[i, :len(line)] = freqs[i]
        new_feat = np.stack([new_cat, new_freq], axis=1)
        new_feat = new_feat.astype(np.float32)
        logger.debug(f"Transformed data shape: {new_feat.shape}, dtype: {new_feat.dtype}")

        new_meta = copy.deepcopy(column.metadata)
        new_meta['num_categories'] = len(unique_values) + 1

        return [ColumnData(new_meta, new_feat)]
