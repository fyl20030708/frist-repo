from typing import Sequence, Union
import json
import random
import numpy as np
import torch
from pathlib import Path
from monai.data import CacheDataset
from monai.transforms import (
    Compose,
    LoadImaged,
    Spacingd,
    SpatialPadd,
    ScaleIntensityRangePercentilesd,
    ScaleIntensityRanged,
    RandFlipd,
    CenterSpatialCropd,
    RandZoomd,
    CropForegroundd,
    RandSpatialCropSamplesd,
    Lambdad,
    ClipIntensityPercentilesd,
    ToDeviced
)
from .transforms import *


#data_file = Path(r"C:\Users\14653\Desktop\mr_recon\data\changhai_10.json")
data_file = Path("/homes/dxli/Code/mr_recon/data/mdme_datasetZC_YB.json")
with data_file.open() as f:
    datalist = json.load(f)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_t1w_dataset_2d_3map(phase="train", prob=0.5, debug=False):  #输入T1w、T2w和t2flair；输出T1map、T2map和pdmap
    if phase == "train":
        transforms = Compose([
            LoadImaged(keys=["pdm", "t1m", "t2m"], ensure_channel_first=True),
            ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
            CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            ClipIntensityPercentilesd(keys=["pdm", "t1m", "t2m"], lower=0.0, upper=99.5),
            RandSynthesizeT1flair_tse(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2w(keys=["pdm", "t1m", "t2m"]),
            ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=1000, b_min=0, b_max=1),
            SpatialPadd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], spatial_size=(256, 256, -1)),
            RandFlipd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], prob=prob, spatial_axis=0, lazy=False),
            RandZoomd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], prob=prob, min_zoom=[0.9, 0.9, 1], max_zoom=[1.1, 1.1, 1], lazy=False),
            CropSlicesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], num_slices=[10, 5]),
            RandSpatialCropSamplesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], roi_size=[-1, -1, 1], num_samples=4, random_center=True, lazy=True),
            Lambdad(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], func=lambda x: x.squeeze(-1)),
        ])
        return CacheDataset(datalist['train'], transform=transforms, cache_rate=0 if debug else 1, num_workers=1)

    elif phase == "val":
        transforms = Compose([
            LoadImaged(keys=["t1m", "t2m", "pdm"], ensure_channel_first=True),
            ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
            CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            ClipIntensityPercentilesd(keys=["pdm", "t1m", "t2m"], lower=0.0, upper=99.5),
            RandSynthesizeT1flair_tse(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2w(keys=["pdm", "t1m", "t2m"]),
            ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=1000, b_min=0, b_max=1),
            SpatialPadd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], spatial_size=(256, 256, -1)),
            RandFlipd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], prob=prob, spatial_axis=0, lazy=False),
            CropSlicesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], num_slices=[10,5]),
            # RandSpatialCropSamplesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], roi_size=[-1, -1, 1], num_samples=3, random_center=True, lazy=True),
            CenterSpatialCropd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], roi_size=[256, 256, -1])
        ])
        return CacheDataset(datalist['val'], transform=transforms, cache_rate=0 if debug else 1, num_workers=1)
    
    elif phase == "test":
        # transforms = Compose([
        #     LoadImaged(keys=["t1m", "t2m", "pdm"], ensure_channel_first=True), 
        #     AddMetaData(keys=["t1m", "t2m", "pdm"]),
        #     ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
        #     # CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
        #     ClipIntensityPercentilesd(keys=["pdm", "t1m", "t2m"], lower=0.0, upper=99.5),
        #     RandSynthesizeT1w(keys=["pdm", "t1m", "t2m"]),
        #     RandSynthesizeT2w(keys=["pdm", "t1m", "t2m"]),
        #     RandSynthesizeT2flair(keys=["pdm", "t1m", "t2m"]),
        #     # ScaleIntensityRangePercentilesd(keys=["t1w", "t2w"], lower=0.0, upper=99.5, b_min=0, b_max=1, clip=True),
        #     ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=1000, b_min=0, b_max=1),
        #     SpatialPadd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], spatial_size=(256, 256, -1)),
        #     # CropSlicesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], num_slices=[10,5]),
        #     CenterSpatialCropd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], roi_size=[256, 256, -1])
        # ]) # 仁济医院数据
        # transforms = Compose([
        #     LoadImaged(keys=["t1w", "t2w", "t1wori"], ensure_channel_first=True), 
        #     AddMetaData(keys=["t1w", "t2w", "t1wori"]),
        #     ToDeviced(keys=["t1w", "t2w", "t1wori"], device=device),
        #     CropForegroundd(keys=["t1w", "t2w"], source_key="t1w", margin=[5, 5, 0], allow_smaller=False, lazy=False),
        #     ClipIntensityPercentilesd(keys=["t1w", "t2w"], lower=0.0, upper=99.5),
        #     ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=6000, b_min=0, b_max=1),
        #     SpatialPadd(keys=["t1w", "t2w"], spatial_size=(256, 256, -1)),
        #     # SpatialPadd(keys=["mask"], spatial_size=(256, 256, -1), mode="constant", constant_values=1),
        #     # CropSlicesd(keys=["t1w", "t2w"], num_slices=[10,5]),
        #     CenterSpatialCropd(keys=["t1w", "t2w"], roi_size=[256, 256, -1])
        # ]) #hlliu师兄的儿童胶质瘤数据
        # transforms = Compose([
        #     LoadImaged(keys=["t1m", "t2m", "pdm"], ensure_channel_first=True), 
        #     AddMetaData(keys=["t1m", "t2m", "pdm"]),
        #     ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
        #     RandSynthesizeT1flair_tse_temp(keys=["pdm", "t1m", "t2m"]),
        #     RandSynthesizeT2w_tse_temp(keys=["pdm", "t1m", "t2m"]),
        #     RandSynthesizeT2flair_tse_temp(keys=["pdm", "t1m", "t2m"]),
        # ]) # 由定量图直接公式算出加权图
        transforms = Compose([
            LoadImaged(keys=["t1flair", "t2w"], ensure_channel_first=True),
            ToDeviced(keys=["t1flair", "t2w"], device=device),
            ClipIntensityPercentilesd(keys=["t1flair", "t2w"], lower=0.0, upper=99.5),
            Spacingd(keys=["t1flair", "t2w"], pixdim=[0.6875, 0.6875, 6.5]),
            ScaleIntensityRanged(keys=["t1flair", "t2w"], a_min=0, a_max=1000, b_min=0, b_max=1),

            # SpatialPadd(keys=["mask"], spatial_size=(256, 256, -1), mode="constant", constant_values=1),
            # CropSlicesd(keys=["t1flair", "t2w"], num_slices=[10,5]),
            CenterSpatialCropd(keys=["t1flair", "t2w"], roi_size=[256, 256, -1])
        ]) # 仁济医院传统加权图像输入
        # transforms = Compose([
        #     LoadImaged(keys=["t1m", "t2m", "pdm"], ensure_channel_first=True),
        #     # AddMetaData(keys=["t1m", "t2m", "pdm"]),
        #     ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
        #     # CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
        #     ClipIntensityPercentilesd(keys=["pdm", "t1m", "t2m"], lower=0.0, upper=99.5),
        #     RandSynthesizeT1w(keys=["pdm", "t1m", "t2m"]),
        #     RandSynthesizeT2w(keys=["pdm", "t1m", "t2m"]),
        #     ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=1000, b_min=0, b_max=1),
        #     # RandSpatialCropSamplesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], roi_size=[-1, -1, 1], num_samples=3, random_center=True, lazy=True),
        #     CenterSpatialCropd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], roi_size=[256, 256, -1])
        # ]) # 内部测试数据
        return CacheDataset(datalist['test'], transform=transforms, cache_rate=0 if debug else 1, num_workers=1)

def get_t1w_dataset_2d_maskv2(phase="train", prob=0.5, debug=False):  #每个mask是同一个值
    if phase == "train":
        transforms = Compose([
            LoadImaged(keys=["pdm", "t1m", "t2m"], ensure_channel_first=True),
            ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
            CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            ClipIntensityPercentilesd(keys=["pdm", "t1m", "t2m"], lower=0.0, upper=99.5),
            AddProgressiveMaskdv2(keys=["t1m", "t2m", "pdm"], value_ranges={"t1m": (0.0, 4500.0), "t2m": (0.0, 1500.0), "pdm": (0.0, 2000.0)}),
            RandSynthesizeT1w(keys=["t1m", "t2m", "pdm"]),
            RandSynthesizeT2w(keys=["t1m", "t2m", "pdm"]),
            RandSynthesizeT2flair(keys=["t1m", "t2m", "pdm"]),
            ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=1200, b_min=0, b_max=1),
            # CropForegroundd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            SpatialPadd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], spatial_size=(256, 256, -1)),
            SpatialPadd(keys=["mask"], spatial_size=(256, 256, -1), mode="constant", constant_values=1),
            RandFlipd(keys=["t1w", "t2w", "t1m", "t2m", "pdm", "mask"], prob=prob, spatial_axis=0, lazy=False),
            RandZoomd(keys=["t1w", "t2w", "t1m", "t2m", "pdm", "mask"], prob=prob, min_zoom=[0.9, 0.9, 1], max_zoom=[1.1, 1.1, 1], lazy=False),
            CropSlicesd(keys=["t1w", "t2w", "t1m", "t2m", "pdm", "mask"], num_slices=[10, 5]),
            RandSpatialCropSamplesd(keys=["t1w", "t2w", "t1m", "t2m", "pdm", "mask"], roi_size=[-1, -1, 1], num_samples=4, random_center=True, lazy=True),
            Lambdad(keys=["t1w", "t2w", "t1m", "t2m", "pdm", "mask"], func=lambda x: x.squeeze(-1)),
            CenterSpatialCropd(keys=["t1w", "t2w", "t1m", "t2m", "pdm", "mask"], roi_size=[256, 256])
        ])

        return CacheDataset(datalist['train'], transform=transforms, cache_rate=0 if debug else 1, num_workers=1)
    elif phase == "val":
        transforms = Compose([
            LoadImaged(keys=["t1m", "t2m", "pdm"], ensure_channel_first=True), 
            ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
            CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            ClipIntensityPercentilesd(keys=["pdm", "t1m", "t2m"], lower=0.0, upper=99.5),
            AddProgressiveMaskdv2(keys=["t1m", "t2m", "pdm"], value_ranges={"t1m": (0.0, 4000.0), "t2m": (0.0, 200.0), "pdm": (0.0, 1000.0)}),
            RandSynthesizeT1w(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2w(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2flair(keys=["pdm", "t1m", "t2m"]),
            ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=1200, b_min=0, b_max=1),
            # CropForegroundd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            SpatialPadd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], spatial_size=(256, 256, -1)),
            SpatialPadd(keys=["mask"], spatial_size=(256, 256, -1), mode="constant", constant_values=1),
            RandFlipd(keys=["t1w", "pdm", "t2w", "t1m", "t2m", "mask"], prob=prob, spatial_axis=0, lazy=False),
            # RandZoomd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], prob=prob, min_zoom=[0.9, 0.9, 1], max_zoom=[1.1, 1.1, 1], lazy=False),
            CropSlicesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m", "mask"], num_slices=[10,5]),
            CenterSpatialCropd(keys=["t1w", "pdm", "t2w", "t1m", "t2m", "mask"], roi_size=[256, 256, -1])
        ])
        return CacheDataset(datalist['val'], transform=transforms, cache_rate=0 if debug else 1, num_workers=1)
    
    elif phase == "test":
        transforms = Compose([
            LoadImaged(keys=["t1m", "t2m", "pdm"], ensure_channel_first=True), 
            CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            ClipIntensityPercentilesd(keys=["t2m"], lower=0.0, upper=99.0),
            RandSynthesizeT1w(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2w(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2flair(keys=["pdm", "t1m", "t2m"]),
            ScaleIntensityRangePercentilesd(keys=["t1w", "t2w"], lower=0.0, upper=99.8, b_min=0, b_max=1, clip=True),
            # CropForegroundd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            SpatialPadd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], spatial_size=(256, 256, -1)),
            CropSlicesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], num_slices=[10,5]),
            CenterSpatialCropd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], roi_size=[256, 256, -1])
        ])


def get_t1w_dataset_2d_maskv1(phase="train", prob=0.5, debug=False):  #mask是随机值
    
    with data_file.open() as f:
        datalist = json.load(f)
    if phase == "train":
        transforms = Compose([
            LoadImaged(keys=["pdm", "t1m", "t2m"], ensure_channel_first=True),
            ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
            CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            ClipIntensityPercentilesd(keys=["t1m", "t2m", "pdm"], lower=0.0, upper=99.5),
            AddProgressiveMaskv1d(keys=["t1m", "t2m", "pdm"]),
            RandSynthesizeT1w(keys=["t1m", "t2m", "pdm"]),
            RandSynthesizeT2w(keys=["t1m", "t2m", "pdm"]),
            RandSynthesizeT2flair(keys=["t1m", "t2m", "pdm"]),
            # ClipIntensityPercentilesd(keys=["t1w", "t2w"],lower=0.0, upper=99.5),
            # ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=1200, b_min=0, b_max=1),
            ScaleIntensityRangePercentilesd(keys=["t1w", "t2w"], lower=0.0, upper=99.5, b_min=0, b_max=1, clip=True),
            SpatialPadd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], spatial_size=(256, 256, -1)),
            # SpatialPadd(keys=["mask"], spatial_size=(256, 256, -1), mode="constant", constant_values=1),
            RandFlipd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], prob=prob, spatial_axis=0, lazy=False),
            RandZoomd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], prob=prob, min_zoom=[0.9, 0.9, 1], max_zoom=[1.1, 1.1, 1], lazy=False),
            CropSlicesd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], num_slices=[10, 5]),
            RandSpatialCropSamplesd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], roi_size=[-1, -1, 1], num_samples=4, random_center=True, lazy=True),
            Lambdad(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], func=lambda x: x.squeeze(-1)),
            CenterSpatialCropd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], roi_size=[256, 256]),
            # RandomOrderTransform(keys=['t1w', 't2w'], te_keys=['te_t1w', 'te_t2w'], tr_keys=['tr_t1w', 'tr_t2w'])
        ])
        return CacheDataset(datalist['train'], transform=transforms, cache_rate=0 if debug else 1, num_workers=1)
    elif phase == "val":
        transforms = Compose([
            LoadImaged(keys=["t1m", "t2m", "pdm"], ensure_channel_first=True), 
            ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
            CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            ClipIntensityPercentilesd(keys=["t1m", "t2m", "pdm"], lower=0.0, upper=99.5),
            AddProgressiveMaskv1d(keys=["t1m", "t2m", "pdm"]),
            RandSynthesizeT1w(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2w(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2flair(keys=["pdm", "t1m", "t2m"]),
            # ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=1200, b_min=0, b_max=1),
            ScaleIntensityRangePercentilesd(keys=["t1w", "t2w"], lower=0.0, upper=99.5, b_min=0, b_max=1, clip=True),
            SpatialPadd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], spatial_size=(256, 256, -1)),
            # SpatialPadd(keys=["mask"], spatial_size=(256, 256, -1), mode="constant", constant_values=1),
            RandFlipd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], prob=prob, spatial_axis=0, lazy=False),
            CropSlicesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], num_slices=[10,5]),
            CenterSpatialCropd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], roi_size=[256, 256, -1]),
            # RandomOrderTransform(keys=['t1w', 't2w'], te_keys=['te_t1w', 'te_t2w'], tr_keys=['tr_t1w', 'tr_t2w'])
        ])
        return CacheDataset(datalist['val'], transform=transforms, cache_rate=0 if debug else 1, num_workers=1)
    
    elif phase == "test":
        transforms = Compose([
            LoadImaged(keys=["t1m", "t2m", "pdm"], ensure_channel_first=True), 
            ToDeviced(keys=["pdm", "t1m", "t2m"], device=device),
            # CropForegroundd(keys=["t1m", "t2m", "pdm"], source_key="t1m", margin=[5, 5, 0], allow_smaller=False, lazy=False),
            ClipIntensityPercentilesd(keys=["pdm", "t1m", "t2m"], lower=0.0, upper=99.5),
            RandSynthesizeT1w(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2w(keys=["pdm", "t1m", "t2m"]),
            RandSynthesizeT2flair(keys=["pdm", "t1m", "t2m"]),
            ScaleIntensityRanged(keys=["t1w", "t2w"], a_min=0, a_max=1100, b_min=0, b_max=1),
            SpatialPadd(keys=["t1w", "t2w", "t1m", "t2m", "pdm"], spatial_size=(256, 256, -1)),
            # CropSlicesd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], num_slices=[3,3]),
            CenterSpatialCropd(keys=["t1w", "pdm", "t2w", "t1m", "t2m"], roi_size=[256, 256, -1])
        ]) # 仁济医院数据
        # transforms = Compose([
        #    LoadImaged(keys=["t1w", "t2w"], ensure_channel_first=True),
        #    CropForegroundd(keys=["t1w", "t2w"], source_key="t1w", margin=[5,5,0], allow_smaller=False, lazy=True),
        #    ClipIntensityRangePercentilesd(keys=["t1w"], lower=0.0, upper=99.4, clip=True),
        #    ClipIntensityRangePercentilesd(keys=["t2w"], lower=0.0, upper=99.3, clip=True),
        #    ClipIntensityRangePercentilesd(keys=["t2flair"], lower=0.0, upper=99.4, clip=True),
        #    ScaleIntensityRangePercentilesd(keys=["t1w", "t2w"], lower=0.0, upper=100.0, b_min=0, b_max=1, clip=True),     
        #    SpatialPadd(keys=["t1w", "t2w"], spatial_size=(256, 256, -1)),
        #    CropSlicesd(keys=["t1w", "t2w"], num_slices=[5,1]),
        #    CenterSpatialCropd(keys=["t1w", "t2w"], roi_size=[256, 256, -1])
        # ])
        return CacheDataset(datalist['test'], transform=transforms, cache_rate=0 if debug else 1, num_workers=1)
