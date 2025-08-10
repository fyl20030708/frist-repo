from typing import Sequence, Union
import json
import random
import numpy as np
import torch
from pathlib import Path
from monai.data import CacheDataset
from monai.config import KeysCollection
from monai.transforms import (
    Compose,
    Lambda,
    Transform,
    MapTransform,
    LoadImaged,
    SpatialPadd,
    ScaleIntensityRangePercentilesd,
    ScaleIntensityRanged,
    RandFlipd,
    CenterSpatialCropd,
    RandZoomd,
    CropForegroundd,
    RandSpatialCropd,
    RandSpatialCropSamplesd,
    Resized,
    Lambdad,
    RandomizableTransform,
    EnsureTyped,
    ClipIntensityPercentilesd,
    ToDeviced
)

from typing import Any, Dict, List
from monai.utils.misc import ensure_tuple_rep, set_determinism



class CropSlicesd(MapTransform):
    def __init__(self, keys, num_slices: Union[Sequence[int], int]):
        super().__init__(keys)
        self.num_slices = ensure_tuple_rep(num_slices, 2)

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            d[key] = self.crop_volume(d[key])
        return d

    def crop_volume(self, volume):
        """
        Function to crop the same amount of slices from the top and bottom of a volume.
        """
        return volume[..., self.num_slices[0]:-self.num_slices[1]]


class RecordBackgroundMaskd(MapTransform):
    def __init__(self, keys: KeysCollection, mask_key_suffix: str = "_bg_mask"):
        super().__init__(keys)
        self.mask_key_suffix = mask_key_suffix

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            d[key + self.mask_key_suffix] = (d[key] == 0)
        return d


class AddProgressiveMaskd(RandomizableTransform, MapTransform):
    def __init__(self, keys, num_masks_range=(6, 15), prob=1.0, seed=0, *args, **kwargs):
        RandomizableTransform.__init__(self, prob)
        MapTransform.__init__(self, keys, *args, **kwargs)
        self.num_masks_range = num_masks_range  # A tuple representing the range of the number of masks
        self.dynamic_size = 0.10

    def randomize(self):
        return self.R.randint(self.num_masks_range[0], self.num_masks_range[1] + 1)
    
    def random_shape_mask(self, image, fixed_size, R):
        """
        生成一个随机形状的掩码。
        :param image: 输入图像，作为掩码生成的基准大小
        """
        height, width = image.shape[-3], image.shape[-2]
        mask = np.ones((height, width), dtype=np.float32)
        
        # 计算随机尺寸
        shape_height = int(fixed_size * height)
        shape_width = int(fixed_size * width)
        
        # 随机位置
        # 限制随机位置在中心70%的区域内
        center_x_min = int(0.10 * width)
        center_x_max = int(0.90 * width - shape_width)
        center_y_min = int(0.10 * height)
        center_y_max = int(0.90 * height - shape_height)

        # 使用 R 在中心区域随机选择位置
        top_left_x = R.randint(center_x_min, center_x_max)
        top_left_y = R.randint(center_y_min, center_y_max)
        mask[top_left_y:top_left_y + shape_height, top_left_x:top_left_x + shape_width]= R.uniform(0.01, 1.3, (shape_height, shape_width))
        
        return mask

    def __call__(self, data):
        num_mask = self.set_random_state()
        self.randomize()
        d = dict(data)
        combined_mask = None

        for key in self.keys:
            image = d[key]
            if combined_mask is None:  # Only generate the mask once
                combined_mask = torch.ones_like(image)  # Initialize a mask with all zeros # Randomly determine the number of masks to generate
                for _ in range(num_mask):
                    mask = self.random_shape_mask(image, self.dynamic_size, self.R)
                    if isinstance(mask, np.ndarray):
                        mask = torch.from_numpy(mask)
                    mask = mask.unsqueeze(0).unsqueeze(-1)
                    combined_mask = torch.where(mask != 1, mask, combined_mask)  # Combine masks using maximum to ensure correct overlay

            d[key] = image * combined_mask
        d['mask'] = combined_mask
        return d

def random_shape_maskv1(image, size, R):
    """
    生成一个随机形状的掩码。
    :param image: 输入图像，作为掩码生成的基准大小
    :param max_size: 掩码的最大尺寸比例
    :param min_size: 掩码的最小尺寸比例
    :param shape: 掩码形状，'rectangle' 或 'circle'
    :param R: 随机数生成器，用于确保随机性一致
    """
    height, width = image.shape[-3], image.shape[-2]
    mask = np.ones((height, width), dtype=np.float32)

    # 计算随机尺寸
    shape_height = int(size * height)
    shape_width = int(size * width)
    # 随机位置
    top_left_x = R.randint(0, width - shape_width)
    top_left_y = R.randint(0, height - shape_height)

    mask[top_left_y:top_left_y + shape_height, top_left_x:top_left_x + shape_width] = R.uniform(0.1, 1.0, (shape_height, shape_width))
    
    return mask

class AddProgressiveMaskv1d(RandomizableTransform, MapTransform):
    def __init__(self, keys, size=0.2, num_masks_range=(3, 10), *args, **kwargs):
        RandomizableTransform.__init__(self, prob=1.0)
        MapTransform.__init__(self, keys, *args, **kwargs)
        self.size = size
        self.num_masks_range = num_masks_range  # 掩码数量范围
        # self.R = np.random.RandomState(seed)  # 用于固定随机性
    
    def randomize(self, data=None):
        # 生成当前批次的随机掩码数量
        self._num_masks = self.R.randint(self.num_masks_range[0], self.num_masks_range[1] + 1)
    
    def __call__(self, data):
        self.randomize()  # 随机化掩码数量
        d = dict(data)
        combined_mask = None

        for key in self.keys:
            image = d[key]
            if combined_mask is None:  # 只生成一次掩码
                combined_mask = torch.ones_like(image)  # 初始化全为1的掩码
                for _ in range(self._num_masks):  # 随机确定生成多少个掩码
                    mask = random_shape_maskv1(image, self.size, self.R)
                    if isinstance(mask, np.ndarray):
                        mask = torch.from_numpy(mask)
                    mask = mask.unsqueeze(0).unsqueeze(-1).to(device)
                    combined_mask = torch.where(mask != 1, mask, combined_mask)  # 组合掩码，确保正确叠加

            # 将掩码应用于原始图像
            d[key] = image * combined_mask

        return d

def random_shape_maskv2(image, fixed_size, R):
    """
    生成一个随机形状的掩码。
    :param image: 输入图像，作为掩码生成的基准大小
    :param R: 随机数生成器，来自 RandomizableTransform 的 self.R
    """
    height, width = image.shape[-3], image.shape[-2]
    mask = np.ones((height, width), dtype=np.float32)
    
    # 计算随机尺寸
    shape_height = int(fixed_size * height)
    shape_width = int(fixed_size * width)
    
    # 随机位置
    # 限制随机位置在中心70%的区域内
    center_x_min = int(0.10 * width)
    center_x_max = int(0.90 * width - shape_width)
    center_y_min = int(0.10 * height)
    center_y_max = int(0.90 * height - shape_height)

    # 使用 R 在中心区域随机选择位置
    top_left_x = R.randint(center_x_min, center_x_max)
    top_left_y = R.randint(center_y_min, center_y_max)
    mask[top_left_y:top_left_y + shape_height, top_left_x:top_left_x + shape_width] = 0
    
    return mask


class AddProgressiveMaskdv2(RandomizableTransform, MapTransform):
    def __init__(self, keys, value_ranges, num_masks_range=(2, 6), prob=1.0, *args, **kwargs):
        RandomizableTransform.__init__(self, prob)  # 使用 RandomizableTransform 的初始化
        MapTransform.__init__(self, keys, *args, **kwargs)  # 使用 MapTransform 的初始化
        self.dynamic_size = 0.10
        self.num_masks_range = num_masks_range  # 生成遮罩的数量范围
        self.value_ranges = value_ranges  # 每个键对应的值范围

    def randomize(self, data=None):
        # 使用 self.R 来生成随机数，以保持随机性的一致性
        self._num_masks = self.R.randint(self.num_masks_range[0], self.num_masks_range[1] + 1)
        self._random_values = {}
        for key in self.keys:
            min_val, max_val = self.value_ranges.get(key, (0.0, 1000.0))
            self._random_values[key] = self.R.uniform(min_val, max_val)

    def __call__(self, data):
        # 调用 randomize 函数来确保随机化
        self.randomize()
        d = dict(data)
        combined_mask = None

        for key in self.keys:
            image = d[key]
            if combined_mask is None:  # 只生成一次mask
                combined_mask = torch.ones_like(image)  # 初始化全1的mask
                for _ in range(self._num_masks):  # 依据随机生成的mask数量
                    mask = random_shape_maskv2(image, self.dynamic_size, self.R)
                    if isinstance(mask, np.ndarray):
                        mask = torch.from_numpy(mask)
                    mask = mask.unsqueeze(0).unsqueeze(-1).to(data.device())  # 增加维度
                    combined_mask = torch.where(mask != 1, mask, combined_mask)  # 合并mask
            
            # 使用随机生成的值
            random_value = self._random_values.get(key, 0.0)

            # 将随机值应用到mask上
            image = torch.where(combined_mask != 1, random_value, image)
            d[key] = image
        d['mask'] = combined_mask
        
        return d

#加参数的TIW图像
# 自定义的合成 T1w 图像的 transform 类
class RandomOrderTransform(RandomizableTransform, MapTransform):
    def __init__(self, keys, te_keys, tr_keys, *args, **kwargs):
        RandomizableTransform.__init__(self, *args, **kwargs)
        MapTransform.__init__(self, keys, *args, **kwargs)
        self.te_keys = te_keys  # 存储 TE 参数的键
        self.tr_keys = tr_keys  # 存储 TR 参数的键

    def randomize(self, data=None):
        self._random_order = random.random() > 0.5

    def __call__(self, data):
        self.randomize()
        d = dict(data)
        # 随机打乱 T1W 和 T2W 的顺序，并同时打乱 TE 和 TR 参数
        if self._random_order:
            d['t1w'], d['t2w'] = d['t2w'], d['t1w']
            d[self.te_keys[0]], d[self.te_keys[1]] = d[self.te_keys[1]], d[self.te_keys[0]]  # TE 参数
            d[self.tr_keys[0]], d[self.tr_keys[1]] = d[self.tr_keys[1]], d[self.tr_keys[0]]  # TR 参数
        return d

class RandSynthesizeT1w(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE_range=(0, 20), TR_range=(150, 500)):
        super().__init__(keys)
        self.TE_range = TE_range
        self.TR_range = TR_range

    def randomize(self):
        TE = self.R.randint(*self.TE_range)
        TR = self.R.randint(*self.TR_range)
        return TE, TR

    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        # 随机生成 TE 和 TR 的值
        TE, TR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-7
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)
        # 使用公式合成 T1W 图像
        T1w = torch.abs(pd * torch.exp(-TE / t2) * (1 - torch.exp(-TR / t1)))
        
        d['t1w'] = T1w
        d['te_t1w'] = TE
        d['tr_t1w'] = TR
        return d
class RandSynthesizeT2w(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE_range=(80, 130), TR_range=(4000, 6000)):
        super().__init__(keys)
        self.TE_range = TE_range
        self.TR_range = TR_range

    def randomize(self):
        TE = self.R.randint(*self.TE_range)
        TR = self.R.randint(*self.TR_range)
        # TE = 80
        # TR = 6000
        return TE, TR

    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        TE, TR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-8
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)

        T2w = torch.abs(pd * torch.exp(-TE / t2) * (1 - torch.exp(-TR / t1)))
        d['t2w'] = T2w
        d['te_t2w'] = TE
        d['tr_t2w'] = TR
        return d
    
class RandSynthesizeT2flair(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE_range=(80, 130), TR_range=(8000, 10000), IR_range=(2000, 3000)):
        super().__init__(keys)
        self.TE_range = TE_range
        self.TR_range = TR_range
        self.IR_range = IR_range

    def randomize(self):
        TE = self.R.randint(*self.TE_range)
        TR = self.R.randint(*self.TR_range)
        IR = self.R.randint(*self.IR_range)
        return TE, TR, IR

    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        # 随机生成 TE 和 TR 的值
        TE, TR, IR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-8
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)

        tmp = torch.relu(1 - 2 * torch.exp(-IR / t1) + torch.exp(-TR / t1))
        T2FLAIR = torch.abs(pd * torch.exp(-TE / t2) * tmp)

        d['t2flair'] = T2FLAIR
        d['te_t2flair'] = TE
        d['tr_t2flair'] = TR
        d['ir_t2flair'] = IR
        return d

class RandSynthesizeT1w_dingzhi(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE=None, TR=None):
        super().__init__(keys)
        self.TE = TE
        self.TR = TR
    def randomize(self):
        # TE 和 TR 可选地用于自定义参数
        if self.TE is None or self.TR is None:
            raise ValueError("TE and TR must be provided.")
        return self.TE, self.TR
    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        # 随机生成 TE 和 TR 的值
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        TE, TR = self.randomize()
        epsilon = 1e-7
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)
        # 使用公式合成 T1W 图像
        T1w = torch.abs(pd * torch.exp(-TE / t2) * (1 - torch.exp(-TR / t1)))
        
        d['t1w'] = T1w
        d['te_t1w'] = TE
        d['tr_t1w'] = TR
        return d

class RandSynthesizeT2w_dingzhi(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE=None, TR=None):
        super().__init__(keys)
        self.TE = TE
        self.TR = TR
    def randomize(self):
        # TE 和 TR 可选地用于自定义参数
        if self.TE is None or self.TR is None:
            raise ValueError("TE and TR must be provided.")
        return self.TE, self.TR
    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        TE, TR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-8
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)

        T2w = torch.abs(pd * torch.exp(-TE / t2) * (1 - torch.exp(-TR / t1)))
        d['t2w'] = T2w
        d['te_t2w'] = TE
        d['tr_t2w'] = TR
        return d
    
class RandSynthesizeT2flair_dingzhi(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE=None, TR=None, IR=None):
        super().__init__(keys)
        self.TE = TE
        self.TR = TR
        self.IR = IR
    def randomize(self):
        # TE 和 TR 可选地用于自定义参数
        if self.TE is None or self.TR is None:
            raise ValueError("TE and TR must be provided.")
        return self.TE, self.TR, self.IR
    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        TE, TR, IR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-8
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)

        tmp = torch.relu(1 - 2 * torch.exp(-IR / t1) + torch.exp(-TR / t1))
        T2FLAIR = torch.abs(pd * torch.exp(-TE / t2) * tmp)

        d['t2flair'] = T2FLAIR
        d['te_t2flair'] = TE
        d['tr_t2flair'] = TR
        d['ir_t2flair'] = IR
        return d


class RandSynthesizeT1flair_tse(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE_range=(10, 30), TR_range=(1200, 3000), IR_range=(600, 2500)):
        super().__init__(keys)
        self.TE_range = TE_range
        self.TR_range = TR_range
        self.IR_range = IR_range

    def randomize(self):
        TE = self.R.randint(*self.TE_range)
        TR = self.R.randint(*self.TR_range)
        IR = self.R.randint(*self.IR_range)
        return TE, TR, IR

    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        # 随机生成 TE 和 TR 的值
        TE, TR, IR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-7
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)
        # 使用公式合成 T1W 图像
        # tmp = torch.relu(1 - 2 * torch.exp(-IR / t1) + torch.exp(-TR / t1))
        tmp = torch.relu(1 - 2 * torch.exp(-IR / t1) + 2 * torch.exp(-(TR-TE/2)/t1)- torch.exp(-TR / t1))
        T1w = torch.abs(pd * torch.exp(-TE / t2) * tmp)
        d['t1w'] = T1w
        d['te_t1w'] = TE
        d['tr_t1w'] = TR
        d['ir_t1w'] = IR
        return d

class RandSynthesizeT2w_tse(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE_range=(80, 130), TR_range=(5000, 8000)):
        super().__init__(keys)
        self.TE_range = TE_range
        self.TR_range = TR_range

    def randomize(self):
        TE = self.R.randint(*self.TE_range)
        TR = self.R.randint(*self.TR_range)
        return TE, TR

    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        TE, TR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-8
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)
        T2w = torch.abs(pd * torch.exp(-TE / t2) * (1 - 2 * torch.exp(-(TR - TE/2) / t1) + torch.exp(-TR / t1)))
        d['t2w'] = T2w
        d['te_t2w'] = TE
        d['tr_t2w'] = TR
        return d
    
class RandSynthesizeT2flair_tse(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE_range=(80, 130), TR_range=(8000, 12000), IR_range=(2000, 3000)):
        super().__init__(keys)
        self.TE_range = TE_range
        self.TR_range = TR_range
        self.IR_range = IR_range

    def randomize(self):
        TE = self.R.randint(*self.TE_range)
        TR = self.R.randint(*self.TR_range)
        IR = self.R.randint(*self.IR_range)
        return TE, TR, IR

    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        # 随机生成 TE 和 TR 的值
        TE, TR, IR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-8
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)

        # tmp = torch.relu(1 - 2 * torch.exp(-IR / t1) + torch.exp(-TR / t1))
        tmp = torch.relu(1 - 2 * torch.exp(-IR / t1) + 2 * torch.exp(-(TR-TE/2)/t1)- torch.exp(-TR / t1))
        T2FLAIR = torch.abs(pd * torch.exp(-TE / t2) * tmp)

        d['t2flair'] = T2FLAIR
        d['te_t2flair'] = TE
        d['tr_t2flair'] = TR
        d['ir_t2flair'] = IR
        return d

class RandSynthesizeT1flair_tse_temp(MapTransform, RandomizableTransform):
    ###输入指定参数
    ###
    def __init__(self, keys, TE_range=25, TR_range=2290, IR_range=750):
        super().__init__(keys)
        self.TE_range = TE_range
        self.TR_range = TR_range
        self.IR_range = IR_range

    def randomize(self):
        TE = self.TE_range
        TR = self.TR_range
        IR = self.IR_range
        return TE, TR, IR

    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        # 随机生成 TE 和 TR 的值
        TE, TR, IR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-7
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)
        # 使用公式合成 T1W 图像
        tmp = torch.relu(1 - 2 * torch.exp(-IR / t1) + torch.exp(-TR / t1))
        T1w = torch.abs(pd * torch.exp(-TE / t2) * tmp)
        d['t1w'] = T1w
        d['te_t1w'] = TE
        d['tr_t1w'] = TR
        d['ir_t1w'] = IR
        return d

class RandSynthesizeT2w_tse_temp(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE_range=93, TR_range=5374):
        super().__init__(keys)
        self.TE_range = TE_range
        self.TR_range = TR_range

    def randomize(self):
        TE = self.TE_range
        TR = self.TR_range
        return TE, TR

    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        TE, TR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-8
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)
        T2w = torch.abs(pd * torch.exp(-TE / t2) * (1 - 2 * torch.exp(-(TR - TE/2) / t1) + torch.exp(-TR / t1)))
        d['t2w'] = T2w
        d['te_t2w'] = TE
        d['tr_t2w'] = TR
        return d
    
class RandSynthesizeT2flair_tse_temp(MapTransform, RandomizableTransform):
    def __init__(self, keys, TE_range=92, TR_range=9000, IR_range=2474):
        super().__init__(keys)
        self.TE_range = TE_range
        self.TR_range = TR_range
        self.IR_range = IR_range

    def randomize(self):
        TE = self.TE_range
        TR = self.TR_range
        IR = self.IR_range
        return TE, TR, IR

    def __call__(self, data):
        d = dict(data)
        m0 = d['pdm']
        t1 = d['t1m']
        t2 = d['t2m']
        pd = torch.abs(m0)
        # 随机生成 TE 和 TR 的值
        TE, TR, IR = self.randomize()
        # 将 t2map_slice 和 t1map_slice 中的0替换为一个极小的正数
        epsilon = 1e-8
        t2 = t2.clamp(min=epsilon)
        t1 = t1.clamp(min=epsilon)

        tmp = torch.relu(1 - 2 * torch.exp(-IR / t1) + torch.exp(-TR / t1))
        T2FLAIR = torch.abs(pd * torch.exp(-TE / t2) * tmp)

        d['t2flair'] = T2FLAIR
        d['te_t2flair'] = TE
        d['tr_t2flair'] = TR
        d['ir_t2flair'] = IR
        return d
