from enum import Enum


class LOSSES(str, Enum):
    L1 = "l1"
    L2 = "l2"
    SSIM = 'ssim'
    SmoothL1 = "smooth_l1"
    Structure = "structure"
    StructuralL1 = "struct_l1"
    SSIML1 = 'ssim_l1'
    VGG = 'vgg'
    SSIMVGG = 'ssimvgg'
    PERCEPTUAL = 'perceptual'


class METHODS(str, Enum):
    BASE = 'base'
    TETR = 'tetr'


class MODELS(str, Enum):
    UNET = 'unet'
    PARM = 'parm'
    PARM_INVERSE = 'parm_inverse'
    PARM_MULTI = 'parm_multi'
    PIUNet = 'piunet'
    PRAM_IR = 'parmIR'
    PRAM_v2 = 'parmv2'
    PRAM_v3 = 'parmv3'
    NOPRAM = 'noparm'
    NOPRAMv2 = 'noparmv2'
    PRAM_v2_BN = 'parmv2_BN'
    PRAM_v2_BN1 = 'parmv2_BN1'
    PARM_v2_tse = 'parmv2_tse'
    NO_FLAIR = 'noFlair'
