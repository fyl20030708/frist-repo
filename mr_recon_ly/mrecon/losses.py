from typing import Sequence, Union
import torch
import torch.nn.functional as F
from monai.utils.misc import ensure_tuple_rep
from monai.metrics.regression import _gaussian_kernel, convert_to_dst_type

from torch.nn.modules.loss import _Loss

from .enums import LOSSES
from monai.metrics.regression import KernelType
from monai.utils import LossReduction, ensure_tuple_rep
from monai.losses import PerceptualLoss
import torch
import torch.nn as nn
from torchvision import models
# from radimagenet_models.models.resnet import radimagenet_resnet50


class CustomPerceptualLoss(PerceptualLoss):
    @staticmethod
    def load_radimagenet_resnet50(pretrained_path, device):
        model = radimagenet_resnet50(pretrained=False)  # 初始化模型，不下载预训练权重
        state_dict = torch.load(pretrained_path, map_location=device)  # 加载本地预训练权重
        model.load_state_dict(state_dict)
        return model

    def __init__(self, spatial_dims, network_type, is_fake_3d, fake_3d_ratio=0.5, cache_dir=None,
                 pretrained=True, pretrained_path=None, pretrained_state_dict_key=None, channel_wise=False, device="cpu"):
        super().__init__(spatial_dims, network_type, is_fake_3d, fake_3d_ratio, cache_dir,
                         pretrained, pretrained_path, pretrained_state_dict_key, channel_wise)
        self.device = device
        if network_type == "radimagenet_resnet50":
            self.perceptual_function.model = self.load_radimagenetresnet50(pretrained_path, device)


class CombinedLoss(nn.Module):
    def __init__(self, loss_fn1, loss_fn2, alpha=1):
        """
        Initialize the combined loss function.

        :param loss_fn1: The first loss function to be combined.
        :param loss_fn2: The second loss function to be combined, accept addtional mask input.
        :param alpha: The weight for the second loss function.
        """
        super(CombinedLoss, self).__init__()
        self.loss_fn1 = loss_fn1
        self.loss_fn2 = loss_fn2
        self.alpha = alpha

    def forward(self, outputs, targets, mask=None):
        """
        Compute the combined loss.

        :param outputs: The outputs of your model.
        :param targets: The ground truth.
        :return: The combined loss.
        """
        # Compute the individual losses
        if mask is not None:
            loss1 = self.loss_fn1(outputs[mask > 0].view(-1), targets[mask > 0].view(-1))
        else:
            loss1 = self.loss_fn1(outputs, targets)
        # if isinstance(self.loss_fn2, PerceptualLoss):
        #     loss2 = self.loss_fn2(outputs, targets)
        loss2 = self.loss_fn2(outputs, targets, mask)

        # Combine the losses with the specified weights
        combined_loss = loss1 + self.alpha * loss2

        return combined_loss


class VGGloss(nn.Module):
    def __init__(self, layers=[3, 8, 15, 22], requires_grad=False):
        super(VGGloss, self).__init__()
        vgg_pretrained = models.vgg19(pretrained=True).features
        self.layers = layers
        self.vgg_slices = nn.ModuleList()
        for i in range(len(layers)):
            if i == 0:
                self.vgg_slices.append(nn.Sequential(*[vgg_pretrained[j] for j in range(layers[i])]))
            else:
                self.vgg_slices.append(nn.Sequential(*[vgg_pretrained[j] for j in range(layers[i-1], layers[i])]))
        
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, x, y):
        device = x.device
        self.to(device)
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        if y.size(1) == 1:
            y = y.repeat(1, 3, 1, 1)
        x_vgg, y_vgg = x, y
        loss = 0
        for vgg_slice in self.vgg_slices:
            x_vgg = vgg_slice(x_vgg)
            y_vgg = vgg_slice(y_vgg)
            loss += F.l1_loss(x_vgg, y_vgg)
        return loss


class StructuralLoss(_Loss):
    """
    Compute the loss function based on the Structural Similarity Index Measure (SSIM) Metric.

    For more info, visit
        https://vicuesoft.com/glossary/term/ssim-ms-ssim/

    SSIM reference paper:
        Wang, Zhou, et al. "Image quality assessment: from error visibility to structural
        similarity." IEEE transactions on image processing 13.4 (2004): 600-612.
    """

    def __init__(
        self,
        spatial_dims: int,
        data_range: float = 1.0,
        kernel_type: Union[KernelType, str] = KernelType.GAUSSIAN,
        win_size: Union[int, Sequence[int]] = 11,
        kernel_sigma: Union[float, Sequence[float]] = 1.5,
        k1: float = 0.01,
        k2: float = 0.03,
        use_ssim: bool = False,
        return_cs: bool = False,
        squared: bool = False,
        reduction: Union[LossReduction, str] = LossReduction.MEAN,
        device: torch.device = "cpu"
    ):
        """
        Args:
            spatial_dims: number of spatial dimensions of the input images.
            data_range: value range of input images. (usually 1.0 or 255)
            kernel_type: type of kernel, can be "gaussian" or "uniform".
            win_size: window size of kernel
            kernel_sigma: standard deviation for Gaussian kernel.
            k1: stability constant used in the luminance denominator
            k2: stability constant used in the contrast denominator
            use_ssim: use ssim metric instead of structure only.
            reduction: {``"none"``, ``"mean"``, ``"sum"``}
                Specifies the reduction to apply to the output. Defaults to ``"mean"``.
                - ``"none"``: no reduction will be applied.
                - ``"mean"``: the sum of the output will be divided by the number of elements in the output.
                - ``"sum"``: the output will be summed.

        """
        super().__init__(reduction=LossReduction(reduction).value)
        self.spatial_dims = spatial_dims
        self._data_range = data_range
        self.kernel_type = kernel_type
        self.use_ssim = use_ssim
        self.squared = squared
        self.return_cs = return_cs
        self.device = device

        if not isinstance(win_size, Sequence):
            win_size = ensure_tuple_rep(win_size, spatial_dims)
        self.kernel_size = win_size

        if not isinstance(kernel_sigma, Sequence):
            kernel_sigma = ensure_tuple_rep(kernel_sigma, spatial_dims)
        self.kernel_sigma = kernel_sigma

        self.k1 = k1
        self.k2 = k2

    def compute_structural_metric(
        self,
        y_pred: torch.Tensor,
        y: torch.Tensor,
        spatial_dims: int,
        kernel_size: int,
        kernel_sigma: float,
        data_range: float = 1.0,
        kernel_type: KernelType = KernelType.GAUSSIAN,
        k1: float = 0.01,
        k2: float = 0.03,
        squared: bool = False,
        return_ssim: bool = False,
        return_cs: bool = False,
        device: torch.device = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Function to compute the Structural Similarity Index Measure (SSIM) and Contrast Sensitivity (CS) for a batch
        of images.

        Args:
            y_pred: batch of predicted images with shape (batch_size, channels, spatial_dim1, spatial_dim2[, spatial_dim3])
            y: batch of target images with shape (batch_size, channels, spatial_dim1, spatial_dim2[, spatial_dim3])
            kernel_size: the size of the kernel to use for the SSIM computation.
            kernel_sigma: the standard deviation of the kernel to use for the SSIM computation.
            spatial_dims: number of spatial dimensions of the images (2, 3)
            data_range: the data range of the images.
            kernel_type: the type of kernel to use for the SSIM computation. Can be either "gaussian" or "uniform".
            k1: the first stability constant.
            k2: the second stability constant.

        Returns:
            ssim: the Structural Similarity Index Measure score for the batch of images.
            cs: the Contrast Sensitivity for the batch of images.
        """
        if y.shape != y_pred.shape:
            raise ValueError(f"y_pred and y should have same shapes, got {y_pred.shape} and {y.shape}.")

        num_channels = y_pred.size(1)

        kernel_size = ensure_tuple_rep(kernel_size, spatial_dims)
        kernel_sigma = ensure_tuple_rep(kernel_sigma, spatial_dims)

        if kernel_type == KernelType.GAUSSIAN:
            kernel = _gaussian_kernel(spatial_dims, num_channels, kernel_size, kernel_sigma)
        elif kernel_type == KernelType.UNIFORM:
            kernel = torch.ones((num_channels, 1, *kernel_size)) / torch.prod(torch.tensor(kernel_size))

        kernel = convert_to_dst_type(src=kernel, dst=y_pred)[0]
        kernel.to(device)

        c1 = (k1 * data_range) ** 2  # stability constant for luminance
        c2 = (k2 * data_range) ** 2  # stability constant for contrast

        conv_fn = getattr(F, f"conv{spatial_dims}d")
        mu_x = conv_fn(y_pred, kernel, groups=num_channels)
        mu_y = conv_fn(y, kernel, groups=num_channels)
        mu_xx = conv_fn(y_pred * y_pred, kernel, groups=num_channels)
        mu_yy = conv_fn(y * y, kernel, groups=num_channels)
        mu_xy = conv_fn(y_pred * y, kernel, groups=num_channels)

        sigma_xx = mu_xx - mu_x * mu_x
        sigma_yy = mu_yy - mu_y * mu_y
        sigma_xy = mu_xy - mu_x * mu_y

        if return_ssim:
            # contrast_sensitivity = (2 * sigma_xy + c2) / (sigma_xx + sigma_yy + c2)
            # luminance_sensitivity = ((2 * mu_x * mu_y + c1) / (mu_x**2 + mu_y**2 + c1))
            return ((2 * mu_x * mu_y + c1) / (mu_x**2 + mu_y**2 + c1)) * (2 * sigma_xy + c2) / (sigma_xx + sigma_yy + c2)

        if return_cs:
            return (2 * sigma_xy + c2) / (sigma_xx + sigma_yy + c2)

        if squared:
            structure = (sigma_xy + c2/2).pow(2) / ((sigma_xx * sigma_yy) + c2/2)
            return structure

        # Apply softplus to the potentially unstable square root operation
        softplus = torch.nn.Softplus()
        # structure = (sigma_xy + c2 / 2) / (softplus(torch.sqrt(sigma_xx) * torch.sqrt(sigma_yy)) + c2 / 2 + epsilon)
        structure = (sigma_xy + c2 / 2) / (softplus(sigma_xx * sigma_yy) + c2 / 2 + 1e-8)

        return structure

    @property
    def data_range(self) -> float:
        return self._data_range

    @data_range.setter
    def data_range(self, value: float) -> None:
        self._data_range = value
        # self.ssim_metric.data_range = value

    def forward(self, input: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            input: batch of predicted images with shape (batch_size, channels, spatial_dim1, spatial_dim2[, spatial_dim3])
            target: batch of target images with shape (batch_size, channels, spatial_dim1, spatial_dim2[, spatial_dim3])

        Returns:
            1 minus the ssim index (recall this is meant to be a loss function)
        """
        min_val = min(input.min().item(), target.min().item())
        max_val = max(input.max().item(), target.max().item())
        self.data_range = max_val - min_val
    
        struct_value = self.compute_structural_metric(
            input,
            target,
            spatial_dims=self.spatial_dims,
            kernel_size=self.kernel_size,
            kernel_sigma=self.kernel_sigma,
            data_range=self.data_range,
            kernel_type=self.kernel_type,
            k2=self.k2,
            squared=self.squared,
            return_ssim=self.use_ssim,
            device=self.device
        )

        if mask is not None:
            mask = torch.nn.functional.interpolate(mask, size=struct_value.shape[-self.spatial_dims:], mode="nearest")
            loss: torch.Tensor = 1 - struct_value[mask > 0].view(-1, 1)
        else:
            loss: torch.Tensor = 1 - struct_value.view(-1, 1)

        if self.reduction == LossReduction.MEAN.value:
            loss = torch.mean(loss)  # the batch average
        elif self.reduction == LossReduction.SUM.value:
            loss = torch.sum(loss)  # sum over the batch
        else:
            raise NotImplementedError(f"Not supported reduction {self.reduction}")

        return loss


class TotalLoss(_Loss):
    def __init__(self, size_average=None, reduce=None, reduction = 'mean'):
        super().__init__(size_average, reduce, reduction)

    def __call__(self, *args, **kwds):
        return


def get_loss(name: LOSSES, device, **loss_kwargs):
    if name == LOSSES.L1:
        return torch.nn.L1Loss(**loss_kwargs)
    elif name == LOSSES.L2:
        return torch.nn.MSELoss(**loss_kwargs)
    elif name == LOSSES.SSIM:
        return StructuralLoss(spatial_dims=2, data_range=1, win_size=10, device=device, use_ssim=True, **loss_kwargs)
    elif name == LOSSES.SmoothL1:
        return torch.nn.SmoothL1Loss()
    elif name == LOSSES.Structure:
        return StructuralLoss(spatial_dims=2, data_range=1, win_size=10, device=device)
    elif name == LOSSES.StructuralL1:
        l1_loss = torch.nn.L1Loss()
        struct_loss = StructuralLoss(spatial_dims=2, data_range=1, win_size=10, squared=False, device=device)
        return CombinedLoss(l1_loss, struct_loss, alpha=0.01)
    elif name == LOSSES.SSIML1:
        l1_loss = torch.nn.L1Loss()
        ssim_loss = StructuralLoss(spatial_dims=2, data_range=1, win_size=10, device=device, use_ssim=True)
        return CombinedLoss(l1_loss, ssim_loss, alpha=0.01)
    elif name == LOSSES.VGG:
        l1_loss = torch.nn.L1Loss()
        vgg_loss = VGGloss()
        return CombinedLoss(l1_loss, vgg_loss, alpha=0.2)
    elif name == LOSSES.SSIMVGG:
        ssim_loss = StructuralLoss(spatial_dims=2, data_range=1, win_size=10, device=device, use_ssim=True)
        vgg_loss = VGGloss()
        return CombinedLoss(vgg_loss, ssim_loss, alpha=2)
    elif name == LOSSES.PERCEPTUAL:
        l1_loss = torch.nn.L1Loss()
        # perceptual_loss = CustomPerceptualLoss(
        #     spatial_dims=2,
        #     network_type="radimagenet_resnet50",
        #     is_fake_3d=False,
        #     pretrained_path="E:/12/RadImageNet-ResNet50_notop.pth",
        #     device=device
        # )
        perceptual_loss = PerceptualLoss(spatial_dims=2, network_type="radimagenet_resnet50", is_fake_3d=False).to(device)
        return CombinedLoss(l1_loss, perceptual_loss, alpha=0.3)
    else:
        raise NotImplementedError(f"not support loss {name}")
    

        
