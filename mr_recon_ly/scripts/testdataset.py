from datasets import get_train_valid_loader_parm
import os
from types import SimpleNamespace as NS
import matplotlib.pyplot as plt
import torch
import click
from pathlib import Path
import numpy as np
from skimage import exposure, io
def apply_window_level(image, upper_bound):
    # print(f"Original image range: min={image.min()}, max={image.max()}")
    
    # Normalize to the range [0, 1.3]
    windowed_image = image / upper_bound
    # print(f"Normalized image range: min={windowed_image.min()}, max={windowed_image.max()}")
    
    # Scale to the range [0, 255]
    windowed_image = (windowed_image * 255).astype(np.uint8)
    print(f"Final image range: min={windowed_image.min()}, max={windowed_image.max()}")
    
    # Print the mapped value for original value 1
    # original_value = 1
    # mapped_value = (original_value / upper_bound) * 255
    # print(f"Original value {original_value} maps to {mapped_value:.2f} in the saved image.")
    
    return windowed_image
# 定义一个函数来保存图像
def save_image(image, path, title="Image"):
    image1 = exposure.adjust_gamma(image, 2)
    # image = apply_window_level(image, 10)
    plt.imshow(image1, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.savefig(path)
    plt.close()

@click.command()
@click.option('--method', type=click.Choice(["base", "tetr"]), default="base", help='Methods: [base, tetr]')
@click.option('--dim', type=int, default=2, help='Dimension of the model')
@click.option('--batch_size', type=int, default=13, help='Data loader batch size (batch_size>1 is suitable for varying input size)')
@click.option('--num_workers', type=int, default=4, help='Number of workers to use in data loader')
@click.option('--num_epochs', type=int, default=2000, help='number of training epochs')
@click.option('--exp_dir', type=click.Path(), default=str(Path.home() / "Data1" / "mri_recon"), help='output directory to save training logs')
@click.option('--suffix', type=str, default='', help='experiment name (a folder will be created with this name to store the results)')
@click.option('--loss', type=click.Choice(["L1", "L2"]), default="L1", help='Loss function')
@click.option('--lr', type=float, default=0.01, help='learning rate')
@click.option('--lr_schedule', type=str, default='cos', help='Lr schedule')
@click.option('--weight_decay', type=float, default=0.0, help='ridge regularization factor')
@click.option('--dropout', type=float, default=0.0, help='dropout probability for U-Net')
@click.option('--norm', type=str, default='batch', help='Normalization layer for U-Net')
@click.option('--features', '-f', type=int, multiple=True, default=[16, 32, 64, 128], help='numbers of features (see monai.networks.nets.unet)')
@click.option('--resume_checkpoint', is_flag=True, help='if True, training starts from a model checkpoint')
@click.option('--val_interval', type=int, default=2, help='interval of validation')
@click.option('--use_mask', is_flag=True, help='if True, use mask for loss calculation')
@click.option('--gpu', type=str, default='0', help='GPU id')
@click.option('--amp', is_flag=True, help='Mixed precision training')
@click.option('--debug', is_flag=True)
@click.option('--type', type=str, default='unet', help='parm:T1W image with parm te,tr')
@click.option('--useBN', help='enables batch normalization', flag_value=True)
def main(**kwargs):
    args = NS(**kwargs)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    # 获取训练和验证数据加载器
    train_loader, val_loader = get_train_valid_loader_parm(args)

    # 保存训练数据中的图像
    train_save_dir = "/homes/ljchen/data/t1w/train_images"  # 指定保存训练图像的目录
    os.makedirs(train_save_dir, exist_ok=True)

    # 从训练数据加载器中获取一个批次
    data_iter = iter(train_loader)
    batch = next(data_iter)

    # 假设数据包含't1w'图像
    images = batch['t1w']  # 根据您的实际键名进行调整
    te = batch['te']
    tr = batch['tr']
    if torch.is_tensor(images):
        images = images.cpu().numpy()  # 确保数据在CPU上
    # 检查te和tr的长度是否与图像数量相同 
    # assert len(te) == len(tr) == images.shape[-1], "Length of te or tr does not match the number of images in the batch"
    # 保存批次中的每一张图像
    for i in range(images.shape[0]):  # 保存所有图像
        # print("images.shape:", images.shape)
        save_path = os.path.join(train_save_dir, f"train_image_{i+1}_{te[i]}_{tr[i]}.png")
        save_image(images[i, 0, :, :], save_path, title=f"Train Image {i}_{te[i]}_{tr[i]}")  # [0] 用于去掉通道维度
    # # 保存验证数据中的图像
    # val_save_dir = "/homes/ljchen/data/t1w/val_images"  # 指定保存验证图像的目录
    # os.makedirs(val_save_dir, exist_ok=True)

    # 从验证数据加载器中获取一个批次
    # data_iter = iter(val_loader)
    # batch = next(data_iter)

    # # 假设数据包含't1w'图像
    # images = batch['t1w']  # 根据您的实际键名进行调整
    # te_val = batch['te']
    # tr_val = batch['tr']
    # print(te_val)
    # if torch.is_tensor(images):
    #     images = images.cpu().numpy()  # 确保数据在CPU上

    # # 保存批次中的每一张图像
    # print(images.shape)
    # for i in range(images.shape[-1]):  # 保存所有图像
    #     save_path = os.path.join(val_save_dir, f"val_image_{i}_{te_val[i]}_{tr_val[i]}.png")
    #     save_image(images[0, 0, :, :, i], save_path, title=f"Val Image {i}_{te_val[i]}_{tr_val[i]}")  # [0] 用于去掉通道维度

if __name__ == "__main__":
    main()
# def __main__(**kwargs):
#     args = NS(**kwargs)
#     os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

#     main(args)

# __main__()

