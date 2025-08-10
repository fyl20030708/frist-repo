import json
import logging
import os
import sys
import time
import csv
import warnings
from pathlib import Path
from types import SimpleNamespace as NS
import SimpleITK as sitk
import click
import numpy as np
import nibabel as nib
import torch
from monai.utils.misc import set_determinism
from monai.transforms import SaveImaged
from monai.visualize import plot_2d_or_3d_image
from enums import LOSSES, METHODS, MODELS
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import random
from mrecon.enums import LOSSES, METHODS
from losses import get_loss
from lr_schedulers import get_lr_scheduler
from model import get_model
from utils import PathEncoder, initialize_weights, skimage_ssim, save_sourcecode
from skimage.metrics import peak_signal_noise_ratio as psnr
from datasets import get_train_valid_loader, get_train_valid_loader_parm
import torch.multiprocessing as mp
from scipy.stats import ttest_ind
warnings.filterwarnings("ignore")
def normalize_to_range(img, min_val, max_val):
    """将图像数据归一化到 [0, 1] 范围内"""
    return (img - min_val) / (max_val - min_val)

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
def trainer(args):
    set_seed(42)
    set_determinism(0)
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    exp_name = (
        f'unet_{args.loss}_{args.lr_schedule}_{args.norm}_'
        f'{"masked" if args.use_mask else ""}_{time.strftime("%M%S")}'
        f'{args.suffix}'
    )

    output_dir = args.exp_dir / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'config.txt', 'w') as file:
        json.dump(vars(args), file, indent=2, cls=PathEncoder)
    mdme_dataset_path = Path(__file__).parent.parent / 'datasets/mdme_dataset.py'
    save_sourcecode(code_rootdir=Path(__file__).parent, out_dir=output_dir, additional_files=[str(mdme_dataset_path)])
    writer = SummaryWriter(output_dir)

    # create training-validation data loaders
    mp.set_start_method('spawn', force=True)
    if args.type == "parm":
        train_loader, val_loader, _ = get_train_valid_loader_parm(args)
    else:
        train_loader, val_loader, _ = get_train_valid_loader(args)
    # create the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(
        args.network,
        dim=2,
        features=args.features,
        dropout=args.dropout,
        norm=args.norm,
    )
    initialize_weights(model)
    gpu_ids = list(map(int, args.gpu.split(',')))
    if len(args.gpu) > 1:
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
    model.to(device)
    print("#model_params:", np.sum([len(p.flatten()) for p in model.parameters()]))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_lr_scheduler(args, optimizer)
    if args.resume_checkpoint:
        path_dir = os.path.join(args.exp_dir, args.checkpoint_dir, 'unet_mri_reconstruction_best_psnr.pt')
        checkpoint = torch.load(path_dir)
        state_dict = checkpoint['model_state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v  # 去掉 'module.' 前缀
            else:
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_psnr_all = checkpoint.get('best_psnr_all', 0)
        # model.load_state_dict(torch.load(args.checkpoint_dir))
        print("resume training from a given checkpoint...")
    else:
        best_psnr_all = -1
        start_epoch = 0

    # create the loss function
    loss_function = get_loss(args.loss, device=device)

    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    # start a typical PyTorch training loop
    best_metric_t1m = -1
    best_metric_t2m = -1
    best_metric_pdm = -1
    best_ssim_all = -1
    # best_psnr_all = -1
    best_metric_epoch = -1
    best_psnr_t1m = -1
    best_psnr_t2m = -1
    best_psnr_pdm = -1
    best_psnr_epoch = -1
    tic = time.time()
    patience = 150  # Number of epochs to wait for improvement
    patience_counter = 0
    for epoch in range(start_epoch, args.num_epochs):
        print("-" * 10)
        print(f"epoch {epoch + 1}/{args.num_epochs}")
        model.train()
        epoch_loss = 0
        step = 0
        for batch_data in train_loader:
            input_t1w, input_t2w, input_t2flair, target_t1map, target_t2map, target_pdmap = (
                batch_data['t1w'], 
                batch_data['t2w'], 
                batch_data['t2flair'], 
                batch_data["t1m"], 
                batch_data["t2m"], 
                batch_data["pdm"])
            te, tr, ir = batch_data["te_t1w"], batch_data['tr_t1w'], batch_data['ir_t1w']
            te_t2w, tr_t2w = batch_data["te_t2w"], batch_data['tr_t2w']
            te_t2flair, tr_t2flair, ir_t2flair = batch_data["te_t2flair"], batch_data['tr_t2flair'], batch_data['ir_t2flair']
            te = torch.tensor(te, dtype=torch.float32)
            tr = torch.tensor(tr, dtype=torch.float32)
            ir = torch.tensor(ir, dtype=torch.float32)
            te_t2w = torch.tensor(te_t2w, dtype=torch.float32)
            tr_t2w = torch.tensor(tr_t2w, dtype=torch.float32)
            te_t2flair = torch.tensor(te_t2flair, dtype=torch.float32)
            tr_t2flair = torch.tensor(tr_t2flair, dtype=torch.float32)
            ir_t2flair = torch.tensor(ir_t2flair, dtype=torch.float32)
            mask = (target_t1map > 0).float() if args.use_mask else None
            step += 1
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.amp):
                if args.network == 'noparmv2':
                    t1m, t2m, pdm = model(input_t1w.to(device), input_t2w.to(device), input_t2flair.to(device))
                else:
                    t1m, t2m, pdm = model(input_t1w.to(device), input_t2w.to(device), input_t2flair.to(device),
                    te.to(device), tr.to(device), ir.to(device),
                    te_t2w.to(device), tr_t2w.to(device),
                    te_t2flair.to(device), tr_t2flair.to(device), ir_t2flair.to(device))
                t1m = torch.relu(t1m)
                t2m = torch.relu(t2m)
                pdm = torch.relu(pdm)
                if args.loss in [LOSSES.Structure, LOSSES.SSIM, LOSSES.StructuralL1, LOSSES.SSIML1, LOSSES.VGG, LOSSES.SSIMVGG, LOSSES.PERCEPTUAL]:
                    # loss = loss_function(out, target.to(device), mask=mask)
                    loss_t1map = loss_function(t1m, target_t1map.to(device), mask=mask)
                    loss_t2map = loss_function(t2m, target_t2map.to(device), mask=mask)
                    loss_pdmap = loss_function(pdm, target_pdmap.to(device), mask=mask)
                    loss = loss_t1map * 0.1 + loss_t2map * 0.5 + loss_pdmap * 0.15
                elif args.use_mask:
                    masked_groundtruth_t1map = target_t1map[mask > 0].view(-1)
                    masked_predictions_t1map = t1m[mask > 0].view(-1)
                    loss_t1map = loss_function(masked_predictions_t1map, masked_groundtruth_t1map.to(device))
                    
                    masked_groundtruth_t2map = target_t2map[mask > 0].view(-1)
                    masked_predictions_t2map = t2m[mask > 0].view(-1)
                    loss_t2map = loss_function(masked_predictions_t2map, masked_groundtruth_t2map.to(device))
                    
                    masked_groundtruth_pdmap = target_pdmap[mask > 0].view(-1)
                    masked_predictions_pdmap = pdm[mask > 0].view(-1)
                    loss_pdmap = loss_function(masked_predictions_pdmap, masked_groundtruth_pdmap.to(device))
                    loss = loss_t1map * 0.1 + loss_t2map * 0.5 + loss_pdmap * 0.15
                    # loss = loss_function(masked_predictions, masked_groundtruth.to(device))
                else:
                    loss_t1map = loss_function(t1m, target_t1map.to(device))
                    loss_t2map = loss_function(t2m, target_t2map.to(device))
                    loss_pdmap = loss_function(pdm, target_pdmap.to(device))
                    loss = loss_t1map * 0.1 + loss_t2map * 0.5 + loss_pdmap * 0.15
                    # if epoch < 100:
                    #     epoch_ratio = epoch / 3600
                    # else:
                    #     epoch_ratio = epoch / 2000
                    # high_weight = 0.1 + 10 * epoch_ratio
                    # # 计算高权重部分的损失
                    # high_weight_loss_t1map = loss_function(t1m[mask1 != 1], target_t1map[mask1 != 1].to(device))
                    # # 计算其余部分的损失
                    # low_weight_loss_t1map = loss_function(t1m[mask1 == 1], target_t1map[mask1 == 1].to(device))
                    # # 最终的 t1map 损失
                    # loss_t1map = high_weight_loss_t1map * high_weight + low_weight_loss_t1map

                    # high_weight_loss_t2map = loss_function(t2m[mask1 != 1], target_t2map[mask1 != 1].to(device))
                    # low_weight_loss_t2map = loss_function(t2m[mask1 == 1], target_t2map[mask1 == 1].to(device))
                    # loss_t2map = high_weight_loss_t2map * high_weight + low_weight_loss_t2map
                    
                    # high_weight_loss_pdmap = loss_function(pdm[mask1 != 1], target_pdmap[mask1 != 1].to(device))
                    # low_weight_loss_pdmap = loss_function(pdm[mask1 == 1], target_pdmap[mask1 == 1].to(device))
                    # loss_pdmap = high_weight_loss_pdmap * high_weight + low_weight_loss_pdmap
                    # # 最终的总损失
                    # loss = loss_t1map * 0.2 + loss_t2map + loss_pdmap * 0.3
            if args.amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            epoch_loss += loss.item()
            print(f"{step}, train_loss: {epoch_loss/step:.4f}")

        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                writer.add_histogram(f'Gradients/{name}', param.grad, global_step=epoch + 1)

        for param_group in optimizer.param_groups:
            writer.add_scalar('learning_rate', param_group['lr'], epoch + 1)

        if args.lr_schedule not in ["restart", "reduce"]:
            scheduler.step()

        epoch_loss /= step
        writer.add_scalar("train_loss", epoch_loss, epoch + 1, new_style=True)
        plot_2d_or_3d_image(input_t1w, step=epoch+1, writer=writer, tag="train/T1w")
        plot_2d_or_3d_image(input_t2w, step=epoch+1, writer=writer, tag="train/T2w")
        plot_2d_or_3d_image(input_t2flair, step=epoch+1, writer=writer, tag="train/T2FLAIR")
        plot_2d_or_3d_image(target_t1map, step=epoch+1, writer=writer, tag="train/t1map")
        plot_2d_or_3d_image(target_t2map, step=epoch+1, writer=writer, tag="train/t2map")
        plot_2d_or_3d_image(target_pdmap, step=epoch+1, writer=writer, tag="train/pdmap")
        plot_2d_or_3d_image(t1m, step=epoch+1, writer=writer, tag="train/Predict_t1m")
        plot_2d_or_3d_image(t2m, step=epoch+1, writer=writer, tag="train/Predict_t2m")
        plot_2d_or_3d_image(pdm, step=epoch+1, writer=writer, tag="train/Predict_pdm")
        print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f} time elapsed: {(time.time()-tic)/60:.2f} mins")
        torch.cuda.empty_cache()
        # validation
        if (epoch + 1) % args.val_interval == 0:
            model.eval()
            with torch.no_grad():
                val_losses = list()
                case_ssims_pdm = []
                case_ssims_t1m = []
                case_ssims_t2m = []
                case_psnrs_pdm = []
                case_psnrs_t1m = []
                case_psnrs_t2m = []
                for val_data in val_loader:
                    input_t1w, input_t2w, input_t2flair, target_t1map, target_t2map, target_pdmap = val_data['t1w'], val_data['t2w'], val_data['t2flair'], val_data["t1m"], val_data["t2m"], val_data["pdm"]
                    te, tr, ir = val_data["te_t1w"], val_data['tr_t1w'], val_data['ir_t1w']
                    te_t2w, tr_t2w = val_data["te_t2w"], val_data['tr_t2w']
                    te_t2flair, tr_t2flair, ir_t2flair = val_data["te_t2flair"], val_data['tr_t2flair'], val_data['ir_t2flair']
                    te = torch.tensor(te.clone().detach(), dtype=torch.float32)
                    tr = torch.tensor(tr.clone().detach(), dtype=torch.float32)
                    ir = torch.tensor(ir.clone().detach(), dtype=torch.float32)
                    te_t2w = torch.tensor(te_t2w.clone().detach(), dtype=torch.float32)
                    tr_t2w = torch.tensor(tr_t2w.clone().detach(), dtype=torch.float32)
                    te_t2flair = torch.tensor(te_t2flair.clone().detach(), dtype=torch.float32)
                    tr_t2flair = torch.tensor(tr_t2flair.clone().detach(), dtype=torch.float32)
                    ir_t2flair = torch.tensor(ir_t2flair.clone().detach(), dtype=torch.float32)
        
                    mask = (target_t1map > 0).float() if args.use_mask else None
                    ssims_pdm = []
                    ssims_t1m = []
                    ssims_t2m = []
                    psnrs_pdm = []
                    psnrs_t1m = []
                    psnrs_t2m = []
                    for i in range(input_t1w.shape[-1]):
                        inp_t1w = input_t1w[..., i]
                        inp_t2w = input_t2w[..., i]
                        inp_t2flair = input_t2flair[..., i]
                        tar_t1m = target_t1map[..., i]
                        tar_t2m = target_t2map[..., i]
                        tar_pdm = target_pdmap[..., i]
                        msk = mask[..., i] if mask is not None else None
                        with torch.cuda.amp.autocast(enabled=args.amp):
                            if args.network == 'noparmv2':
                                t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device))
                            else:
                                t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device),
                                            te.to(device), tr.to(device), ir.to(device),
                                            te_t2w.to(device), tr_t2w.to(device),
                                            te_t2flair.to(device), tr_t2flair.to(device), ir_t2flair.to(device))
                            t1m = torch.relu(t1m)
                            t2m = torch.relu(t2m)
                            pdm = torch.relu(pdm)
                            if args.loss in [LOSSES.Structure, LOSSES.SSIM, LOSSES.StructuralL1, LOSSES.SSIML1, LOSSES.VGG, LOSSES.SSIMVGG, LOSSES.PERCEPTUAL]:
                                # vloss = loss_function(out, tar.to(device), mask=msk)
                                loss_t1map = loss_function(t1m, tar_t1m.to(device), mask=msk)
                                loss_t2map = loss_function(t2m, tar_t2m.to(device), mask=msk)
                                loss_pdmap = loss_function(pdm, tar_pdm.to(device), mask=msk)
                                vloss = loss_t1map * 0.1 + loss_t2map * 0.5 + loss_pdmap * 0.15
                                # vloss = loss_t1map * 0.2 + loss_t2map + loss_pdmap * 0.3
                            elif args.use_mask:
                                masked_groundtruth_t1map = tar_t1m[msk > 0].view(-1)
                                masked_predictions_t1map = t1m[msk > 0].view(-1)
                                loss_t1map = loss_function(masked_predictions_t1map, masked_groundtruth_t1map.to(device))
                                
                                masked_groundtruth_t2map = tar_t2m[msk > 0].view(-1)
                                masked_predictions_t2map = t2m[msk > 0].view(-1)
                                loss_t2map = loss_function(masked_predictions_t2map, masked_groundtruth_t2map.to(device))
                                
                                masked_groundtruth_pdmap = tar_pdm[msk > 0].view(-1)
                                masked_predictions_pdmap = pdm[msk > 0].view(-1)
                                loss_pdmap = loss_function(masked_predictions_pdmap, masked_groundtruth_pdmap.to(device))
                                vloss = loss_t1map * 0.1 + loss_t2map * 0.5 + loss_pdmap * 0.15
                                # vloss = loss_t1map * 0.2 + loss_t2map + loss_pdmap * 0.3
                            else:
                                loss_t1map = loss_function(t1m, tar_t1m.to(device))
                                loss_t2map = loss_function(t2m, tar_t2m.to(device))
                                loss_pdmap = loss_function(pdm, tar_pdm.to(device))
                                vloss = loss_t1map * 0.1 + loss_t2map * 0.5 + loss_pdmap * 0.15
                                # vloss = loss_t1map * 0.2 + loss_t2map + loss_pdmap * 0.3
                        val_losses.append(vloss.item())
                        tar_t1m[msk == 0] = 0
                        t1m[msk == 0] = 0
                        tar_t1m_np = tar_t1m.cpu().numpy().squeeze(0)
                        t1m_np = t1m.data.cpu().numpy().squeeze(0)
                        min_val_t1m = min(tar_t1m_np.min(), t1m_np.min())
                        max_val_t1m = max(tar_t1m_np.max(), t1m_np.max())
                        tar_t1m_np_normalized = normalize_to_range(tar_t1m_np, min_val_t1m, max_val_t1m)
                        t1m_np_normalized = normalize_to_range(t1m_np, min_val_t1m, max_val_t1m)
                        t1m_ssim = skimage_ssim(tar_t1m_np_normalized, t1m_np_normalized)
                        ssims_t1m.append(t1m_ssim)
                        psnrs_t1m.append(psnr(tar_t1m_np_normalized, t1m_np_normalized))
                        #计算t2m指标
                        tar_t2m[msk == 0] = 0
                        t2m[msk == 0] = 0
                        tar_t2m_np = tar_t2m.cpu().numpy().squeeze(0)
                        t2m_np = t2m.data.cpu().numpy().squeeze(0)
                        min_val_t2m = min(tar_t2m_np.min(), t2m_np.min())
                        max_val_t2m = max(tar_t2m_np.max(), t2m_np.max())
                        tar_t2m_np_normalized = normalize_to_range(tar_t2m_np, min_val_t2m, max_val_t2m)
                        t2m_np_normalized = normalize_to_range(t2m_np, min_val_t2m, max_val_t2m)
                        ssims_t2m.append(skimage_ssim(tar_t2m_np_normalized, t2m_np_normalized))
                        psnrs_t2m.append(psnr(tar_t2m_np_normalized, t2m_np_normalized))
                        #计算pdm指标
                        tar_pdm[msk == 0] = 0
                        pdm[msk == 0] = 0
                        tar_pdm_np = tar_pdm.cpu().numpy().squeeze(0)
                        pdm_np = pdm.data.cpu().numpy().squeeze(0)
                        min_val_pdm = min(tar_pdm_np.min(), pdm_np.min())
                        max_val_pdm = max(tar_pdm_np.max(), pdm_np.max())
                        tar_pdm_np_normalized = normalize_to_range(tar_pdm_np, min_val_pdm, max_val_pdm)
                        pdm_np_normalized = normalize_to_range(pdm_np, min_val_pdm, max_val_pdm)
                        ssims_pdm.append(skimage_ssim(tar_pdm_np_normalized, pdm_np_normalized))
                        psnrs_pdm.append(psnr(tar_pdm_np_normalized, pdm_np_normalized))
                        if i == 3:
                            plot_2d_or_3d_image(tar_pdm, step=epoch+1, writer=writer, tag="valid/pdmap")
                            plot_2d_or_3d_image(tar_t1m, step=epoch+1, writer=writer, tag="valid/t1map")
                            plot_2d_or_3d_image(tar_t2m, step=epoch+1, writer=writer, tag="valid/t2map")
                            plot_2d_or_3d_image(pdm, step=epoch+1, writer=writer, tag="valid/Predict_pdm")
                            plot_2d_or_3d_image(t1m, step=epoch+1, writer=writer, tag="valid/Predict_t1m")
                            plot_2d_or_3d_image(t2m, step=epoch+1, writer=writer, tag="valid/Predict_t2m")
                            plot_2d_or_3d_image(torch.abs(tar_pdm-pdm), step=epoch+1, writer=writer, tag="valid/Diff_pdm")
                            plot_2d_or_3d_image(torch.abs(tar_t1m-t1m), step=epoch+1, writer=writer, tag="valid/Diff_t1m")
                            plot_2d_or_3d_image(torch.abs(tar_t2m-t2m), step=epoch+1, writer=writer, tag="valid/Diff_t2m")
                    case_ssims_pdm.append(torch.mean(torch.tensor(ssims_pdm)))
                    case_ssims_t1m.append(torch.mean(torch.tensor(ssims_t1m)))
                    case_ssims_t2m.append(torch.mean(torch.tensor(ssims_t2m)))
                    case_psnrs_pdm.append(torch.mean(torch.tensor(psnrs_pdm)))
                    case_psnrs_t1m.append(torch.mean(torch.tensor(psnrs_t1m)))
                    case_psnrs_t2m.append(torch.mean(torch.tensor(psnrs_t2m)))
                metric_pdm = torch.mean(torch.tensor(case_ssims_pdm))
                metric_t1m = torch.mean(torch.tensor(case_ssims_t1m))
                metric_t2m = torch.mean(torch.tensor(case_ssims_t2m))
                mean_case_psnr_pdm = torch.mean(torch.tensor(case_psnrs_pdm))
                mean_case_psnr_t1m = torch.mean(torch.tensor(case_psnrs_t1m))
                mean_case_psnr_t2m = torch.mean(torch.tensor(case_psnrs_t2m))
                valid_loss = torch.mean(torch.tensor(val_losses))
                if args.lr_schedule in ["restart", "reduce"]:
                    scheduler.step(metric_pdm)
                    scheduler.step(metric_t1m)
                    scheduler.step(metric_t2m)

                # save the best checkpoint so far ssim
                if metric_t1m + metric_t2m + metric_pdm >= best_ssim_all:
                    best_ssim_all = metric_t1m + metric_t2m + metric_pdm
                    best_metric_t1m = metric_t1m
                    best_metric_t2m = metric_t2m
                    best_metric_pdm = metric_pdm
                    best_metric_epoch = epoch + 1
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'loss': epoch_loss,
                    }, os.path.join(output_dir, "unet_mri_reconstruction_best_ssim.pt"))
                    # torch.save(model.state_dict(), os.path.join(output_dir, "unet_mri_reconstruction_best_ssim.pt"))
                    print("saved new best metric model")
                    patience_counter = 0
                
                # Save the best checkpoint based on PSNR
                if mean_case_psnr_t1m + mean_case_psnr_t2m + mean_case_psnr_pdm >= best_psnr_all:
                    best_psnr_all = mean_case_psnr_t1m + mean_case_psnr_t2m + mean_case_psnr_pdm
                    best_psnr_t1m = mean_case_psnr_t1m
                    best_psnr_t2m = mean_case_psnr_t2m
                    best_psnr_pdm = mean_case_psnr_pdm
                    best_psnr_epoch = epoch + 1
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'loss': epoch_loss,
                    }, os.path.join(output_dir, "unet_mri_reconstruction_best_psnr.pt"))
                    # torch.save(model.state_dict(), os.path.join(output_dir, "unet_mri_reconstruction_best_psnr.pt"))
                    print("saved new best PSNR model")
                    patience_counter = 0
                else:
                    patience_counter += 1
                print(
                    "current epoch: {} current mean t1m ssim: {:.4f} current mean t2m ssim: {:.4f} current mean pdm ssim: {:.4f} \n"
                    "current mean t1m PSNR: {:.4f} current mean t2m PSNR: {:.4f} current mean pdm PSNR: {:.4f} \n"
                    "best t1m ssim: {:.4f} best t2m ssim: {:.4f} best pdm ssim: {:.4f} at epoch {} \n"
                    "best t1m psnr: {:.4f} best t2m psnr: {:.4f} best pdm psnr: {:.4f} at epoch {}"
                    .format(
                        epoch + 1, metric_t1m, metric_t2m, metric_pdm, mean_case_psnr_t1m, mean_case_psnr_t2m, mean_case_psnr_pdm, 
                        best_metric_t1m, best_metric_t2m, best_metric_pdm, best_metric_epoch,
                        best_psnr_t1m, best_psnr_t2m, best_psnr_pdm, best_psnr_epoch
                    )
                )
                # Early stopping condition
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}, no improvement for {patience} epochs.")
                    f"best_ssim_metric at epoch: {best_metric_epoch}:best_t1mssim: {best_metric_t1m:.4f}, best_t2mssim: {best_metric_t2m:.4f}, best_pdmssim: {best_metric_pdm:.4f}"
                    f"best_psnr_metric at epoch: {best_psnr_epoch}:best_t1mPSNR: {best_psnr_t1m:.4f};best_t2mPSNR: {best_psnr_t2m:.4f};best_pdmPSNR: {best_psnr_pdm:.4f}"
                    break
                writer.add_scalar("val_mean_ssim_pdm", metric_pdm, epoch+1)
                writer.add_scalar("val_mean_ssim_t1m", metric_t1m, epoch+1)
                writer.add_scalar("val_mean_ssim_t2m", metric_t2m, epoch+1)
                writer.add_scalar("val_mean_psnr_pdm", mean_case_psnr_pdm, epoch+1)
                writer.add_scalar("val_mean_psnr_t1m", mean_case_psnr_t1m, epoch+1)
                writer.add_scalar("val_mean_psnr_t2m", mean_case_psnr_t2m, epoch+1)
                writer.add_scalar("val_mean_loss", valid_loss, epoch+1)

    print(
    f"best_ssim_metric at epoch: {best_metric_epoch}:best_t1mssim: {best_metric_t1m:.4f}, best_t2mssim: {best_metric_t2m:.4f}, best_pdmssim: {best_metric_pdm:.4f}"
    f"best_psnr_metric at epoch: {best_psnr_epoch}:best_t1mPSNR: {best_psnr_t1m:.4f};best_t2mPSNR: {best_psnr_t2m:.4f};best_pdmPSNR: {best_psnr_pdm:.4f}"
)

    writer.close()

#Test
def adjust_data(data, reference_img):
    # 获取原始数据和目标形状
    original_shape = data.shape
    target_shape = reference_img['dim'].cpu().numpy().flatten()[1:4]  # 提取 x, y, z 维度
    # 初始化目标大小的数组，填充为零
    adjusted_data = np.zeros(target_shape, dtype=data.dtype)
    # 计算在 x 和 y 方向的裁剪或填充
    crop_x = max((original_shape[0] - target_shape[0]) // 2, 0)
    crop_y = max((original_shape[1] - target_shape[1]) // 2, 0)
    if original_shape[0] > target_shape[0]:
        data = data[crop_x:original_shape[0] - crop_x, :, :]
        pad_x = 0  # 不需要填充
    else:
        pad_x = (target_shape[0] - original_shape[0]) // 2

    if original_shape[1] > target_shape[1]:
        data = data[:, crop_y:original_shape[1] - crop_y, :]
        pad_y = 0  # 不需要填充
    else:
        pad_y = (target_shape[1] - original_shape[1]) // 2

    # 将数据插入到 adjusted_data 中
    adjusted_data[
        pad_x:pad_x + data.shape[0],
        pad_y:pad_y + data.shape[1],
        :min(data.shape[2], target_shape[2])
    ] = data[:, :, :min(data.shape[2], target_shape[2])]

    return adjusted_data
def save_nifti(data, filename, reference_img): 
    data = adjust_data(data, reference_img)
    data = data.astype(np.float32)
    affine = reference_img['affine'].cpu().numpy() if isinstance(reference_img['affine'], torch.Tensor) else reference_img['affine']
    affine = np.squeeze(affine)
    new_img = nib.Nifti1Image(data, affine=affine)
    nib.save(new_img, filename)
def save_nifti_temp(data, filename, reference_img): 
    data = data.astype(np.float32)
    affine = reference_img['affine']
    affine = np.squeeze(affine)
    new_img = nib.Nifti1Image(data, affine=affine)
    nib.save(new_img, filename)
def test_model_real(args, model, device, test_loader, exp_suffix, network):
    '''
    测试真实采集的数据case1、2 暂无金标准
    '''
    model.eval()  # Set model to evaluation mode
    # exp_name = (f'te_{args.te}_tr_{args.tr}') #
    exp_name = (f'{exp_suffix}real')
    parent_dir = Path('/homes/ljchen/Data1/test_result')
    output_dir = parent_dir / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(output_dir)
    with torch.no_grad():
        case_ssims_pdm = []
        case_ssims_t1m = []
        case_ssims_t2m = []
        case_psnrs_pdm = []
        case_psnrs_t1m = []
        case_psnrs_t2m = []
        slice_metrics = []
        step_ = 0
        for idx, test_data in enumerate(test_loader):
            input_t1w, input_t2w, input_t2flair, target_t1map, target_t2map, target_pdmap = test_data['t1w'], test_data['t2w'], test_data['t2flair'], test_data["t1m"], test_data["t2m"], test_data["pdm"]
            # te, tr = test_data["te"], test_data['tr']
            te = torch.tensor([41], dtype=torch.float32)
            tr = torch.tensor([2488], dtype=torch.float32)
            # te_t2w, tr_t2w = test_data["te_t2w"], test_data['tr_t2w']
            te_t2w = torch.tensor([111], dtype=torch.float32)#80
            tr_t2w = torch.tensor([7710], dtype=torch.float32)#6000
            # te_t2flair, tr_t2flair = test_data["te_t2flair"], test_data['tr_t2flair']
            te_t2flair = torch.tensor([138], dtype=torch.float32)#81
            tr_t2flair = torch.tensor([8400], dtype=torch.float32)#9000
            ir_t2flair = torch.tensor([2399], dtype=torch.float32)
            te = torch.tensor(te.clone().detach(), dtype=torch.float32)
            tr = torch.tensor(tr.clone().detach(), dtype=torch.float32)
            te_t2w = torch.tensor(te_t2w.clone().detach(), dtype=torch.float32)
            tr_t2w = torch.tensor(tr_t2w.clone().detach(), dtype=torch.float32)
            te_t2flair = torch.tensor(te_t2flair.clone().detach(), dtype=torch.float32)
            tr_t2flair = torch.tensor(tr_t2flair.clone().detach(), dtype=torch.float32)
            ir_t2flair = torch.tensor(ir_t2flair.clone().detach(), dtype=torch.float32)
            mask = (target_t1map > 0).float() if args.use_mask else None
            ssims_pdm = []
            ssims_t1m = []
            ssims_t2m = []
            psnrs_pdm = []
            psnrs_t1m = []
            psnrs_t2m = []
            t1m_outs = []
            t2m_outs = []
            pdm_outs = []
            meta_keys = ['t1m_meta', 't2m_meta', 'pdm_meta']
            for key in meta_keys:
                meta = test_data[key]
                affine = meta['affine']
                if affine.dim() == 3:
                    affine = affine.squeeze(0)
                meta['affine'] = affine
            t1m_outs = []
            t2m_outs = []
            pdm_outs = []
            for i in range(input_t1w.shape[-1]):
                step_ += 1
                inp_t1w = input_t1w[..., i]
                inp_t2w = input_t2w[..., i]     
                inp_t2flair = input_t2flair[..., i]
                tar_t1m = target_t1map[..., i]
                tar_t2m = target_t2map[..., i]
                tar_pdm = target_pdmap[..., i]
                msk = mask[..., i] 
                with torch.cuda.amp.autocast(enabled=args.amp):
                    if network == 'noparmv2':
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device))
                    else:
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device),
                                    te.to(device), tr.to(device),
                                    te_t2w.to(device), tr_t2w.to(device),
                                    te_t2flair.to(device), tr_t2flair.to(device), ir_t2flair.to(device))
                    t1m = torch.relu(t1m)
                    t2m = torch.relu(t2m)
                    pdm = torch.relu(pdm)
                pdm[msk == 0] = 0
                t1m[msk == 0] = 0
                t2m[msk == 0] = 0
                t1m_outs.append(t1m.cpu().numpy().squeeze())
                t2m_outs.append(t2m.cpu().numpy().squeeze())
                pdm_outs.append(pdm.cpu().numpy().squeeze())
                if np.any(tar_t1m):
                    #计算t1m指标
                    tar_t1m[msk == 0] = 0
                    t1m[msk == 0] = 0
                    tar_t1m_np = tar_t1m.cpu().numpy().squeeze(0)
                    t1m_np = t1m.data.cpu().numpy().squeeze(0)
                    min_val_t1m = min(tar_t1m_np.min(), t1m_np.min())
                    max_val_t1m = max(tar_t1m_np.max(), t1m_np.max())
                    tar_t1m_np_normalized = normalize_to_range(tar_t1m_np, min_val_t1m, max_val_t1m)
                    t1m_np_normalized = normalize_to_range(t1m_np, min_val_t1m, max_val_t1m)
                    ssim_t1m = skimage_ssim(tar_t1m_np_normalized, t1m_np_normalized)
                    psnr_t1m = psnr(tar_t1m_np_normalized, t1m_np_normalized)
                    ssims_t1m.append(ssim_t1m)
                    psnrs_t1m.append(psnr_t1m)
                    #计算t2m指标
                    tar_t2m[msk == 0] = 0
                    t2m[msk == 0] = 0
                    tar_t2m_np = tar_t2m.cpu().numpy().squeeze(0)
                    t2m_np = t2m.data.cpu().numpy().squeeze(0)
                    min_val_t2m = min(tar_t2m_np.min(), t2m_np.min())
                    max_val_t2m = max(tar_t2m_np.max(), t2m_np.max())
                    tar_t2m_np_normalized = normalize_to_range(tar_t2m_np, min_val_t2m, max_val_t2m)
                    t2m_np_normalized = normalize_to_range(t2m_np, min_val_t2m, max_val_t2m)
                    ssim_t2m = skimage_ssim(tar_t2m_np_normalized, t2m_np_normalized)
                    psnr_t2m = psnr(tar_t2m_np_normalized, t2m_np_normalized)
                    ssims_t2m.append(ssim_t2m)
                    psnrs_t2m.append(psnr_t2m)
                    #计算pdm指标
                    tar_pdm[msk == 0] = 0
                    pdm[msk == 0] = 0
                    tar_pdm_np = tar_pdm.cpu().numpy().squeeze(0)
                    pdm_np = pdm.data.cpu().numpy().squeeze(0)
                    min_val_pdm = min(tar_pdm_np.min(), pdm_np.min())
                    max_val_pdm = max(tar_pdm_np.max(), pdm_np.max())
                    tar_pdm_np_normalized = normalize_to_range(tar_pdm_np, min_val_pdm, max_val_pdm)
                    pdm_np_normalized = normalize_to_range(pdm_np, min_val_pdm, max_val_pdm)
                    ssim_pdm = skimage_ssim(tar_pdm_np_normalized, pdm_np_normalized)
                    psnr_pdm = psnr(tar_pdm_np_normalized, pdm_np_normalized)
                    ssims_pdm.append(ssim_pdm)
                    psnrs_pdm.append(psnr_pdm)
                
                    slice_metrics.append({
                        'Case': idx,
                        'Slice': i,
                        'SSIM_PDM': ssim_pdm,
                        'PSNR_PDM': psnr_pdm,
                        'SSIM_T1M': ssim_t1m,
                        'PSNR_T1M': psnr_t1m,
                        'SSIM_T2M': ssim_t2m,
                        'PSNR_T2M': psnr_t2m
                    })
                    plot_2d_or_3d_image(tar_pdm, step=step_, writer=writer, tag="test/pdmap")
                    plot_2d_or_3d_image(tar_t1m, step=step_, writer=writer, tag="test/t1map")
                    plot_2d_or_3d_image(tar_t2m, step=step_, writer=writer, tag="test/t2map")
                    plot_2d_or_3d_image(pdm, step=step_, writer=writer, tag="test/Predict_pdm")
                    plot_2d_or_3d_image(t1m, step=step_, writer=writer, tag="test/Predict_t1m")
                    plot_2d_or_3d_image(t2m, step=step_, writer=writer, tag="test/Predict_t2m")
                    plot_2d_or_3d_image(torch.abs(tar_pdm.cpu()-pdm.cpu()), step=step_, writer=writer, tag="test/Diff_pdm")
                    plot_2d_or_3d_image(torch.abs(tar_t1m.cpu()-t1m.cpu()), step=step_, writer=writer, tag="test/Diff_t1m")
                    plot_2d_or_3d_image(torch.abs(tar_t2m.cpu()-t2m.cpu()), step=step_, writer=writer, tag="test/Diff_t2m")
                    plot_2d_or_3d_image(inp_t1w, step=step_, writer=writer, tag="test/T1W")
                    plot_2d_or_3d_image(inp_t2w, step=step_, writer=writer, tag="test/T2W")
                    plot_2d_or_3d_image(inp_t2flair, step=step_, writer=writer, tag="test/T2FLAIR")
                # 金标准保存
                # target_t1m_np = target_t1map.cpu().numpy().squeeze()
                # target_t2m_np = target_t2map.cpu().numpy().squeeze()
                # target_pdm_np = target_pdmap.cpu().numpy().squeeze()

                # 保存金标准的 T1M, T2M, PDM 到 NIfTI 文件
            t1m_outs_np = np.stack(t1m_outs, axis=-1)
            t2m_outs_np = np.stack(t2m_outs, axis=-1)
            pdm_outs_np = np.stack(pdm_outs, axis=-1)
            save_nifti(t1m_outs_np, output_dir /f't1m_{idx}.nii.gz', test_data['t1m_meta'])
            save_nifti(t2m_outs_np, output_dir /f't2m_{idx}.nii.gz', test_data['t2m_meta'])
            save_nifti(pdm_outs_np, output_dir /f'pdm_{idx}.nii.gz', test_data['pdm_meta'])    
            case_ssims_pdm.append(np.mean(ssims_pdm))
            case_ssims_t1m.append(np.mean(ssims_t1m))
            case_ssims_t2m.append(np.mean(ssims_t2m))
            case_psnrs_pdm.append(np.mean(psnrs_pdm))
            case_psnrs_t1m.append(np.mean(psnrs_t1m))
            case_psnrs_t2m.append(np.mean(psnrs_t2m))
        metric_pdm = np.mean(case_ssims_pdm)
        metric_t1m = np.mean(case_ssims_t1m)
        metric_t2m = np.mean(case_ssims_t2m)
        mean_case_psnr_pdm = np.mean(case_psnrs_pdm)
        mean_case_psnr_t1m = np.mean(case_psnrs_t1m)
        mean_case_psnr_t2m = np.mean(case_psnrs_t2m)
        print(f'pdmap Test Mean SSIM: {metric_pdm:.4f}')
        print(f'pdmap Test Mean PSNR: {mean_case_psnr_pdm}')
        print(f't1map Test Mean SSIM: {metric_t1m:.4f}')
        print(f't1map Test Mean PSNR: {mean_case_psnr_t1m}')
        print(f't2map Test Mean SSIM: {metric_t2m:.4f}')
        print(f't2map Test Mean PSNR: {mean_case_psnr_t2m}')
        # Save slice metrics to CSV file
        csv_file_path = output_dir / 'slice_metrics.csv'
        with open(csv_file_path, mode='w', newline='') as csv_file:
            fieldnames = ['Case', 'Slice', 'SSIM_PDM', 'PSNR_PDM', 'SSIM_T1M', 'PSNR_T1M', 'SSIM_T2M', 'PSNR_T2M']
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for metric in slice_metrics:
                writer.writerow(metric)
        # Save case metrics to CSV file
        case_metrics_file_path = output_dir / 'case_metrics.csv'
        with open(case_metrics_file_path, mode='w', newline='') as case_metrics_file:
            case_writer = csv.writer(case_metrics_file)
            case_writer.writerow(['Case', 'Mean_SSIM_PDM', 'Mean_PSNR_PDM', 'Mean_SSIM_T1M', 'Mean_PSNR_T1M', 'Mean_SSIM_T2M', 'Mean_PSNR_T2M'])
            for i in range(len(case_ssims_pdm)):
                case_writer.writerow([i, case_ssims_pdm[i], case_psnrs_pdm[i], case_ssims_t1m[i], case_psnrs_t1m[i], case_ssims_t2m[i], case_psnrs_t2m[i]])
        return metric_pdm
def test_noGT(args, model, device, test_loader, exp_suffix, network):
    '''
    无金标准版
    '''
    model.eval()  # Set model to evaluation mode
    # exp_name = (f'te_{args.te}_tr_{args.tr}') #
    exp_name = (f'{exp_suffix}real')
    parent_dir = Path('/homes/ljchen/Data1/test_result')
    output_dir = parent_dir / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(output_dir)
    with torch.no_grad():
        step_ = 0
        for idx, test_data in enumerate(test_loader):
            input_t1w, input_t2w, input_t2flair = test_data['t1w'], test_data['t2w'], test_data['t2flair'],
            # te, tr, ir = test_data["te_t1w"], test_data['tr_t1w'], test_data['ir_t1w']
            # te_t2w, tr_t2w = test_data["te_t2w"], test_data['tr_t2w']
            # te_t2flair, tr_t2flair, ir_t2flair = test_data["te_t2flair"], test_data['tr_t2flair'], test_data['ir_t2flair']
            # te = torch.tensor(te, dtype=torch.float32)
            # tr = torch.tensor(tr, dtype=torch.float32)
            # ir = torch.tensor(ir, dtype=torch.float32)
            # te_t2w = torch.tensor(te_t2w, dtype=torch.float32)
            # tr_t2w = torch.tensor(tr_t2w, dtype=torch.float32)
            # te_t2flair = torch.tensor(te_t2flair, dtype=torch.float32)
            # tr_t2flair = torch.tensor(tr_t2flair, dtype=torch.float32)
            # ir_t2flair = torch.tensor(ir_t2flair, dtype=torch.float32)
            # # te = torch.tensor([41], dtype=torch.float32)
           
            mask = (input_t1w > 0).float() if args.use_mask else None
            t1m_outs = []
            t2m_outs = []
            pdm_outs = []
            meta_keys = ['t1wori_meta']
            for key in meta_keys:
                meta = test_data[key]
                affine = meta['affine']
                if affine.dim() == 3:
                    affine = affine.squeeze(0)
                meta['affine'] = affine
            t1m_outs = []
            t2m_outs = []
            pdm_outs = []
            for i in range(input_t1w.shape[-1]):
                step_ += 1
                inp_t1w = input_t1w[..., i]
                inp_t2w = input_t2w[..., i]     
                inp_t2flair = input_t2flair[..., i]
                msk = mask[..., i] 
                with torch.cuda.amp.autocast(enabled=args.amp):
                    if network == 'noparmv2':
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device))
                    else:
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device),
                                    te.to(device), tr.to(device), ir.to(device),
                                    te_t2w.to(device), tr_t2w.to(device),
                                    te_t2flair.to(device), tr_t2flair.to(device), ir_t2flair.to(device))
                    t1m = torch.relu(t1m)
                    t2m = torch.relu(t2m)
                    pdm = torch.relu(pdm)
                pdm[msk == 0] = 0
                t1m[msk == 0] = 0
                t2m[msk == 0] = 0
                t1m_outs.append(t1m.cpu().numpy().squeeze())
                t2m_outs.append(t2m.cpu().numpy().squeeze())
                pdm_outs.append(pdm.cpu().numpy().squeeze())
                plot_2d_or_3d_image(pdm, step=step_, writer=writer, tag="test/Predict_pdm")
                plot_2d_or_3d_image(t1m, step=step_, writer=writer, tag="test/Predict_t1m")
                plot_2d_or_3d_image(t2m, step=step_, writer=writer, tag="test/Predict_t2m")
                plot_2d_or_3d_image(inp_t1w, step=step_, writer=writer, tag="test/T1W")
                plot_2d_or_3d_image(inp_t2w, step=step_, writer=writer, tag="test/T2W")
                plot_2d_or_3d_image(inp_t2flair, step=step_, writer=writer, tag="test/T2FLAIR")
            t1m_outs_np = np.stack(t1m_outs, axis=-1)
            t2m_outs_np = np.stack(t2m_outs, axis=-1)
            pdm_outs_np = np.stack(pdm_outs, axis=-1)
            save_nifti(t1m_outs_np, output_dir /f't1m_{idx}.nii.gz', test_data['t1wori_meta'])
            save_nifti(t2m_outs_np, output_dir /f't2m_{idx}.nii.gz', test_data['t1wori_meta'])
            save_nifti(pdm_outs_np, output_dir /f'pdm_{idx}.nii.gz', test_data['t1wori_meta']) 

def test_noGT_check(args, test_loader, exp_suffix):
    '''
    定量图根据公式得到的加权图
    '''
 # Set model to evaluation mode
    # exp_name = (f'te_{args.te}_tr_{args.tr}') #
    exp_name = (f'{exp_suffix}real')
    parent_dir = Path('/homes/ljchen/Data1/test_result')
    output_dir = parent_dir / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(output_dir)
    with torch.no_grad():
        step_ = 0
        for idx, test_data in enumerate(test_loader):
            input_t1w, input_t2w, input_t2flair = test_data['t1w'], test_data['t2w'], test_data['t2flair'],
            
            # ir_t2flair = torch.tensor(ir_t2flair.clone().detach(), dtype=torch.float32)
            mask = (input_t1w > 0).float() if args.use_mask else None
            t1m_outs = []
            t2m_outs = []
            pdm_outs = []
            # meta_keys = ['t1wori_meta']
            # for key in meta_keys:
            #     meta = test_data[key]
            #     affine = meta['affine']
            #     if affine.dim() == 3:
            #         affine = affine.squeeze(0)
            #     meta['affine'] = affine
            t1m_outs = []
            t2m_outs = []
            pdm_outs = []
            for i in range(input_t1w.shape[-1]):
                step_ += 1
                inp_t1w = input_t1w[..., i]
                inp_t2w = input_t2w[..., i]     
                inp_t2flair = input_t2flair[..., i]

                t1m_outs.append(input_t1w.cpu().numpy().squeeze())
                t2m_outs.append(input_t2w.cpu().numpy().squeeze())
                pdm_outs.append(input_t2flair.cpu().numpy().squeeze())
                plot_2d_or_3d_image(inp_t1w, step=step_, writer=writer, tag="test/T1W")
                plot_2d_or_3d_image(inp_t2w, step=step_, writer=writer, tag="test/T2W")
                plot_2d_or_3d_image(inp_t2flair, step=step_, writer=writer, tag="test/T2FLAIR")
            t1m_outs_np = np.stack(t1m_outs, axis=-1)
            t2m_outs_np = np.stack(t2m_outs, axis=-1)
            pdm_outs_np = np.stack(pdm_outs, axis=-1)
            save_nifti_temp(t1m_outs_np, output_dir /f't1flair_{idx}.nii.gz', test_data['t1m_meta'])
            save_nifti_temp(t2m_outs_np, output_dir /f't2w_{idx}.nii.gz', test_data['t1m_meta'])
            save_nifti_temp(pdm_outs_np, output_dir /f't2flair_{idx}.nii.gz', test_data['t1m_meta'])     
def test_model_test_tse(args, model, device, test_loader, exp_suffix, network):
    '''
    T1FLAIR 多了个参数ir——针对hlliu师兄的数据
    多输入多输出测试，加载元数据得到生成图像的.nii.gz文件[保留原始信息] 以及 金标准的.nii.
    不归一化；
    '''
    model.eval()  # Set model to evaluation mode
    # exp_name = (f'te_{args.te}_tr_{args.tr}') #
    exp_name = (f'{exp_suffix}test')
    parent_dir = Path('/homes/ljchen/Data1/test_result')
    output_dir = parent_dir / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(output_dir)
    with torch.no_grad():
        case_ssims_pdm = []
        case_ssims_t1m = []
        case_ssims_t2m = []
        case_psnrs_pdm = []
        case_psnrs_t1m = []
        case_psnrs_t2m = []
        slice_metrics = []
        step_ = 0
        for idx, test_data in enumerate(test_loader):
            input_t1w, input_t2w, input_t2flair, target_t1map, target_t2map, target_pdmap = test_data['t1w'], test_data['t2w'], test_data['t2flair'], test_data["t1m"], test_data["t2m"], test_data["pdm"]
            te, tr, ir = test_data["te_t1w"], test_data['tr_t1w']
            te_t2w, tr_t2w = test_data["te_t2w"], test_data['tr_t2w']
            te_t2flair, tr_t2flair, ir_t2flair = test_data["te_t2flair"], test_data['tr_t2flair'], test_data['ir_t2flair']
            te = torch.tensor(te.clone().detach(), dtype=torch.float32)
            tr = torch.tensor(tr.clone().detach(), dtype=torch.float32)
            te_t2w = torch.tensor(te_t2w.clone().detach(), dtype=torch.float32)
            tr_t2w = torch.tensor(tr_t2w.clone().detach(), dtype=torch.float32)
            te_t2flair = torch.tensor(te_t2flair.clone().detach(), dtype=torch.float32)
            tr_t2flair = torch.tensor(tr_t2flair.clone().detach(), dtype=torch.float32)
            ir_t2flair = torch.tensor(ir_t2flair.clone().detach(), dtype=torch.float32)
            # input, target = test_data["t1w"], test_data["t1m"]
            # te1, tr1 = test_data["te"], test_data['tr']
            # te = torch.tensor(te1.clone().detach(), dtype=torch.float32)
            # tr = torch.tensor(tr1.clone().detach(), dtype=torch.float32)   #单输入单输出
            mask = (target_t1map > 0).float() if args.use_mask else None
            ssims_pdm = []
            ssims_t1m = []
            ssims_t2m = []
            psnrs_pdm = []
            psnrs_t1m = []
            psnrs_t2m = []
            meta_keys = ['t1m_meta', 't2m_meta', 'pdm_meta']
            for key in meta_keys:
                meta = test_data[key]
                affine = meta['affine']
                if affine.dim() == 3:
                    affine = affine.squeeze(0)
                meta['affine'] = affine
            # t1m_meta_ = test_data['t1m'].meta
            t1m_outs = []
            t2m_outs = []
            pdm_outs = []
            for i in range(input_t1w.shape[-1]):
                step_ += 1
                inp_t1w = input_t1w[..., i]
                inp_t2w = input_t2w[..., i]     
                inp_t2flair = input_t2flair[..., i]
                tar_t1m = target_t1map[..., i]
                tar_t2m = target_t2map[..., i]
                tar_pdm = target_pdmap[..., i]
                msk = mask[..., i]
                with torch.cuda.amp.autocast(enabled=args.amp):
                    if network == 'noparmv2':
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device))
                    else:
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device),
                                    te.to(device), tr.to(device),
                                    te_t2w.to(device), tr_t2w.to(device),
                                    te_t2flair.to(device), tr_t2flair.to(device), ir_t2flair.to(device))
                t1m = torch.relu(t1m)
                t2m = torch.relu(t2m)
                pdm = torch.relu(pdm)
                t1m_outs.append(t1m.cpu().numpy().squeeze())
                t2m_outs.append(t2m.cpu().numpy().squeeze())
                pdm_outs.append(pdm.cpu().numpy().squeeze())
                if np.any(tar_t1m):
                    #计算t1m指标
                    tar_t1m[msk == 0] = 0
                    t1m[msk == 0] = 0
                    tar_t1m_np = tar_t1m.cpu().numpy().squeeze(0)
                    t1m_np = t1m.data.cpu().numpy().squeeze(0)
                    min_val_t1m = min(tar_t1m_np.min(), t1m_np.min())
                    max_val_t1m = max(tar_t1m_np.max(), t1m_np.max())
                    tar_t1m_np_normalized = normalize_to_range(tar_t1m_np, min_val_t1m, max_val_t1m)
                    t1m_np_normalized = normalize_to_range(t1m_np, min_val_t1m, max_val_t1m)
                    ssim_t1m = skimage_ssim(tar_t1m_np_normalized, t1m_np_normalized)
                    psnr_t1m = psnr(tar_t1m_np_normalized, t1m_np_normalized)
                    ssims_t1m.append(ssim_t1m)
                    psnrs_t1m.append(psnr_t1m)
                    #计算t2m指标
                    tar_t2m[msk == 0] = 0
                    t2m[msk == 0] = 0
                    tar_t2m_np = tar_t2m.cpu().numpy().squeeze(0)
                    t2m_np = t2m.data.cpu().numpy().squeeze(0)
                    min_val_t2m = min(tar_t2m_np.min(), t2m_np.min())
                    max_val_t2m = max(tar_t2m_np.max(), t2m_np.max())
                    tar_t2m_np_normalized = normalize_to_range(tar_t2m_np, min_val_t2m, max_val_t2m)
                    t2m_np_normalized = normalize_to_range(t2m_np, min_val_t2m, max_val_t2m)
                    ssim_t2m = skimage_ssim(tar_t2m_np_normalized, t2m_np_normalized)
                    psnr_t2m = psnr(tar_t2m_np_normalized, t2m_np_normalized)
                    ssims_t2m.append(ssim_t2m)
                    psnrs_t2m.append(psnr_t2m)
                    #计算pdm指标
                    tar_pdm[msk == 0] = 0
                    pdm[msk == 0] = 0
                    tar_pdm_np = tar_pdm.cpu().numpy().squeeze(0)
                    pdm_np = pdm.data.cpu().numpy().squeeze(0)
                    min_val_pdm = min(tar_pdm_np.min(), pdm_np.min())
                    max_val_pdm = max(tar_pdm_np.max(), pdm_np.max())
                    tar_pdm_np_normalized = normalize_to_range(tar_pdm_np, min_val_pdm, max_val_pdm)
                    pdm_np_normalized = normalize_to_range(pdm_np, min_val_pdm, max_val_pdm)
                    ssim_pdm = skimage_ssim(tar_pdm_np_normalized, pdm_np_normalized)
                    psnr_pdm = psnr(tar_pdm_np_normalized, pdm_np_normalized)
                    ssims_pdm.append(ssim_pdm)
                    psnrs_pdm.append(psnr_pdm)
                    slice_metrics.append({
                        'Case': idx,
                        'Slice': i,
                        'SSIM_PDM': ssim_pdm,
                        'PSNR_PDM': psnr_pdm,
                        'SSIM_T1M': ssim_t1m,
                        'PSNR_T1M': psnr_t1m,
                        'SSIM_T2M': ssim_t2m,
                        'PSNR_T2M': psnr_t2m
                    })
                    plot_2d_or_3d_image(tar_pdm, step=step_, writer=writer, tag="test/pdmap")
                    plot_2d_or_3d_image(tar_t1m, step=step_, writer=writer, tag="test/t1map")
                    plot_2d_or_3d_image(tar_t2m, step=step_, writer=writer, tag="test/t2map")
                    plot_2d_or_3d_image(pdm, step=step_, writer=writer, tag="test/Predict_pdm")
                    plot_2d_or_3d_image(t1m, step=step_, writer=writer, tag="test/Predict_t1m")
                    plot_2d_or_3d_image(t2m, step=step_, writer=writer, tag="test/Predict_t2m")
                    plot_2d_or_3d_image(torch.abs(tar_pdm-pdm), step=step_, writer=writer, tag="test/Diff_pdm")
                    plot_2d_or_3d_image(torch.abs(tar_t1m-t1m), step=step_, writer=writer, tag="test/Diff_t1m")
                    plot_2d_or_3d_image(torch.abs(tar_t2m-t2m), step=step_, writer=writer, tag="test/Diff_t2m")
                    plot_2d_or_3d_image(inp_t1w, step=step_, writer=writer, tag="test/T1W")
                    plot_2d_or_3d_image(inp_t2w, step=step_, writer=writer, tag="test/T2W")
                    plot_2d_or_3d_image(inp_t2flair, step=step_, writer=writer, tag="test/T2FLAIR") 
            t1m_outs_np = np.stack(t1m_outs, axis=-1)
            t2m_outs_np = np.stack(t2m_outs, axis=-1)
            pdm_outs_np = np.stack(pdm_outs, axis=-1) 
            save_nifti(t1m_outs_np, output_dir /f't1m_{idx}.nii.gz', test_data['t1m_meta'])
            save_nifti(t2m_outs_np, output_dir /f't2m_{idx}.nii.gz', test_data['t2m_meta'])
            save_nifti(pdm_outs_np, output_dir /f'pdm_{idx}.nii.gz', test_data['pdm_meta'])
            case_ssims_pdm.append(np.mean(ssims_pdm))
            case_ssims_t1m.append(np.mean(ssims_t1m))
            case_ssims_t2m.append(np.mean(ssims_t2m))
            case_psnrs_pdm.append(np.mean(psnrs_pdm))
            case_psnrs_t1m.append(np.mean(psnrs_t1m))
            case_psnrs_t2m.append(np.mean(psnrs_t2m))
        metric_pdm = np.mean(case_ssims_pdm)
        metric_t1m = np.mean(case_ssims_t1m)
        metric_t2m = np.mean(case_ssims_t2m)
        mean_case_psnr_pdm = np.mean(case_psnrs_pdm)
        mean_case_psnr_t1m = np.mean(case_psnrs_t1m)
        mean_case_psnr_t2m = np.mean(case_psnrs_t2m)
        print(f'pdmap Test Mean SSIM: {metric_pdm:.4f}')
        print(f'pdmap Test Mean PSNR: {mean_case_psnr_pdm}')
        print(f't1map Test Mean SSIM: {metric_t1m:.4f}')
        print(f't1map Test Mean PSNR: {mean_case_psnr_t1m}')
        print(f't2map Test Mean SSIM: {metric_t2m:.4f}')
        print(f't2map Test Mean PSNR: {mean_case_psnr_t2m}')
        # Save slice metrics to CSV file
        csv_file_path = output_dir / 'slice_metrics.csv'
        with open(csv_file_path, mode='w', newline='') as csv_file:
            fieldnames = ['Case', 'Slice', 'SSIM_PDM', 'PSNR_PDM', 'SSIM_T1M', 'PSNR_T1M', 'SSIM_T2M', 'PSNR_T2M']
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for metric in slice_metrics:
                writer.writerow(metric)
        # Save case metrics to CSV file
        case_metrics_file_path = output_dir / 'case_metrics.csv'
        with open(case_metrics_file_path, mode='w', newline='') as case_metrics_file:
            case_writer = csv.writer(case_metrics_file)
            case_writer.writerow(['Case', 'Mean_SSIM_PDM', 'Mean_PSNR_PDM', 'Mean_SSIM_T1M', 'Mean_PSNR_T1M', 'Mean_SSIM_T2M', 'Mean_PSNR_T2M'])
            for i in range(len(case_ssims_pdm)):
                case_writer.writerow([i, case_ssims_pdm[i], case_psnrs_pdm[i], case_ssims_t1m[i], case_psnrs_t1m[i], case_ssims_t2m[i], case_psnrs_t2m[i]])
        return metric_pdm
def calculate_mean_std(metric_list):
    mean_val = np.mean(metric_list)
    std_val = np.std(metric_list)
    return round(mean_val, 4), round(std_val, 4)

def test_model_test(args, model, device, test_loader, exp_suffix, network):
    '''
    内部测试集
    多输入多输出测试，加载元数据得到生成图像的.nii.gz文件[保留原始信息] 以及 金标准的.nii.
    不归一化；
    '''
    model.eval()  # Set model to evaluation mode
    # exp_name = (f'te_{args.te}_tr_{args.tr}') #
    exp_name = (f'{exp_suffix}test')
    parent_dir = Path('/homes/ljchen/Data1/test_result')
    output_dir = parent_dir / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(output_dir)
    with torch.no_grad():
        case_ssims_pdm = []
        case_ssims_t1m = []
        case_ssims_t2m = []
        case_psnrs_pdm = []
        case_psnrs_t1m = []
        case_psnrs_t2m = []
        slice_metrics = []
        step_ = 0
        for idx, test_data in enumerate(test_loader):
            input_t1w, input_t2w, input_t2flair, target_t1map, target_t2map, target_pdmap = test_data['t1w'], test_data['t2w'], test_data['t2flair'], test_data["t1m"], test_data["t2m"], test_data["pdm"]
            te, tr = test_data["te_t1w"], test_data['tr_t1w']
            te_t2w, tr_t2w = test_data["te_t2w"], test_data['tr_t2w']
            te_t2flair, tr_t2flair, ir_t2flair = test_data["te_t2flair"], test_data['tr_t2flair'], test_data['ir_t2flair']
            te = torch.tensor(te.clone().detach(), dtype=torch.float32)
            tr = torch.tensor(tr.clone().detach(), dtype=torch.float32)
            te_t2w = torch.tensor(te_t2w.clone().detach(), dtype=torch.float32)
            tr_t2w = torch.tensor(tr_t2w.clone().detach(), dtype=torch.float32)
            te_t2flair = torch.tensor(te_t2flair.clone().detach(), dtype=torch.float32)
            tr_t2flair = torch.tensor(tr_t2flair.clone().detach(), dtype=torch.float32)
            ir_t2flair = torch.tensor(ir_t2flair.clone().detach(), dtype=torch.float32)
            mask = (target_t1map > 0).float() if args.use_mask else None
            ssims_pdm = []
            ssims_t1m = []
            ssims_t2m = []
            psnrs_pdm = []
            psnrs_t1m = []
            psnrs_t2m = []
            meta_keys = ['t1m_meta']
            for key in meta_keys:
                meta = test_data[key]
                affine = meta['affine']
                if affine.dim() == 3:
                    affine = affine.squeeze(0)
                meta['affine'] = affine
            # t1m_meta_ = test_data['t1m'].meta
            t1m_outs = []
            t2m_outs = []
            pdm_outs = []
            nse_t1m_outs, nse_t2m_outs, nse_pdm_outs = [], [], []
            for i in range(input_t1w.shape[-1]):
                step_ += 1
                inp_t1w = input_t1w[..., i]
                inp_t2w = input_t2w[..., i]     
                inp_t2flair = input_t2flair[..., i]
                tar_t1m = target_t1map[..., i]
                tar_t2m = target_t2map[..., i]
                tar_pdm = target_pdmap[..., i]
                msk = mask[..., i]
                with torch.cuda.amp.autocast(enabled=args.amp):
                    if network == 'noparmv2':
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device))
                    else:
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device),
                                    te.to(device), tr.to(device),
                                    te_t2w.to(device), tr_t2w.to(device),
                                    te_t2flair.to(device), tr_t2flair.to(device), ir_t2flair.to(device))
                t1m = torch.relu(t1m)
                t2m = torch.relu(t2m)
                pdm = torch.relu(pdm)
                # NSE Calculation
                nse_t1m = torch.square(tar_t1m - t1m) / (torch.max(tar_t1m) ** 2)
                nse_t2m = torch.square(tar_t2m - t2m) / (torch.max(tar_t2m) ** 2)
                nse_pdm = torch.square(tar_pdm - pdm) / (torch.max(tar_pdm) ** 2)
                t1m_outs.append(t1m.cpu().numpy().squeeze())
                t2m_outs.append(t2m.cpu().numpy().squeeze())
                pdm_outs.append(pdm.cpu().numpy().squeeze())
                nse_t1m_outs.append(nse_t1m.cpu().numpy().squeeze())
                nse_t2m_outs.append(nse_t2m.cpu().numpy().squeeze())
                nse_pdm_outs.append(nse_pdm.cpu().numpy().squeeze())
                if np.any(tar_t1m):
                    #计算t1m指标
                    tar_t1m[msk == 0] = 0
                    t1m[msk == 0] = 0
                    tar_t1m_np = tar_t1m.cpu().numpy().squeeze(0)
                    t1m_np = t1m.data.cpu().numpy().squeeze(0)
                    min_val_t1m = min(tar_t1m_np.min(), t1m_np.min())
                    max_val_t1m = max(tar_t1m_np.max(), t1m_np.max())
                    tar_t1m_np_normalized = normalize_to_range(tar_t1m_np, min_val_t1m, max_val_t1m)
                    t1m_np_normalized = normalize_to_range(t1m_np, min_val_t1m, max_val_t1m)
                    ssim_t1m = skimage_ssim(tar_t1m_np_normalized, t1m_np_normalized)
                    psnr_t1m = psnr(tar_t1m_np_normalized, t1m_np_normalized)
                    ssims_t1m.append(ssim_t1m)
                    psnrs_t1m.append(psnr_t1m)
                    #计算t2m指标
                    tar_t2m[msk == 0] = 0
                    t2m[msk == 0] = 0
                    tar_t2m_np = tar_t2m.cpu().numpy().squeeze(0)
                    t2m_np = t2m.data.cpu().numpy().squeeze(0)
                    min_val_t2m = min(tar_t2m_np.min(), t2m_np.min())
                    max_val_t2m = max(tar_t2m_np.max(), t2m_np.max())
                    tar_t2m_np_normalized = normalize_to_range(tar_t2m_np, min_val_t2m, max_val_t2m)
                    t2m_np_normalized = normalize_to_range(t2m_np, min_val_t2m, max_val_t2m)
                    ssim_t2m = skimage_ssim(tar_t2m_np_normalized, t2m_np_normalized)
                    psnr_t2m = psnr(tar_t2m_np_normalized, t2m_np_normalized)
                    ssims_t2m.append(ssim_t2m)
                    psnrs_t2m.append(psnr_t2m)
                    #计算pdm指标
                    tar_pdm[msk == 0] = 0
                    pdm[msk == 0] = 0
                    tar_pdm_np = tar_pdm.cpu().numpy().squeeze(0)
                    pdm_np = pdm.data.cpu().numpy().squeeze(0)
                    min_val_pdm = min(tar_pdm_np.min(), pdm_np.min())
                    max_val_pdm = max(tar_pdm_np.max(), pdm_np.max())
                    tar_pdm_np_normalized = normalize_to_range(tar_pdm_np, min_val_pdm, max_val_pdm)
                    pdm_np_normalized = normalize_to_range(pdm_np, min_val_pdm, max_val_pdm)
                    ssim_pdm = skimage_ssim(tar_pdm_np_normalized, pdm_np_normalized)
                    psnr_pdm = psnr(tar_pdm_np_normalized, pdm_np_normalized)
                    ssims_pdm.append(ssim_pdm)
                    psnrs_pdm.append(psnr_pdm)
                    slice_metrics.append({
                        'Case': idx,
                        'Slice': i,
                        'SSIM_PDM': ssim_pdm,
                        'PSNR_PDM': psnr_pdm,
                        'SSIM_T1M': ssim_t1m,
                        'PSNR_T1M': psnr_t1m,
                        'SSIM_T2M': ssim_t2m,
                        'PSNR_T2M': psnr_t2m
                    })

                    plot_2d_or_3d_image(tar_pdm, step=step_, writer=writer, tag="test/pdmap")
                    plot_2d_or_3d_image(tar_t1m, step=step_, writer=writer, tag="test/t1map")
                    plot_2d_or_3d_image(tar_t2m, step=step_, writer=writer, tag="test/t2map")
                    plot_2d_or_3d_image(pdm, step=step_, writer=writer, tag="test/Predict_pdm")
                    plot_2d_or_3d_image(t1m, step=step_, writer=writer, tag="test/Predict_t1m")
                    plot_2d_or_3d_image(t2m, step=step_, writer=writer, tag="test/Predict_t2m")
                    plot_2d_or_3d_image(torch.abs(tar_pdm-pdm), step=step_, writer=writer, tag="test/Diff_pdm")
                    plot_2d_or_3d_image(torch.abs(tar_t1m-t1m), step=step_, writer=writer, tag="test/Diff_t1m")
                    plot_2d_or_3d_image(torch.abs(tar_t2m-t2m), step=step_, writer=writer, tag="test/Diff_t2m")
                    plot_2d_or_3d_image(inp_t1w, step=step_, writer=writer, tag="test/T1W")
                    plot_2d_or_3d_image(inp_t2w, step=step_, writer=writer, tag="test/T2W")
                    plot_2d_or_3d_image(inp_t2flair, step=step_, writer=writer, tag="test/T2FLAIR") 
            t1m_outs_np = np.stack(t1m_outs, axis=-1)
            t2m_outs_np = np.stack(t2m_outs, axis=-1)
            pdm_outs_np = np.stack(pdm_outs, axis=-1) 
            nse_t1m_np = np.stack(nse_t1m_outs, axis=-1)
            nse_t2m_np = np.stack(nse_t2m_outs, axis=-1)
            nse_pdm_np = np.stack(nse_pdm_outs, axis=-1)
            save_nifti(t1m_outs_np, output_dir /f't1m_{idx}.nii.gz', test_data['t1m_meta'])
            save_nifti(t2m_outs_np, output_dir /f't2m_{idx}.nii.gz', test_data['t1m_meta'])
            save_nifti(pdm_outs_np, output_dir /f'pdm_{idx}.nii.gz', test_data['t1m_meta'])
            save_nifti(nse_t1m_np, output_dir / f'nse_t1m_{idx}.nii.gz', test_data['t1m_meta'])
            save_nifti(nse_t2m_np, output_dir / f'nse_t2m_{idx}.nii.gz', test_data['t2m_meta'])
            save_nifti(nse_pdm_np, output_dir / f'nse_pdm_{idx}.nii.gz', test_data['pdm_meta'])

            case_ssims_pdm.append(np.mean(ssims_pdm))
            case_ssims_t1m.append(np.mean(ssims_t1m))
            case_ssims_t2m.append(np.mean(ssims_t2m))
            case_psnrs_pdm.append(np.mean(psnrs_pdm))
            case_psnrs_t1m.append(np.mean(psnrs_t1m))
            case_psnrs_t2m.append(np.mean(psnrs_t2m))
        metric_pdm = np.mean(case_ssims_pdm)
        metric_t1m = np.mean(case_ssims_t1m)
        metric_t2m = np.mean(case_ssims_t2m)
        mean_case_psnr_pdm = np.mean(case_psnrs_pdm)
        mean_case_psnr_t1m = np.mean(case_psnrs_t1m)
        mean_case_psnr_t2m = np.mean(case_psnrs_t2m)
        print(f'pdmap Test Mean SSIM: {metric_pdm:.4f}')
        print(f'pdmap Test Mean PSNR: {mean_case_psnr_pdm}')
        print(f't1map Test Mean SSIM: {metric_t1m:.4f}')
        print(f't1map Test Mean PSNR: {mean_case_psnr_t1m}')
        print(f't2map Test Mean SSIM: {metric_t2m:.4f}')
        print(f't2map Test Mean PSNR: {mean_case_psnr_t2m}')
        # Save slice metrics to CSV file
        csv_file_path = output_dir / 'slice_metrics.csv'
        with open(csv_file_path, mode='w', newline='') as csv_file:
            fieldnames = ['Case', 'Slice', 'SSIM_PDM', 'PSNR_PDM', 'SSIM_T1M', 'PSNR_T1M', 'SSIM_T2M', 'PSNR_T2M']
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for metric in slice_metrics:
                writer.writerow(metric)
        # Save case metrics to CSV file
        case_metrics_file_path = output_dir / 'case_metrics.csv'
        with open(case_metrics_file_path, mode='w', newline='') as case_metrics_file:
            case_writer = csv.writer(case_metrics_file)
            case_writer.writerow(['Case', 'Mean_SSIM_PDM', 'Mean_PSNR_PDM', 'Mean_SSIM_T1M', 'Mean_PSNR_T1M', 'Mean_SSIM_T2M', 'Mean_PSNR_T2M'])
            for i in range(len(case_ssims_pdm)):
                case_writer.writerow([i, case_ssims_pdm[i], case_psnrs_pdm[i], case_ssims_t1m[i], case_psnrs_t1m[i], case_ssims_t2m[i], case_psnrs_t2m[i]])
        y_ = {
            "ssims_pdm": calculate_mean_std(case_ssims_pdm),
            "ssims_t1m": calculate_mean_std(case_ssims_t1m),
            "ssims_t2m": calculate_mean_std(case_ssims_t2m),
            "psnrs_pdm": calculate_mean_std(case_psnrs_pdm),
            "psnrs_t1m": calculate_mean_std(case_psnrs_t1m),
            "psnrs_t2m": calculate_mean_std(case_psnrs_t2m)
        } 
        print(y_)
        return {
            "ssims_pdm": case_ssims_pdm,
            "ssims_t1m": case_ssims_t1m,
            "ssims_t2m": case_ssims_t2m,
            "psnrs_pdm": case_psnrs_pdm,
            "psnrs_t1m": case_psnrs_t1m,
            "psnrs_t2m":case_psnrs_t2m
        } 
def test_model_test_renji(args, model, device, test_loader, exp_suffix, network):
    '''
    用于保存外部数据，最终保存的数据会重采样到最终数据
    '''
    model.eval()  # Set model to evaluation mode
    # exp_name = (f'te_{args.te}_tr_{args.tr}') #
    exp_name = (f'{exp_suffix}test')
    parent_dir = Path('/homes/ljchen/Data1/test_result')
    output_dir = parent_dir / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(output_dir)
    with torch.no_grad():
        case_ssims_pdm = []
        case_ssims_t1m = []
        case_ssims_t2m = []
        case_psnrs_pdm = []
        case_psnrs_t1m = []
        case_psnrs_t2m = []
        slice_metrics = []
        step_ = 0
        for idx, test_data in enumerate(test_loader):
            input_t1w, input_t2w, input_t2flair, target_t1map, target_t2map, target_pdmap = test_data['t1w'], test_data['t2w'], test_data['t2flair'], test_data["t1m"], test_data["t2m"], test_data["pdm"]
            te, tr = test_data["te_t1w"], test_data['tr_t1w']
            te_t2w, tr_t2w = test_data["te_t2w"], test_data['tr_t2w']
            te_t2flair, tr_t2flair, ir_t2flair = test_data["te_t2flair"], test_data['tr_t2flair'], test_data['ir_t2flair']
            te = torch.tensor(te.clone().detach(), dtype=torch.float32)
            tr = torch.tensor(tr.clone().detach(), dtype=torch.float32)
            te_t2w = torch.tensor(te_t2w.clone().detach(), dtype=torch.float32)
            tr_t2w = torch.tensor(tr_t2w.clone().detach(), dtype=torch.float32)
            te_t2flair = torch.tensor(te_t2flair.clone().detach(), dtype=torch.float32)
            tr_t2flair = torch.tensor(tr_t2flair.clone().detach(), dtype=torch.float32)
            ir_t2flair = torch.tensor(ir_t2flair.clone().detach(), dtype=torch.float32)
            mask = (target_t1map > 0).float() if args.use_mask else None
            ssims_pdm = []
            ssims_t1m = []
            ssims_t2m = []
            psnrs_pdm = []
            psnrs_t1m = []
            psnrs_t2m = []
            
            affine = test_data["t1m_ori"].meta.get("affine", None)  # 获取 affine，如果不存在返回 None
            if affine is not None:
                if affine.dim() == 3:  # 如果是 3D，降维
                    affine = affine.squeeze(0)
                test_data["t1m_ori"].meta["affine"] = affine
            # t1m_meta_ = test_data['t1m'].meta
            t1m_outs = []
            t2m_outs = []
            pdm_outs = []
            # nse_t1m_outs, nse_t2m_outs, nse_pdm_outs = [], [], []
            for i in range(input_t1w.shape[-1]):
                step_ += 1
                inp_t1w = input_t1w[..., i]
                inp_t2w = input_t2w[..., i]     
                inp_t2flair = input_t2flair[..., i]
                tar_t1m = target_t1map[..., i]
                tar_t2m = target_t2map[..., i]
                tar_pdm = target_pdmap[..., i]
                msk = mask[..., i]
                with torch.cuda.amp.autocast(enabled=args.amp):
                    if network == 'noparmv2':
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device))
                    else:
                        t1m, t2m, pdm = model(inp_t1w.to(device), inp_t2w.to(device), inp_t2flair.to(device),
                                    te.to(device), tr.to(device),
                                    te_t2w.to(device), tr_t2w.to(device),
                                    te_t2flair.to(device), tr_t2flair.to(device), ir_t2flair.to(device))
                t1m = torch.relu(t1m)
                t2m = torch.relu(t2m)
                pdm = torch.relu(pdm)
                # NSE Calculation
                eps = 1e-8
                # nse_t1m = ((t1m - tar_t1m) ** 2) / (tar_t1m ** 2 + eps)
                # nse_t2m = ((t2m - tar_t2m) ** 2) / (tar_t2m ** 2 + eps)
                # nse_pdm = ((pdm - tar_pdm) ** 2) / (tar_pdm ** 2 + eps)
                t1m_outs.append(t1m.cpu().numpy().squeeze())
                t2m_outs.append(t2m.cpu().numpy().squeeze())
                pdm_outs.append(pdm.cpu().numpy().squeeze())
                # nse_t1m_outs.append(nse_t1m.cpu().numpy().squeeze())
                # nse_t2m_outs.append(nse_t2m.cpu().numpy().squeeze())
                # nse_pdm_outs.append(nse_pdm.cpu().numpy().squeeze())
                if np.any(tar_t1m):
                    #计算t1m指标
                    tar_t1m[msk == 0] = 0
                    t1m[msk == 0] = 0
                    tar_t1m_np = tar_t1m.cpu().numpy().squeeze(0)
                    t1m_np = t1m.data.cpu().numpy().squeeze(0)
                    min_val_t1m = min(tar_t1m_np.min(), t1m_np.min())
                    max_val_t1m = max(tar_t1m_np.max(), t1m_np.max())
                    tar_t1m_np_normalized = normalize_to_range(tar_t1m_np, min_val_t1m, max_val_t1m)
                    t1m_np_normalized = normalize_to_range(t1m_np, min_val_t1m, max_val_t1m)
                    ssim_t1m = skimage_ssim(tar_t1m_np_normalized, t1m_np_normalized)
                    psnr_t1m = psnr(tar_t1m_np_normalized, t1m_np_normalized)
                    ssims_t1m.append(ssim_t1m)
                    psnrs_t1m.append(psnr_t1m)
                    #计算t2m指标
                    tar_t2m[msk == 0] = 0
                    t2m[msk == 0] = 0
                    tar_t2m_np = tar_t2m.cpu().numpy().squeeze(0)
                    t2m_np = t2m.data.cpu().numpy().squeeze(0)
                    min_val_t2m = min(tar_t2m_np.min(), t2m_np.min())
                    max_val_t2m = max(tar_t2m_np.max(), t2m_np.max())
                    tar_t2m_np_normalized = normalize_to_range(tar_t2m_np, min_val_t2m, max_val_t2m)
                    t2m_np_normalized = normalize_to_range(t2m_np, min_val_t2m, max_val_t2m)
                    ssim_t2m = skimage_ssim(tar_t2m_np_normalized, t2m_np_normalized)
                    psnr_t2m = psnr(tar_t2m_np_normalized, t2m_np_normalized)
                    ssims_t2m.append(ssim_t2m)
                    psnrs_t2m.append(psnr_t2m)
                    #计算pdm指标
                    tar_pdm[msk == 0] = 0
                    pdm[msk == 0] = 0
                    tar_pdm_np = tar_pdm.cpu().numpy().squeeze(0)
                    pdm_np = pdm.data.cpu().numpy().squeeze(0)
                    min_val_pdm = min(tar_pdm_np.min(), pdm_np.min())
                    max_val_pdm = max(tar_pdm_np.max(), pdm_np.max())
                    tar_pdm_np_normalized = normalize_to_range(tar_pdm_np, min_val_pdm, max_val_pdm)
                    pdm_np_normalized = normalize_to_range(pdm_np, min_val_pdm, max_val_pdm)
                    ssim_pdm = skimage_ssim(tar_pdm_np_normalized, pdm_np_normalized)
                    psnr_pdm = psnr(tar_pdm_np_normalized, pdm_np_normalized)
                    ssims_pdm.append(ssim_pdm)
                    psnrs_pdm.append(psnr_pdm)
                    slice_metrics.append({
                        'Case': idx,
                        'Slice': i,
                        'SSIM_PDM': ssim_pdm,
                        'PSNR_PDM': psnr_pdm,
                        'SSIM_T1M': ssim_t1m,
                        'PSNR_T1M': psnr_t1m,
                        'SSIM_T2M': ssim_t2m,
                        'PSNR_T2M': psnr_t2m
                    })

                    plot_2d_or_3d_image(tar_pdm, step=step_, writer=writer, tag="test/pdmap")
                    plot_2d_or_3d_image(tar_t1m, step=step_, writer=writer, tag="test/t1map")
                    plot_2d_or_3d_image(tar_t2m, step=step_, writer=writer, tag="test/t2map")
                    plot_2d_or_3d_image(pdm, step=step_, writer=writer, tag="test/Predict_pdm")
                    plot_2d_or_3d_image(t1m, step=step_, writer=writer, tag="test/Predict_t1m")
                    plot_2d_or_3d_image(t2m, step=step_, writer=writer, tag="test/Predict_t2m")
                    plot_2d_or_3d_image(torch.abs(tar_pdm-pdm), step=step_, writer=writer, tag="test/Diff_pdm")
                    plot_2d_or_3d_image(torch.abs(tar_t1m-t1m), step=step_, writer=writer, tag="test/Diff_t1m")
                    plot_2d_or_3d_image(torch.abs(tar_t2m-t2m), step=step_, writer=writer, tag="test/Diff_t2m")
                    plot_2d_or_3d_image(inp_t1w, step=step_, writer=writer, tag="test/T1W")
                    plot_2d_or_3d_image(inp_t2w, step=step_, writer=writer, tag="test/T2W")
                    plot_2d_or_3d_image(inp_t2flair, step=step_, writer=writer, tag="test/T2FLAIR") 
            t1m_outs_np = np.stack(t1m_outs, axis=-1)
            t2m_outs_np = np.stack(t2m_outs, axis=-1)
            pdm_outs_np = np.stack(pdm_outs, axis=-1) 
            # nse_t1m_np = np.stack(nse_t1m_outs, axis=-1)
            # nse_t2m_np = np.stack(nse_t2m_outs, axis=-1)
            # nse_pdm_np = np.stack(nse_pdm_outs, axis=-1)
            save_nifti_temp(t1m_outs_np, output_dir /f't1m_{idx}.nii.gz', test_data['t1m_ori'])
            save_nifti_temp(t2m_outs_np, output_dir /f't2m_{idx}.nii.gz', test_data['t1m_ori'])
            save_nifti_temp(pdm_outs_np, output_dir /f'pdm_{idx}.nii.gz', test_data['t1m_ori'])
            case_ssims_pdm.append(np.mean(ssims_pdm))
            case_ssims_t1m.append(np.mean(ssims_t1m))
            case_ssims_t2m.append(np.mean(ssims_t2m))
            case_psnrs_pdm.append(np.mean(psnrs_pdm))
            case_psnrs_t1m.append(np.mean(psnrs_t1m))
            case_psnrs_t2m.append(np.mean(psnrs_t2m))
        metric_pdm = np.mean(case_ssims_pdm)
        metric_t1m = np.mean(case_ssims_t1m)
        metric_t2m = np.mean(case_ssims_t2m)
        mean_case_psnr_pdm = np.mean(case_psnrs_pdm)
        mean_case_psnr_t1m = np.mean(case_psnrs_t1m)
        mean_case_psnr_t2m = np.mean(case_psnrs_t2m)
        print(f'pdmap Test Mean SSIM: {metric_pdm:.4f}')
        print(f'pdmap Test Mean PSNR: {mean_case_psnr_pdm}')
        print(f't1map Test Mean SSIM: {metric_t1m:.4f}')
        print(f't1map Test Mean PSNR: {mean_case_psnr_t1m}')
        print(f't2map Test Mean SSIM: {metric_t2m:.4f}')
        print(f't2map Test Mean PSNR: {mean_case_psnr_t2m}')
        # Save slice metrics to CSV file
        csv_file_path = output_dir / 'slice_metrics.csv'
        with open(csv_file_path, mode='w', newline='') as csv_file:
            fieldnames = ['Case', 'Slice', 'SSIM_PDM', 'PSNR_PDM', 'SSIM_T1M', 'PSNR_T1M', 'SSIM_T2M', 'PSNR_T2M']
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for metric in slice_metrics:
                writer.writerow(metric)
        # Save case metrics to CSV file
        case_metrics_file_path = output_dir / 'case_metrics.csv'
        with open(case_metrics_file_path, mode='w', newline='') as case_metrics_file:
            case_writer = csv.writer(case_metrics_file)
            case_writer.writerow(['Case', 'Mean_SSIM_PDM', 'Mean_PSNR_PDM', 'Mean_SSIM_T1M', 'Mean_PSNR_T1M', 'Mean_SSIM_T2M', 'Mean_PSNR_T2M'])
            for i in range(len(case_ssims_pdm)):
                case_writer.writerow([i, case_ssims_pdm[i], case_psnrs_pdm[i], case_ssims_t1m[i], case_psnrs_t1m[i], case_ssims_t2m[i], case_psnrs_t2m[i]])
        y_ = {
            "ssims_pdm": calculate_mean_std(case_ssims_pdm),
            "ssims_t1m": calculate_mean_std(case_ssims_t1m),
            "ssims_t2m": calculate_mean_std(case_ssims_t2m),
            "psnrs_pdm": calculate_mean_std(case_psnrs_pdm),
            "psnrs_t1m": calculate_mean_std(case_psnrs_t1m),
            "psnrs_t2m": calculate_mean_std(case_psnrs_t2m)
        } 
        print(y_)
        return {
            "ssims_pdm": case_ssims_pdm,
            "ssims_t1m": case_ssims_t1m,
            "ssims_t2m": case_ssims_t2m,
            "psnrs_pdm": case_psnrs_pdm,
            "psnrs_t1m": case_psnrs_t1m,
            "psnrs_t2m":case_psnrs_t2m
        } 
@click.command()
@click.option('--method', type=click.Choice(METHODS), default=METHODS.BASE, help='Methods: [base, tetr]')
@click.option('--dim', type=int, default=2, help='Dimension of the model')
@click.option('--batch-size', type=int, default=5, help='Data loader batch size (batch_size>1 is suitable for varying input size')
@click.option('--num-workers', type=int, default=0, help='Number of workers to use in data loader')
@click.option('--num-epochs', type=int, default=3000, help='number of training epochs')
@click.option('--exp-dir', type=click.Path(), default=Path.home() / "Data1" / "mri_recon", help='output directory to save training logs')
@click.option('--config-dir', type=click.Path(), default=Path.home() / "Data1" / "config", help='config to save training logs')
@click.option('--suffix', type=str, default='', help='experiment name (a folder will be created with this name to store the results)')
@click.option('--loss', type=click.Choice(LOSSES), default=LOSSES.L1, help='Loss function')
@click.option('--lr', type=float, default=0.001, help='learning rate')
@click.option('--lr-schedule', type=str, default='cos', help='Lr schedule')
@click.option('--weight-decay', type=float, default=0.0, help='ridge regularization factor')
@click.option('--dropout', type=float, default=0.0, help='dropout probability for U-Net')
@click.option('--norm', type=str, default='batch', help='Normalization layer for U-Net')
@click.option('--features', '-f', type=int, multiple=True, default=[16, 32, 64, 128], help='numbers of features (see monai.networks.nets.unet)')
@click.option('--resume-checkpoint', is_flag=True, help='if True, training starts from a model checkpoint')
@click.option('--checkpoint_dir', default=None, type=Path, help='path to checkpoint to resume training from')
@click.option('--val-interval', type=int, default=2, help='interval of validation')
@click.option('--use-mask', is_flag=True, help='if True, use mask for loss calculation')
@click.option('--gpu', type=str, default='0', help='GPU id')
@click.option('--amp', is_flag=True, help='Mixed precision training')
@click.option('--debug', is_flag=True)
@click.option('--type', type=str, default='noparm', help='parm:T1W image with parm te,tr')
@click.option("--network", type=click.Choice(MODELS), default=MODELS.UNET, help="Networks")
@click.option('--useBN', help='enalbes batch normalization', flag_value=True)
@click.option('--test', is_flag=True, help='Run in test mode; this will load the model and run it on the test dataset.')
@click.option('--te', type=int, default='5', help='te,只是在单输入单输出时异常值测试')
@click.option('--tr', type=int, default='400', help='tr')
@click.option('--pt', type=str, default='unet_l1_cos_batch__0219', help='Path to the model weights file.')
def __main__(**kwargs):
    args = NS(**kwargs)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    # 如果指定了 --test 标志，执行测试并返回
    def load_model(model, model_path, device):
        checkpoint = torch.load(model_path)
        state_dict = checkpoint['model_state_dict']
        new_state_dict = {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
        model.to(device)
        return model
    if args.test:
        set_determinism(0)
        # 这里需要正确加载您的测试数据集
        if args.type == "parm":
            _, _, test_loader = get_train_valid_loader_parm(args)
        # 加载模型
        model = get_model('parmv2_tse', dim=2, features=args.features, dropout=args.dropout, norm=args.norm)
        model1 = get_model('parmv2', dim=2, features=args.features, dropout=args.dropout, norm=args.norm)
        model_no = get_model('noparmv2', dim=2, features=args.features, dropout=args.dropout, norm=args.norm)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 加载保存的模型权重
        model = load_model(model, os.path.join(args.exp_dir, 'unet_l1_cos_batch_masked_2911', 'unet_mri_reconstruction_best_psnr.pt'), device)
        model1 = load_model(model1, os.path.join(args.exp_dir, 'unet_l1_cos_batch_masked_1454', 'unet_mri_reconstruction_best_psnr.pt'), device)
        model_no = load_model(model_no, os.path.join(args.exp_dir, 'unet_l1_cos_batch_masked_2538', 'unet_mri_reconstruction_best_psnr.pt'), device)   
        # 开始测试
        # test_noGT(args, model_no, device, test_loader, '2538hliu_PA212n', 'noparmv2') 
        test_model_test(args, model1, device, test_loader, '1454renji_duiying_1200', 'parm')
        # test_noGT_check(args, test_loader,'2911check_PA242n')
    
        # test_model_test(args, model_no, device, test_loader, '2538renji', 'noparmv2')
        # 测试模型 2
        # results_model_2 = test_model_test(args, model1, device, test_loader, '1454renji', 'parm')

        # # 存储指标列表
        # ssims_pdm_1, ssims_pdm_2 = results_model_1["ssims_pdm"], results_model_2["ssims_pdm"]
        # ssims_t1m_1, ssims_t1m_2 = results_model_1["ssims_t1m"], results_model_2["ssims_t1m"]
        # ssims_t2m_1, ssims_t2m_2 = results_model_1["ssims_t2m"], results_model_2["ssims_t2m"]

        # psnrs_pdm_1, psnrs_pdm_2 = results_model_1["psnrs_pdm"], results_model_2["psnrs_pdm"]
        # psnrs_t1m_1, psnrs_t1m_2 = results_model_1["psnrs_t1m"], results_model_2["psnrs_t1m"]
        # psnrs_t2m_1, psnrs_t2m_2 = results_model_1["psnrs_t2m"], results_model_2["psnrs_t2m"]
        # # 对 SSIM 计算 p 值

        # p_value_ssim_pdm = ttest_ind(ssims_t1m_1, ssims_t1m_2).pvalue
        # print(f"P-value for SSIM_PDM: {p_value_ssim_pdm}")
        # p_value_ssim_pdm = ttest_ind(ssims_t2m_1, ssims_t2m_2).pvalue
        # print(f"P-value for SSIM_PDM: {p_value_ssim_pdm}")
        # p_value_ssim_pdm = ttest_ind(ssims_pdm_1, ssims_pdm_2).pvalue
        # print(f"P-value for SSIM_PDM: {p_value_ssim_pdm}")

        # # 对 PSNR 计算 p 值
        # p_value_psnr_t1m = ttest_ind(psnrs_t1m_1, psnrs_t1m_2).pvalue
        # print(f"P-value for PSNR_T1M: {p_value_psnr_t1m}")
        # p_value_psnr_t1m = ttest_ind(psnrs_t2m_1, psnrs_t2m_2).pvalue
        # print(f"P-value for PSNR_T1M: {p_value_psnr_t1m}")
        # p_value_psnr_t1m = ttest_ind(psnrs_pdm_1, psnrs_pdm_2).pvalue
        # print(f"P-value for PSNR_T1M: {p_value_psnr_t1m}")

        return

    else:
        trainer(args)



__main__()
