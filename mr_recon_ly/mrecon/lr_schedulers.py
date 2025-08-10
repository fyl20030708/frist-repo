import torch
from .utils import GradualWarmupScheduler, CosineAnnealingWarmRestartsOnPlateau


def get_lr_scheduler(args, optimizer):
    if args.lr_schedule == "sgdr":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, args.num_epochs//3, 1.2, eta_min=0.0001)
    elif args.lr_schedule == 'warm-cos':
        after_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=args.lr/20)
        scheduler = GradualWarmupScheduler(optimizer, multiplier=2, total_epoch=70, after_scheduler=after_scheduler)
    elif args.lr_schedule == 'warm-step':
        after_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.num_epochs//3, gamma=0.1)
        scheduler = GradualWarmupScheduler(optimizer, multiplier=2, total_epoch=70, after_scheduler=after_scheduler)
    elif args.lr_schedule == "restart":
        args.val_interval = 1
        scheduler = CosineAnnealingWarmRestartsOnPlateau(
            optimizer, T_max=args.num_epochs, factor=2,
            min_lr=0.0001, max_lr=args.lr, mode="max", patience=200,
            threshold=0.0002, threshold_mode='abs', cooldown=150, last_epoch=-1
        )
    elif args.lr_schedule == 'cos':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(args.num_epochs*1.2))
    elif args.lr_schedule == 'reduce':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.1, patience=100, threshold=0.0005, threshold_mode='abs', cooldown=100
        )
    else:
        raise NotImplementedError(f"not supported lr scheduler {args.lr_schedule}")
    return scheduler
