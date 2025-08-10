from monai.data import pad_list_data_collate, ThreadDataLoader
from mrecon.enums import METHODS
from typing import List
from .mdme_dataset import get_t1w_dataset_2d_3map


def get_dataloader(phases: List[str] = ["train", "val", "test"], args=None):
    if args.method != METHODS.BASE or args.dim != 2:
        raise NotImplementedError
    dataloaders = {}
    for phase in phases:
        ds = get_t1w_dataset_2d_3map(phase, prob=0.5, debug=args.debug)
        dataloader = ThreadDataLoader(
            ds,
            batch_size=args.batch_size if phase == "train" else 1,
            shuffle=False if phase == "test" else True,
            num_workers=args.num_workers,
            collate_fn=pad_list_data_collate
        )
        dataloaders[phase] = dataloader

    return dataloaders
