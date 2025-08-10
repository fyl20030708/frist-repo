import os
import nibabel as nib
# from FastSurferCNN.run_prediction import RunModelOnData
import argparse
import copy
import sys
from concurrent.futures import Executor, ThreadPoolExecutor, Future
from pathlib import Path
from typing import Any, Iterator, Literal, Optional, Sequence

import nibabel as nib
import numpy as np
import torch
import yacs.config

# import FastSurferCNN.reduce_to_aseg as rta
# from FastSurferCNN.data_loader import conform as conf
# from FastSurferCNN.data_loader import data_utils as du
# from FastSurferCNN.inference import Inference
# from FastSurferCNN.utils import logging, parser_defaults, Plane, PLANES
# from FastSurferCNN.utils.arg_types import VoxSizeOption
# from FastSurferCNN.utils.checkpoint import (
#     get_checkpoints,
#     load_checkpoint_config_defaults,
# )
# from FastSurferCNN.utils.load_config import load_config
# from FastSurferCNN.utils.common import (
#     SerialExecutor,
#     find_device,
#     assert_no_root,
#     handle_cuda_memory_exception,
#     SubjectList,
#     SubjectDirectory,
#     pipeline,
# )
# from FastSurferCNN.utils.parser_defaults import SubjectDirectoryConfig
# from FastSurferCNN.quick_qc import check_volume

##
# Global Variables
##
# from FastSurferCNN.utils.parser_defaults import FASTSURFER_ROOT
# LOGGER = logging.getLogger(__name__)
# CHECKPOINT_PATHS_FILE = FASTSURFER_ROOT / "FastSurferCNN/config/checkpoint_paths.yaml"


def main(
        orig_name: Path | str,
        out_dir: Path,
        pred_name: str,
        ckpt_ax: Path,
        ckpt_sag: Path,
        ckpt_cor: Path,
        cfg_ax: Path,
        cfg_sag: Path,
        cfg_cor: Path,
        qc_log: str = "",
        log_name: str = "",
        conf_name: str = "mri/orig.mgz",
        in_dir: Optional[Path] = None,
        sid: Optional[str] = None,
        search_tag: Optional[str] = None,
        csv_file: Optional[str | Path] = None,
        lut: Optional[Path | str] = None,
        remove_suffix: str = "",
        brainmask_name: str = "mri/mask.mgz",
        aseg_name: str = "mri/aseg.auto_noCC.mgz",
        # vox_size: VoxSizeOption = "min",
        device: str = "auto",
        viewagg_device: str = "auto",
        batch_size: int = 1,
        async_io: bool = True,
        threads: int = -1,
        conform_to_1mm_threshold: float = 0.95,
        **kwargs,
) -> Literal[0] | str:

    if len(kwargs) > 0:
        pass
        # LOGGER.warning(f"Unknown arguments {list(kwargs.keys())} in {__file__}:main.")

    qc_file_handle = None
    if qc_log != "":
        try:
            qc_file_handle = open(qc_log, "w")
        except NotADirectoryError:
            LOGGER.warning(
                "The directory in the provided QC log file path does not exist!"
            )
            LOGGER.warning("The QC log file will not be saved.")

    # Download checkpoints if they do not exist
    # see utils/checkpoint.py for default paths
    LOGGER.info("Checking or downloading default checkpoints ...")

    urls = load_checkpoint_config_defaults("url", filename=CHECKPOINT_PATHS_FILE)

    get_checkpoints(ckpt_ax, ckpt_cor, ckpt_sag, urls=urls)

    config = SubjectDirectoryConfig(
        orig_name=orig_name,
        pred_name=pred_name,
        conf_name=conf_name,
        in_dir=in_dir,
        csv_file=csv_file,
        sid=sid,
        search_tag=search_tag,
        brainmask_name=brainmask_name,
        remove_suffix=remove_suffix,
        out_dir=out_dir,
    )
    config.copy_orig_name = "mri/orig/001.mgz"

    try:
        # Get all subjects of interest
        subjects = SubjectList(
            config,
            segfile="pred_name",
            copy_orig_name="copy_orig_name",
        )
        subjects.make_subjects_dir()

        # Set Up Model
        eval = RunModelOnData(
            lut=lut,
            ckpt_ax=ckpt_ax,
            ckpt_sag=ckpt_sag,
            ckpt_cor=ckpt_cor,
            cfg_ax=cfg_ax,
            cfg_sag=cfg_sag,
            cfg_cor=cfg_cor,
            device=device,
            viewagg_device=viewagg_device,
            threads=threads,
            batch_size=batch_size,
            vox_size=vox_size,
            async_io=async_io,
            conform_to_1mm_threshold=conform_to_1mm_threshold,
        )
    except RuntimeError as e:
        return e.args[0]

    qc_failed_subject_count = 0

    iter_subjects = eval.pipeline_conform_and_save_orig(subjects)
    futures = []
    for subject, (orig_img, data_array) in iter_subjects:
        # Run model
        try:
            # The orig_t1_file is only used to populate verbose messages here
            pred_data = eval.get_prediction(
                subject.orig_name, data_array, orig_img.header.get_zooms()
            )
            futures.append(
                eval.async_save_img(
                    subject.segfile, pred_data, orig_img, dtype=np.int16
                )
            )

            # Create aseg and brainmask

            # There is a funny edge case in legacy FastSurfer 2.0, where the behavior is
            # not well-defined, if orig_name is an absolute path, but out_dir is not
            # set. Then, we would create a sub-folder in the folder of orig_name using
            # the subject_id (passed by --sid or extracted from the orig_name) and use
            # that as the subject folder.
            bm = None
            store_brainmask = subject.can_resolve_filename(brainmask_name)
            store_aseg = subject.can_resolve_filename(aseg_name)
            if store_brainmask or store_aseg:
                LOGGER.info("Creating brainmask based on segmentation...")
                bm = rta.create_mask(copy.deepcopy(pred_data), 5, 4)
            if store_brainmask:
                # get mask
                mask_name = subject.filename_in_subject_folder(brainmask_name)
                futures.append(
                    eval.async_save_img(mask_name, bm, orig_img, dtype=np.uint8)
                )
            else:
                LOGGER.info(
                    "Not saving the brainmask, because we could not figure out where "
                    "to store it. Please specify a subject id with {sid[flag]}, or an "
                    "absolute brainmask path with {brainmask_name[flag]}.".format(
                        **subjects.flags,
                    )
                )

            if store_aseg:
                # reduce aparc to aseg and mask regions
                LOGGER.info("Creating aseg based on segmentation...")
                aseg = rta.reduce_to_aseg(pred_data)
                aseg[bm == 0] = 0
                aseg = rta.flip_wm_islands(aseg)
                aseg_name = subject.filename_in_subject_folder(aseg_name)
                # Change datatype to np.uint8, else mri_cc will fail!
                futures.append(
                    eval.async_save_img(aseg_name, aseg, orig_img, dtype=np.uint8)
                )
            else:
                LOGGER.info(
                    "Not saving the aseg file, because we could not figure out where "
                    "to store it. Please specify a subject id with {sid[flag]}, or an "
                    "absolute aseg path with {aseg_name[flag]}.".format(
                        **subjects.flags,
                    )
                )

            # Run QC check
            LOGGER.info("Running volume-based QC check on segmentation...")
            seg_voxvol = np.prod(orig_img.header.get_zooms())
            if not check_volume(pred_data, seg_voxvol):
                LOGGER.warning(
                    "Total segmentation volume is too small. Segmentation may be "
                    "corrupted."
                )
                if qc_file_handle is not None:
                    qc_file_handle.write(subject.id + "\n")
                    qc_file_handle.flush()
                qc_failed_subject_count += 1
        except RuntimeError as e:
            if not handle_cuda_memory_exception(e):
                return e.args[0]

    if qc_file_handle is not None:
        qc_file_handle.close()

    # Batch case: report ratio of QC warnings
    if len(subjects) > 1:
        LOGGER.info(
            f"Segmentations from {qc_failed_subject_count} out of {len(subjects)} "
            f"processed cases failed the volume-based QC check."
        )

    # wait for async processes to finish
    for f in futures:
        _ = f.result()
    return 0


if __name__ == "__main__":
    mgz_path = "/homes/dxli/Data/qBrain/BET/SIEMENS/02234628/aparc.DKTatlas+aseg.deep.mgz"
    mgz_file = nib.load(mgz_path)
    data = mgz_file.get_fdata()
    nii_img = nib.Nifti1Image(data, mgz_file.affine)
    qform = nii_img.get_qform()
    nii_img.set_qform(qform)
    sfrom = nii_img.get_sform()
    nii_img.set_sform(sfrom)

    nib.save(nii_img, "/homes/dxli/Data/qBrain/BET/SIEMENS/02234628/aparc.DKTatlas+aseg.deep.nii.gz")
    # input_name = "/homes/dxli/Data/qBrain/BET/SIEMENS/02234628/T1Flair.nii.gz"
    # main(
    #     orig_name=input_name,
    #     out_dir="/homes/dxli/Data/qBrain/BET/SIEMENS/02234628",
    #     pred_name="mri/brainmask.mgz",
    #     ckpt_ax="/homes/dxli/Code/FastSurfer/checkpoints/aparc_vinn_axial_v2.0.0.pkl",
    #     ckpt_sag="/homes/dxli/Code/FastSurfer/checkpoints/aparc_vinn_sagittal_v2.0.0.pkl",
    #     ckpt_cor="/homes/dxli/Code/FastSurfer/checkpoints/aparc_vinn_coronal_v2.0.0.pkl",

    # )