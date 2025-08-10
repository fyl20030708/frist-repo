import dicom2nifti
import nibabel as nib
import json
import random
from pathlib import Path
import shutil
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Orientationd
import SimpleITK as sitk
from tqdm import tqdm
import os


def correct_bias(in_file, out_file, image_type=sitk.sitkFloat64):
    input_image = sitk.ReadImage(in_file, image_type)
    output_image_s = sitk.N4BiasFieldCorrection(input_image, input_image > 0)
    sitk.WriteImage(output_image_s, out_file)


def save_nii(data, affine, path):
    nib.save(nib.Nifti1Image(data, affine), path)


def reorientation(file):
    trans = Compose([
        LoadImaged(keys='image'),
        EnsureChannelFirstd(keys='image'),
        Orientationd(keys='image', axcodes='LPS'),
    ])
    ret = trans({'image': str(file)})
    save_nii(ret['image'].squeeze(), ret['image_meta_dict']['affine'], file)


def convert(original_dicom_directory, output_file):
    if Path(output_file).exists():
        return 1
    dicom2nifti.enable_validate_orthogonal()
    dicom2nifti.enable_validate_orientation()
    dicom2nifti.disable_validate_slice_increment()
    try:
        dicom2nifti.dicom_series_to_nifti(original_dicom_directory, output_file, reorient_nifti=False)
    except Exception as e:
        print(f"Error converting {original_dicom_directory}")
        print(e)
        print(str(Path(output_file).parent))
        try:
            shutil.rmtree(str(Path(output_file).parent))
        except:
            pass
        return 0
    nii_file = nib.load(output_file)
    qform = nii_file.get_qform()
    nii_file.set_qform(qform)
    sfrom = nii_file.get_sform()
    nii_file.set_sform(sfrom)
    # print(f"save nii file to {output_file}")
    nib.save(nii_file, output_file)
    # correct_bias(output_file, output_file)
    return 1


def get_train_cases(src="/MRIData/ChanghaiHospital/Brain/MRI1202503", dst="/homes/dxli/Data/qBrain/BET", ):
    train_cases = []
    wrong_cases = []
    for case in tqdm(sorted([item for item in Path(src).iterdir() if item.is_dir()])):
        for date in case.iterdir():
            if "MR" in date.name and date.is_dir():
                output_directory = Path(dst) / "SIEMENS_New" / case.name
                if output_directory.exists():
                    file_list = os.listdir(output_directory)
                    required_files = {"T1Flair.nii.gz", "T2.nii.gz", "T2Flair.nii.gz"}
                    if required_files.issubset(set(file_list)):
                        pass
                    else:
                        print(f"Processing case: {case.name}, {file_list}")
                Path.mkdir(output_directory, parents=True, exist_ok=True)
                cases = {}
                flag_sum, T1Flair_flag, T2_flag, T2Flair_flag = 0, 0, 0, 0
                for modality in date.iterdir():
                    if modality.name.startswith("t1_fl2d_tra_") or modality.name.startswith('Ax T1 Flair') or modality.name.startswith("t1-tra_"):
                        cases["t1flair"] = str(output_directory/"T1Flair.nii.gz")
                        T1Flair_flag = convert(modality, str(output_directory/"T1Flair.nii.gz"))
                    elif modality.name.startswith("t2_tse_tra_p") or modality.name.startswith('Ax T2 Propeller'):
                        cases["t2w"] = str(output_directory/"T2.nii.gz")
                        T2_flag = convert(modality, str(output_directory/"T2.nii.gz"))
                    elif modality.name.startswith("t2_tirm_cor_dark-fluid_") or modality.name.startswith('Cor T2 fs Flair'):
                        cases["t2flair"] = str(output_directory/"T2Flair.nii.gz")
                        T2Flair_flag = convert(modality, str(output_directory/"T2Flair.nii.gz"))
                    else:
                        continue
                flag_sum = T1Flair_flag + T2_flag + T2Flair_flag
                is_incomplete_case = len(cases.keys()) != 3 or flag_sum != 3
                if is_incomplete_case:
                    wrong_cases.append(str(case))
                else:
                    train_cases.append(cases)
    with open("wrong_cases.json", "w") as f:
        # Save the list of cases with missing or incorrect modalities to a JSON file for debugging or review.
        json.dump(wrong_cases, f, indent=4)
    return train_cases


def get_external_cases(src="/MRIData/ChanghaiHospital/Brain", dst="/homes/dxli/Data/BrainSR_N4"):
    external_cases = []
    wrong_cases = []
    for i, center in enumerate(["MR4", "MR5", "MR7", "MR8"]):
        center_dir = Path(src)/center
        for case in tqdm(sorted(center_dir.iterdir())):
            if case.is_dir():
                for date in case.iterdir():
                    if "MR" in date.name and date.is_dir():
                        outdir = Path(dst)/"ExternalValidation"/f"Center{i}"/case.name
                        Path.mkdir(outdir, parents=True, exist_ok=True)
                        cases = {}
                        for modality in date.iterdir():
                            if i < 2:
                                if (modality.name).lower().startswith("oax t1flair") or (modality.name).lower().startswith("oax t1 flair"):
                                    cases["T1Flair"] = str(outdir/"T1Flair.nii.gz")
                                    convert(modality, str(outdir/"T1Flair.nii.gz"))
                                elif (modality.name).lower().startswith("oax t2fse") or (modality.name).lower().startswith("oax t2 propeller"):
                                    cases["T2"] = str(outdir/"T2.nii.gz")
                                    convert(modality, str(outdir/"T2.nii.gz"))
                                elif (modality.name).lower().startswith("ocor t2flair") or (modality.name).lower().startswith("cor t2 flair"):
                                    cases["T2Flair"] = str(outdir/"T2Flair.nii.gz")
                                    convert(modality, str(outdir/"T2Flair.nii.gz"))
                                else:
                                    continue
                            elif i == 2:
                                if modality.name.startswith("Ax T1 Flair"):
                                    cases["T1Flair"] = str(outdir/"T1Flair.nii.gz")
                                    convert(modality, str(outdir/"T1Flair.nii.gz"))
                                elif modality.name.startswith("Ax T2 Propeller"):
                                    cases["T2"] = str(outdir/"T2.nii.gz")
                                    convert(modality, str(outdir/"T2.nii.gz"))
                                elif modality.name.startswith("Cor T2 fs Flair"):
                                    cases["T2Flair"] = str(outdir/"T2Flair.nii.gz")
                                    convert(modality, str(outdir/"T2Flair.nii.gz"))
                                else:
                                    continue
                            else:
                                if "T1W_IR_TRA" in modality.name or modality.name.startswith("T1W_FFE"):
                                    cases["T1Flair"] = str(outdir/"T1Flair.nii.gz")
                                    convert(modality, str(outdir/"T1Flair.nii.gz"))
                                elif modality.name.startswith("T2W_MV_TRA") or modality.name.startswith("T2W_TSE"):
                                    cases["T2"] = str(outdir/"T2.nii.gz")
                                    convert(modality, str(outdir/"T2.nii.gz"))
                                elif modality.name.startswith("sFLAIR_SPIR_") or modality.name.startswith("T2W_FLAIR"):
                                    cases["T2Flair"] = str(outdir/"T2Flair.nii.gz")
                                    convert(modality, str(outdir/"T2Flair.nii.gz"))
                                else:
                                    continue
                        if len(cases.keys()) != 3:
                            wrong_cases.append(str(case))
                        else:
                            external_cases.append(cases)
    with open("wrong_cases_external.json", "w") as f:
        json.dump(wrong_cases, f, indent=4)
    return external_cases


if __name__ == "__main__":
    train_cases = get_train_cases()
    random.shuffle(train_cases)
    with open("changhai_499.json", 'w') as f:
        json.dump(train_cases, f, indent=4)
    # external_cases = get_external_cases()
    # with open("external_1202503.json", 'w') as f:
    #     json.dump(external_cases, f, indent=4)
    # convert("/MRIData/ChanghaiHospital/Brain/MR8/QG12277985/MR_1_20241031/sT1W_IR_TRA_5_133836_NA", "/homes/dxli/Data/qBrain/Original/ExternalValidation/Center3/QG12277985/T1Flair.nii.gz")
