import os
import sys
import cv2 as cv
from time import time
from glob import glob
from tqdm import tqdm
import skimage.color as cl
import numpy as np
import torch

from networks.VDN import VDN
from arch.deep_wb_single_task import deepWBnet
from arch.deepWB import deep_wb
import blocks as B
from PIL import Image

# Absolute path to project root (adjust if needed)
PROJECT_ROOT = "/scratch/siddharth.mago/DIP_Project"
BASELINE_B_DIR = os.path.join(PROJECT_ROOT, "baseline-B")

if BASELINE_B_DIR not in sys.path:
    sys.path.insert(0, BASELINE_B_DIR)

from utils import *  # provides json_read, fraction_from_json, get_net, etc.
from raw_prc_pipeline.pipeline_utils import *  # normalize, simple_demosaic, crop_resize, etc.

# ---------------------------------------------------------------------
# Pipeline functions
# ---------------------------------------------------------------------

def load_img(img_path):
    meta_all = {}
    meta_all['img_path'] = img_path
    # load meta
    metadata = json_read(img_path.replace(".png", ".json"), object_hook=fraction_from_json)
    meta_all['meta'] = metadata
    # load image
    img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
    meta_all['img'] = img
    return meta_all


def pre_process(meta_all):
    img = meta_all['img']
    metadata = meta_all['meta']
    white_level = metadata['white_level']
    black_level = metadata['black_level']
    cfa_pattern = metadata['cfa_pattern']
    orientation = metadata['orientation']
    huawei_bounds = metadata['huawei_bounds']
    transform_matrix = np.array(
        [[4.6784997e+00, 5.3825771e-04, -2.6050076e+02],
         [9.1054139e-04, 4.6764960e+00, -3.4387198e+02],
         [5.3933155e-07, 2.7009705e-07, 1.0000000e+00]]
    )

    # normalize
    img = normalize(img, black_level, white_level)
    # demosaic
    img = simple_demosaic(img, cfa_pattern)
    # crop_size / geometry
    img = cv.flip(img, 0)
    img = fix_orientation(img, orientation)
    img = projective(img, transform_matrix, 4)
    img = crop_resize(img, huawei_bounds)
    meta_all['img'] = img
    return meta_all


def white_balance_with_metadata(meta_all):
    img = meta_all['img']
    metadata = meta_all['meta']
    as_shot_neutral = metadata['as_shot_neutral']
    img = white_balance(img, as_shot_neutral)
    meta_all['img'] = img
    return meta_all


def convert_to_rgb(meta_all):
    img = meta_all['img']
    metadata = meta_all['meta']
    if "color_matrix_1" not in metadata.keys():
        ccm_default = [1.06835938, -0.29882812, -0.14257812,
                       -0.43164062, 1.35546875, 0.05078125,
                       -0.1015625, 0.24414062, 0.5859375]
        metadata["color_matrix_1"] = ccm_default
        metadata["color_matrix_2"] = ccm_default
    img = apply_color_space_transform(img, metadata["color_matrix_1"], metadata["color_matrix_2"])
    img = transform_xyz_to_srgb(img)
    meta_all['img'] = img
    return meta_all


def enhancement(meta_all):
    img = meta_all['img']
    # light enhance
    light_enhancer = B.LCC(2)
    img = light_enhancer(img).clip(0)
    # contrast
    img = B.global_mean_contrast(img, beta=1.5).clip(0)
    # S-curve
    img = B.scurve(img, alpha=0, lmbd=(1 / 1.2)).clip(0)
    # black adj
    img = B.imadjust(img, 0.99).clip(0)
    im_h = cl.rgb2hsv(img)[:, :, 2]
    if im_h.mean() < 0.2:
        img = B.scurve_central(img, lmbd=(1 / 1.8)).clip(0)
    elif im_h.mean() < 0.25:
        img = B.scurve_central(img, lmbd=(1 / 1.4)).clip(0)
    elif im_h.mean() > 0.4:
        img = B.gamma_correction(img, 1.6).clip(0)
    # sharp
    img = B.sharpening(img, sigma=1).clip(0)
    # wb
    img = B.white_balance(img, denoise_first=True).clip(0)
    meta_all['img'] = img
    return meta_all


def denoise(meta_all):
    checkpoint_path = "./checkpoint/model_state_SIDD"
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    model = get_net(VDN, checkpoint_path, device)

    img = meta_all['img'].astype(np.float32)
    img = torch.from_numpy(img.copy().transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        img = model(img, 'test')
    img = img.detach().cpu().squeeze(0).numpy().transpose(1, 2, 0)
    im_noisy = meta_all['img']
    img = im_noisy - img[:, :, :3]
    img = img.clip(0, 1).astype(np.float32)
    meta_all['img'] = img
    return meta_all


def deep_white_balance(meta_all):
    img = meta_all['img']
    checkpoint_path = "./checkpoint/net_awb.pth"
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    model = get_net(deepWBnet, checkpoint_path, device)
    img = Image.fromarray((img * 255).astype(np.uint8))
    img = deep_wb(img, task='awb', net_awb=model, device=device)
    meta_all['img'] = img
    return meta_all


def post_process(meta_all):
    # color fix
    img = meta_all['img']
    img = (img * 255).astype(np.uint8)

    # increase saturation
    increment = 0.5
    ori_img = img.copy()  # RGB U8

    hls = cv.cvtColor(img, cv.COLOR_RGB2HLS).astype(np.float32)
    _, L, S = cv.split(hls)
    S = S / 255.

    img = img.astype(np.float32)

    temp = increment + S
    mask_2 = temp > 1
    alpha_1 = S
    alpha_2 = 1 - increment
    alpha = alpha_1 * mask_2 + alpha_2 * (1 - mask_2)
    L = L[:, :, np.newaxis]
    alpha = alpha[:, :, np.newaxis]

    alpha = 1 / alpha - 1

    img = img + (img - L) * alpha

    img = np.clip(img, 0, 255)

    ori_img = ori_img.astype(np.float32)
    mask = ori_img[:, :, 2] / 255.
    mask = mask[:, :, np.newaxis]
    mask = np.clip(mask - 0.1, 0, 1)
    img = img * mask + ori_img * (1 - mask)
    img = np.clip(img, 0, 255).round().astype(np.uint8)

    # decrease saturation in specific hue ranges
    hsv = cv.cvtColor(img, cv.COLOR_RGB2HLS)
    hsv = hsv.astype(np.float32)

    # green / cyan
    mmax = 105
    mmin = 40
    alpha = 1
    beta = 4
    gamma = 0.1
    mid = mmin + ((mmax - mmin) / 2)
    green_weight = np.abs(hsv[:, :, 0] - mid) / ((mmax - mmin) / 2)
    green_weight = np.clip(green_weight, 0, 1)
    green_weight = green_weight ** beta + gamma
    green_weight = np.clip(green_weight, 0, 1)
    green_weight = cv.blur(green_weight, (11, 11))
    hsv[:, :, 2] = hsv[:, :, 2] * green_weight

    # purple / magenta
    mmax = 165
    mmin = 135
    alpha = 1
    beta = 8
    gamma = -0.5
    mid = mmin + ((mmax - mmin) / 2)
    purple_weight = np.abs(hsv[:, :, 0] - mid) / ((mmax - mmin) / 2)
    purple_weight = np.clip(purple_weight, 0, 1)
    purple_weight = (purple_weight ** beta + gamma) * 2
    purple_weight = np.clip(purple_weight, 0, 1)
    purple_weight = cv.blur(purple_weight, (11, 11))
    hsv[:, :, 2] = hsv[:, :, 2] * purple_weight

    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    hsv = np.clip(hsv, 0, 255)
    hsv = hsv.round().astype(np.uint8)

    img = cv.cvtColor(hsv, cv.COLOR_HLS2RGB)  # RGB U8
    img = np.clip(img, 0, 255)
    img = np.clip(img / 255.0, 0, 1).astype(np.float32)

    meta_all['img'] = img
    return meta_all


def save_jpg(meta_all):
    img = meta_all['img']
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    out_path = os.path.join(output_path,
                            os.path.basename(meta_all['img_path']).split(".")[0] + ".jpg")
    cv.imwrite(out_path, img[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 100])


if __name__ == "__main__":
    all_time = time()

    input_path = "/scratch/siddharth.mago/DIP_Project/data/raw"
    output_path = "/scratch/siddharth.mago/DIP_Project/ML-D/D_output"
    os.makedirs(output_path, exist_ok=True)

    input_list = sorted(glob(os.path.join(input_path, "*.png")))[:51]
    for i in tqdm(input_list):
        r = load_img(i)
        r = pre_process(r)
        r = white_balance_with_metadata(r)
        r = convert_to_rgb(r)
        r = enhancement(r)
        r = deep_white_balance(r)
        r = denoise(r)
        r = post_process(r)
        save_jpg(r)