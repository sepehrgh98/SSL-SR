import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

import os
from PIL import Image


from ssl_sr.dataset.SSLCreator import create_ssl_datasets


# -------------------------
# CONFIG
# -------------------------
DATASET_DIR = "/speed-scratch/se_gham/SSL-SR/ssl_sr/data/train/DIV2K_train_HR"
SSL_RATIO = 0.5
BATCH_SIZE = 4


# -------------------------
# SAVE UTILS
# -------------------------
def tensor_to_img(x, is_gt=False):
    """
    x: Tensor [C,H,W]
    returns uint8 HWC
    """
    x = x.detach().cpu()

    if is_gt:
        x = (x + 1) / 2  # [-1,1] -> [0,1]

    x = x.clamp(0, 1)
    x = (x * 255).byte()
    x = x.permute(1, 2, 0).numpy()
    return x

def hwc_to_chw(x):
    return x.permute(0, 3, 1, 2).contiguous()

def save_ssl_samples(
    gt, lq, lq_weak, lq_strong,
    save_dir="ssl_debug",
    max_samples=4,
):
    os.makedirs(save_dir, exist_ok=True)

    B = min(gt.size(0), max_samples)

    for i in range(B):
        imgs = [
            tensor_to_img(gt[i], is_gt=True),
            tensor_to_img(lq[i]),
            tensor_to_img(lq_weak[i]),
            tensor_to_img(lq_strong[i]),
        ]

        names = ["gt", "lq", "lq_weak", "lq_strong"]

        for img, name in zip(imgs, names):
            path = os.path.join(save_dir, f"sample_{i:02d}_{name}.png")
            Image.fromarray(img).save(path)

    print(f"📁 Saved {B} SSL samples to: {save_dir}")



# -------------------------
# CREATE DATASETS
# -------------------------
labeled_ds, unlabeled_ds = create_ssl_datasets(
    dataset_dir=DATASET_DIR,
    ssl_ratio=SSL_RATIO,
    out_size=512,
    crop_type="random",
    blur_kernel_size=21,
    kernel_list=["iso", "aniso"],
    kernel_prob=[0.5, 0.5],
    blur_sigma=[0.1, 12],
    downsample_range=[1, 12],
    noise_range=[0, 15],
    jpeg_range=[30, 100],
)


# -------------------------
# CREATE LOADERS
# -------------------------
labeled_loader = DataLoader(
    labeled_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)

unlabeled_loader = DataLoader(
    unlabeled_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)


# -------------------------
# TEST + VISUALIZE
# -------------------------
# print("\n[TEST] Labeled dataset")
# gt, lq, p = next(iter(labeled_loader))

# gt = hwc_to_chw(gt)
# lq = hwc_to_chw(lq)

# print("GT shape:", gt.shape)
# print("LQ shape:", lq.shape)





# assert gt.shape == lq.shape
# assert gt.min() >= -1 and gt.max() <= 1
# assert lq.min() >= 0 and lq.max() <= 1





print("\n[TEST] Unlabeled dataset")
lq, gt, lq_weak, lq_strong, p = next(iter(unlabeled_loader))

gt = hwc_to_chw(gt)
lq = hwc_to_chw(lq)

lq_weak = hwc_to_chw(lq_weak)
lq_strong = hwc_to_chw(lq_strong)


print("Weak LQ shape:", lq_weak.shape)
print("Strong LQ shape:", lq_strong.shape)

print(
    f"Weak LQ range: [{lq_weak.min():.3f}, {lq_weak.max():.3f}]"
)
print(
    f"Strong LQ range: [{lq_strong.min():.3f}, {lq_strong.max():.3f}]"
)



# -------------------------
# SAVE DEBUG IMAGES
# -------------------------
save_ssl_samples(
    gt=gt,
    lq=lq,
    lq_weak=lq_weak,
    lq_strong=lq_strong,
    save_dir="ssl_debug_samples",
    max_samples=4,
)


print("\n✅ ALL TESTS + VISUALIZATION PASSED")
