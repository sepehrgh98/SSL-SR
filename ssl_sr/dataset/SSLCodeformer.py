from typing import Sequence, Dict, Union, List, Mapping, Any, Optional
import math
import time
import io
import random
import os

import numpy as np
import cv2
from PIL import Image
import torch.utils.data as data

from .degradation import (
    random_mixed_kernels,
    random_add_gaussian_noise,
    random_add_jpg_compression,
)
from .utils import center_crop_arr, random_crop_arr


class CodeformerDataset(data.Dataset):

    def __init__(
        self,
        dataset_dir: str,
        out_size: int,
        crop_type: str,
        blur_kernel_size: int,
        kernel_list: Sequence[str],
        kernel_prob: Sequence[float],
        blur_sigma: Sequence[float],
        downsample_range: Sequence[float],
        noise_range: Sequence[float],
        jpeg_range: Sequence[int],
        valid_extensions: list = [".png", ".jpg", ".jpeg", ".tif"],
    ) -> "CodeformerDataset":
        super(CodeformerDataset, self).__init__()
        self.dataset_dir = dataset_dir
        self.out_size = out_size
        self.crop_type = crop_type
        assert self.crop_type in ["none", "center", "random"]
        # degradation configurations
        self.blur_kernel_size = blur_kernel_size
        self.kernel_list = kernel_list
        self.kernel_prob = kernel_prob
        self.blur_sigma = blur_sigma
        self.downsample_range = downsample_range
        self.noise_range = noise_range
        self.jpeg_range = jpeg_range
        self.valid_extensions = valid_extensions

        self._run()


    def _run(self):
        print("[INFO] Initializing WSDataset...")
        # Load data
        self.image_list = self._load_image(self.dataset_dir)


    def _load_image(self, path) -> list:
        image_list = []

        # Case 1: path directly contains images
        direct_imgs = [f for f in os.listdir(path)
                    if os.path.isfile(os.path.join(path, f)) 
                    and os.path.splitext(f)[1].lower() in self.valid_extensions]


        if direct_imgs:  # If we found images directly under path
            print(f"[INFO] Loading images directly from '{path}' ...")
            for img in direct_imgs:
                img_path = os.path.join(path, img)
                image_list.append(img_path)

        else:
            # Case 2: path contains subdirectories (datasets)
            for dataset_name in os.listdir(path):
                dataset_path = os.path.join(path, dataset_name)

                if not os.path.isdir(dataset_path):
                    continue  # skip files at this level if they’re not images

                is_empty = not any(os.scandir(dataset_path))
                if is_empty:
                    raise ValueError(f"[ERROR] Dataset '{dataset_name}' is Empty!.")

                print(f"[INFO] Dataset '{dataset_name}' is loaded!.")

                for img in os.listdir(dataset_path):
                    if os.path.splitext(img)[1].lower() in self.valid_extensions:
                        img_path = os.path.join(dataset_path, img)
                        image_list.append(img_path)

        print(f"[INFO] Loaded {len(image_list)} images successfully.")
        return image_list
        
    def load_gt_image(
        self, image_path: str, max_retry: int = 5
    ) -> Optional[np.ndarray]:
        image_bytes = None
        while image_bytes is None:
            if max_retry == 0:
                return None
            with open(image_path, 'rb') as f:
                image_bytes = f.read()
            max_retry -= 1
            if image_bytes is None:
                time.sleep(0.5)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if self.crop_type != "none":
            if image.height == self.out_size and image.width == self.out_size:
                image = np.array(image)
            else:
                if self.crop_type == "center":
                    image = center_crop_arr(image, self.out_size)
                elif self.crop_type == "random":
                    image = random_crop_arr(image, self.out_size, min_crop_frac=0.7)
        else:
            assert image.height == self.out_size and image.width == self.out_size
            image = np.array(image)
        # hwc, rgb, 0,255, uint8
        return image

    def __getitem__(self, index: int) -> Dict[str, Union[np.ndarray, str]]:
        # load gt image
        img_gt = None
        while img_gt is None:
            # load meta file
            gt_path = self.image_list[index]
            img_gt = self.load_gt_image(gt_path)
            if img_gt is None:
                print(f"filed to load {gt_path}, try another image")
                index = random.randint(0, len(self) - 1)

        # Shape: (h, w, c); channel order: BGR; image range: [0, 1], float32.
        img_gt = (img_gt[..., ::-1] / 255.0).astype(np.float32)
        h, w, _ = img_gt.shape
        if np.random.uniform() < 0.5:
            prompt = ""

        # ------------------------ generate lq image ------------------------ #
        # blur
        kernel = random_mixed_kernels(
            self.kernel_list,
            self.kernel_prob,
            self.blur_kernel_size,
            self.blur_sigma,
            self.blur_sigma,
            [-math.pi, math.pi],
            noise_range=None,
        )
        img_lq = cv2.filter2D(img_gt, -1, kernel)
        # downsample
        scale = np.random.uniform(self.downsample_range[0], self.downsample_range[1])
        img_lq = cv2.resize(
            img_lq, (int(w // scale), int(h // scale)), interpolation=cv2.INTER_LINEAR
        )
        # noise
        if self.noise_range is not None:
            img_lq = random_add_gaussian_noise(img_lq, self.noise_range)
        # jpeg compression
        if self.jpeg_range is not None:
            img_lq = random_add_jpg_compression(img_lq, self.jpeg_range)

        # resize to original size
        img_lq = cv2.resize(img_lq, (w, h), interpolation=cv2.INTER_LINEAR)

        # BGR to RGB, [-1, 1]
        gt = (img_gt[..., ::-1] * 2 - 1).astype(np.float32)
        # BGR to RGB, [0, 1]
        lq = img_lq[..., ::-1].astype(np.float32)

        prompt = ""

        return gt, lq, prompt

    def __len__(self) -> int:
        return len(self.image_list)