import random
from torch.utils.data import Dataset, Subset
from typing import Tuple

from .SSLCodeformer import CodeformerDataset


import math
import cv2
import numpy as np

from .degradation import random_add_gaussian_noise




class LabeledCodeformerDataset(Dataset):
    """Returns (gt, lq)"""

    def __init__(self, base_dataset: Dataset, indices):
        self.base_dataset = base_dataset
        self.indices = indices

    def __getitem__(self, idx):
        return self.base_dataset[self.indices[idx]]

    def __len__(self):
        return len(self.indices)


class UnlabeledCodeformerDataset(Dataset):
    """
    Returns (lq_weak, lq_strong) using blur only
    """

    def __init__(
        self,
        base_dataset,
        indices,
        weak_noise_range: list = [0, 3],
        strong_noise_range: list = [10, 15],
        blur_kernel_size=41,
    ):
        self.base_dataset = base_dataset
        self.indices = indices
        self.weak_noise_range = weak_noise_range
        self.strong_noise_range = strong_noise_range
        self.blur_kernel_size = blur_kernel_size


    def __getitem__(self, idx):
        index = self.indices[idx]

        # unknown degradation ONCE
        gt, lq, prompt = self.base_dataset[index]

        # weak known blur
        lq_weak = random_add_gaussian_noise(
            lq,
            self.weak_noise_range   
        )

        # strong known blur
        lq_strong = random_add_gaussian_noise(
            lq,
            self.strong_noise_range   
        )


        return gt, lq, lq_weak, lq_strong, prompt

    def __len__(self):
        return len(self.indices)


def create_ssl_datasets(
    dataset_dir: str,
    ssl_ratio: float,
    weak_noise_range: list = [0, 3],
    strong_noise_range: list = [10, 15],
    *,
    seed: int = 42,
    **codeformer_kwargs
) -> Tuple[Dataset, Dataset]:
    """
    Args:
        dataset_dir: path to CodeFormer dataset
        ssl_ratio: fraction of labeled data (e.g. 0.5)
        seed: random seed
        codeformer_kwargs: all CodeformerDataset args

    Returns:
        labeled_dataset, unlabeled_dataset
    """

    assert 0.0 < ssl_ratio <= 1.0, "ssl_ratio must be in (0, 1)"

    # Base dataset (shared)
    base_dataset = CodeformerDataset(
        dataset_dir=dataset_dir,
        **codeformer_kwargs
    )

    num_samples = len(base_dataset)
    indices = list(range(num_samples))

    random.seed(seed)
    random.shuffle(indices)

    num_labeled = int(num_samples * ssl_ratio)

    labeled_indices = indices[:num_labeled]
    unlabeled_indices = indices[num_labeled:]

    labeled_dataset = LabeledCodeformerDataset(
        base_dataset, 
        labeled_indices
    )

    unlabeled_dataset = UnlabeledCodeformerDataset(
        base_dataset, 
        unlabeled_indices,
        weak_noise_range=weak_noise_range,
        strong_noise_range=strong_noise_range,
        blur_kernel_size=base_dataset.blur_kernel_size,
    )

    print(f"[INFO] Total images: {num_samples}")
    print(f"[INFO] Labeled: {len(labeled_dataset)}")
    print(f"[INFO] Unlabeled: {len(unlabeled_dataset)}")

    return labeled_dataset, unlabeled_dataset
