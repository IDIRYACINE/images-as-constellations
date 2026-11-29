from torch.utils.data import WeightedRandomSampler
from collections import Counter
import numpy as np
import torch


def create_weighted_sampler(dataset, mode: str = 'inverse', max_weight: float = 10.0) -> WeightedRandomSampler:
    labels = np.array([s[1] for s in dataset.reader.samples])
    class_counts = np.bincount(labels)

    if mode == 'inverse':
     class_weights = 1.0 / np.sqrt(class_counts + 1e-6)
    elif mode == 'balance':
        class_weights = class_counts.max() / (class_counts + 1e-6)

    sample_weights = class_weights[labels]
    sample_weights = np.clip(sample_weights, 0, max_weight)
    sample_weights_tensor = torch.from_numpy(sample_weights).float()

    preview_sampler = WeightedRandomSampler(
        weights=sample_weights_tensor,
        num_samples=len(sample_weights),
        replacement=True,
    )
    sampled_labels  = [labels[i].item() for i in list(preview_sampler)]
    raw_counts      = {int(k): int(v) for k, v in sorted(Counter(labels.tolist()).items())}
    sampled_counts  = {int(k): int(v) for k, v in sorted(Counter(sampled_labels).items())}
    class_w_display = {int(i): round(float(class_weights[i]), 6) for i in range(len(class_counts))}

    print(f"[Sampler] mode={mode}")
    print(f"[Sampler] class weights:        {class_w_display}")
    print(f"[Sampler] raw distribution:     {raw_counts}")
    print(f"[Sampler] sampled distribution: {sampled_counts}")

    return WeightedRandomSampler(
        weights=sample_weights_tensor,
        num_samples=len(sample_weights),
        replacement=True,
    )
