# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# pylint: disable=missing-module-docstring


def log(msg):
    print(f"[INFO] {msg}")


def get_deterministic_sample(dataset, num_samples, samples_per_job=None):
    """
    Return a DataLoader over `num_samples` samples spread evenly across `dataset`.

    Replaces the helper qai-hub-models removed in 0.68.0. Its replacement,
    `BaseDataset.get_dataloader`, derives the sampling stride from the batch size and
    picks consecutive samples when `samples_per_job` is small. Selecting the samples
    as one batch of `num_samples` keeps them spread across the dataset regardless of
    `samples_per_job`, and still applies dataset-specific `eval_order` overrides
    (e.g. COCO keypoints keeping all crops of an image together).
    """
    # pylint: disable=import-outside-toplevel
    from torch.utils.data import DataLoader, Subset

    num_samples = min(num_samples, len(dataset))
    indices = dataset.eval_order(num_samples, num_samples)
    return DataLoader(
        Subset(dataset, indices),
        batch_size=samples_per_job or num_samples,
        collate_fn=dataset.collate_fn,
    )
