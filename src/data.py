import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split


class FederatedLearningDataset:
    class PartitionedDataset:
        def __init__(self, indexes, dataset):
            self.indexes = indexes
            self.base_dataset = dataset

        def __getitem__(self, idx):
            return self.base_dataset[idx]

        def __len__(self):
            return len(self.indexes)

    def __init__(self, dataset, n_parts, create_val, classes_per_part, seed=42):
        self.base_dataset = dataset
        self.n_parts = n_parts
        self.create_val = create_val

        self.indexes, self.val_indexes = split_noniid(
            dataset.targets, create_val, n_parts, classes_per_part, seed=seed
        )

    def get_partition(self, idx):
        if self.create_val:
            train, val = self.indexes[idx]
            return self.PartitionedDataset(
                train, self.base_dataset
            ), self.PartitionedDataset(val, self.base_dataset)
        else:
            indexes = self.indexes[idx]
            return self.PartitionedDataset(indexes, self.base_dataset)

    def get_validation_dataset(self):
        return self.PartitionedDataset(self.val_indexes, self.base_dataset)


def split_iid(labels, create_val, n_parts):
    indexes = torch.arange(labels.shape[0])

    train_indexes, val_indexes = train_test_split(
        indexes, test_size=0.1, stratify=labels
    )

    kfold = StratifiedKFold(
        n_splits=n_parts,
        shuffle=True,
        random_state=42,
    )

    indexes = []

    for train_indexes, val_indexes in kfold.split(
        X=torch.arange(train_indexes.shape[0]), y=labels[train_indexes]
    ):
        train_indexes = torch.from_numpy(train_indexes)
        val_indexes = torch.from_numpy(val_indexes)
        if create_val:
            indexes.append((train_indexes, val_indexes))
        else:
            indexes.append((torch.cat((train_indexes, val_indexes), dim=0)))

    return indexes, val_indexes


def split_noniid(labels, create_val, n_parts, class_part, seed=42):
    """
    Split dataset indices into non-IID parts using a Dirichlet distribution.

    Args:
        dataset: a torchvision dataset with targets attribute
        num_parts: number of partitions (clients)
        alpha: Dirichlet concentration parameter (smaller => more skew)
        seed: random seed for reproducibility

    Returns:
        dict mapping part_id to list of sample indices
    """

    rng = np.random.default_rng(seed=seed)

    train_indexes, val_indexes = train_test_split(
        torch.arange(labels.shape[0]), test_size=0.1, stratify=labels
    )

    labels = labels[train_indexes].clone()

    # Collect indices by class
    classes = np.unique(labels)
    num_classes = len(classes)

    class_indices = [np.where(labels == i)[0] for i in range(num_classes)]

    ind = np.array(
        [np.random.choice(classes, class_part, replace=False) for _ in range(n_parts)]
    )
    proportions = np.eye(num_classes)[ind].sum(axis=1).T

    proportions = proportions / proportions.sum(axis=1, keepdims=True)
    # Allocate
    client_indices = [[] for i in range(n_parts)]
    for c in range(num_classes):
        # shuffle class indices
        idx_c = class_indices[c].copy()
        rng.shuffle(idx_c)
        # split according to proportions
        splits = (proportions[c] * len(idx_c)).astype(int)
        # adjust rounding error

        non_zero_index = np.arange(len(splits))[splits != 0]

        idx_min_nonzero = non_zero_index[np.argmin(splits[non_zero_index])]

        splits[idx_min_nonzero] += len(idx_c) - splits.sum()

        start = 0
        for client_id, count in enumerate(splits):
            client_indices[client_id] += idx_c[start : start + count].tolist()
            start += count

    indices = []

    for index in client_indices:
        indexes = torch.tensor(index).long()

        if create_val:
            indices.append(train_test_split(index, stratify=labels[indexes]))
        else:
            indices.append(index)

    return indices, val_indexes
