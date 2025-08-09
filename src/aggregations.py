import torch


def mean(tensor: torch.Tensor):
    return tensor.mean(dim=0)


def median(tensor: torch.median):
    return tensor.median(dim=0).values


aggregations = {"mean": mean, "median": median}


def get_aggregation(name: str):
    return aggregations[name]
