from collections import OrderedDict
from copy import deepcopy
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.aggregations import get_aggregation
from src.client import Client


def state_dict_cosine_similarity(state_dict1, state_dict2):
    keys = state_dict1.keys()

    assert state_dict2.keys() == keys
    vec1_parts = [state_dict1[key].flatten() for key in keys]
    vec1 = torch.cat(vec1_parts)

    # Get batch size from state_dict2
    batch_size = state_dict2[list(keys)[0]].shape[0]

    # Process each item in the batch
    batch_vectors = []
    for i in range(batch_size):
        # Flatten state_dict2 for this batch item
        parts = [state_dict2[key][i].flatten() for key in keys]
        batch_vectors.append(torch.cat(parts))

    # Stack all batch vectors into a matrix
    batch_matrix = torch.stack(batch_vectors)

    # Compute cosine similarities
    similarities = F.cosine_similarity(vec1.unsqueeze(0), batch_matrix, dim=1)
    return similarities


def zero_parameters(torch_params: Iterator[torch.Tensor]):
    for param in torch_params:
        param.zero_()


def ema_update(
    left: OrderedDict[str, torch.Tensor],
    right: OrderedDict[str, torch.Tensor],
    beta: float,
):
    keys = right.keys()
    assert left.keys() == right.keys()

    with torch.no_grad():
        for key in keys:
            left[key].mul_(1 - beta)
            left[key].add_(right[key] * beta)


def aggregate_state_dict(messages: OrderedDict[str, torch.Tensor], agg_fn):
    result = OrderedDict()

    for key in messages.keys():
        result[key] = agg_fn(messages[key])

    return result


class ServerApp:
    def __init__(
        self,
        global_net: nn.Module,
        aggregation: str,
        val_data: Any,
        eta: float = 0.01,
        device="cuda",
        aggregate_resilence: bool = True,
    ):
        self.clients = []
        self.val_data = DataLoader(val_data, batch_size=32)
        self.aggregate_fn = get_aggregation(aggregation)
        self.global_net = deepcopy(global_net).to(device)
        self.eta = eta
        self.device = device
        self._res_aggr = aggregate_resilence

    def _init_messages(self):
        self.messages = OrderedDict()
        client_number = len(self.clients)
        for key, param in self.global_net.named_parameters():
            self.messages[key] = torch.empty(
                (client_number,) + param.shape, device=self.device
            )

    def add_client(self, client: Client):
        self.clients.append(client)
        client.recieve_model(self.global_net.state_dict())

    def iterate(self):
        self._init_messages()

        for idx, client in enumerate(self.clients):
            client.recieve_model(self.global_net.state_dict())
            client.fit()
            self.recieve_message(idx, client)

        update = aggregate_state_dict(self.messages, self.aggregate_fn)
        self.apply_update(update)

    def recieve_message(self, idx, client):
        message = client.send_message()

        for key, tensor in zip(self.messages.keys(), message.values()):
            self.messages[key][idx] = tensor

    def apply_update(self, updated_state_dict):
        global_dict = OrderedDict(self.global_net.named_parameters())

        assert global_dict.keys() == updated_state_dict.keys()
        with torch.no_grad():
            for key in global_dict.keys():
                global_dict[key].sub_(self.eta * updated_state_dict[key])

    def evaluate(self):
        correct_items = 0
        all_items = 0
        with torch.no_grad():
            for X, y in self.val_data:
                X, y = X.to(self.device), y.to(self.device)
                y_pred: torch.Tensor = self.global_net(X)
                correct_items += (y_pred.argmax(dim=-1) == y).sum()
                all_items += y_pred.shape[0]

        return {"accuracy": (correct_items / all_items).cpu().item()}
