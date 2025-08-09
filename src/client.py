from copy import deepcopy
from typing import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as opt
from torch.utils.data import DataLoader


def identity(x):
    return x


class RandomIndexDataset:
    def __init__(self, dataset, random_state=42):
        self.dataset = dataset
        self.indexes = torch.arange(len(dataset))
        self.rng = np.random.default_rng(random_state)

    def __iter__(self):
        index = self.rng.choice(self.indexes)
        return self.dataset[index]

    def __len__(self):
        return 100000

    def __getitem__(self, idx):
        return self.__iter__()


class Client:
    def __init__(
        self,
        net: nn.Module,
        criterion,
        train_dataset,
        val_dataset=None,
        momentum: float = 0.99,
        lr: float = 0.001,
        local_iterations=1,
        device="cuda",
        manipulate_data=identity,
        manipulate_message=identity,
        manipulate_eval=identity,
        accuracy_threshold=0.05,
    ):
        self.net = deepcopy(net).to(device=device)
        self.device = device
        self.train_data = iter(
            DataLoader(
                RandomIndexDataset(train_dataset),
                batch_size=32,
                shuffle=False,
            )
        )

        self.val_data = (
            DataLoader(val_dataset, batch_size=32, shuffle=True)
            if val_dataset is not None
            else None
        )
        self.critetion = criterion
        self.optimizer = opt.SGD(self.net.parameters(), lr=lr, momentum=momentum)
        self.local_iterations = local_iterations

        self.manipulate_data = manipulate_data
        self.manipulate_message = manipulate_message
        self.manipulate_eval = manipulate_eval

        self._previous_eval_result = 0.0
        self._eval_result = 0.0
        self.eps = accuracy_threshold

    def recieve_model(self, state_dict: OrderedDict[str, torch.Tensor]):
        self.net.load_state_dict(state_dict)

    def send_message(self):
        ordered_dict = OrderedDict()
        keys = self.net.state_dict().keys()

        for i, key in enumerate(keys):
            ordered_dict[key] = self.optimizer.state_dict()["state"][i][
                "momentum_buffer"
            ].clone()

        return self.manipulate_message(ordered_dict)

    def fit(self):
        iterator = iter(self.train_data)
        for _ in range(self.local_iterations):
            self.optimizer.zero_grad()
            x_batch, y_batch = next(iterator)
            x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
            x_batch, y_batch = self.manipulate_data((x_batch, y_batch))
            y_pred = self.net(x_batch)
            loss = self.critetion(y_pred, y_batch)

            loss.backward()
            self.optimizer.step()

    def evaluate(self):
        if self.val_data is None:
            return
        else:
            correct_items = 0
            all_items = 0
            with torch.no_grad():
                for X, y in self.val_data:
                    X, y = X.to(self.device), y.to(self.device)
                    y_pred: torch.Tensor = self.net(X)
                    correct_items += (y_pred.argmax(dim=1) == y).sum()
                    all_items += y_pred.shape[0]

        self._eval_result = (correct_items / all_items).cpu().item()

    def compare_update(self):
        return self.manipulate_eval(
            int(self._eval_result - self._previous_eval_result > -self.eps)
        )
