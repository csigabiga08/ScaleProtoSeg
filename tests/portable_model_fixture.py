"""Small picklable prototype model for subprocess integration tests."""

import torch


class FixtureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("prototype_class_identity", torch.nn.functional.one_hot(torch.tensor([1]), 21))
        self.epsilon = 0.0001

    def prototype_distances(self, image):
        return torch.tensor([[[[0.1, 10.0], [10.0, 10.0]]]], device=image.device)
