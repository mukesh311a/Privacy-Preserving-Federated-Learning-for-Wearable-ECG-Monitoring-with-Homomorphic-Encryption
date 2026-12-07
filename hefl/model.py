import torch
import torch.nn as nn
import torch.nn.functional as F


class BeatNet(nn.Module):
    def __init__(self, num_classes=4, rr_dim=4, width=16):
        super().__init__()
        w = width
        self.c1 = nn.Conv1d(1, w, 7, padding=3)
        self.n1 = nn.GroupNorm(4, w)
        self.c2 = nn.Conv1d(w, 2 * w, 5, padding=2)
        self.n2 = nn.GroupNorm(4, 2 * w)
        self.c3 = nn.Conv1d(2 * w, 2 * w, 3, padding=1)
        self.n3 = nn.GroupNorm(4, 2 * w)
        self.fc1 = nn.Linear(4 * w + rr_dim, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x, rr):
        h = F.max_pool1d(F.relu(self.n1(self.c1(x))), 2)
        h = F.max_pool1d(F.relu(self.n2(self.c2(h))), 2)
        h = F.relu(self.n3(self.c3(h)))
        h = torch.cat([h.mean(dim=2), h.amax(dim=2), rr], dim=1)
        return self.fc2(F.relu(self.fc1(h)))


def num_params(model):
    return sum(p.numel() for p in model.parameters())


def flat_params(model):
    return torch.cat([p.data.reshape(-1) for p in model.parameters()])


def set_flat_params(model, flat):
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[i:i + n].view_as(p))
        i += n
