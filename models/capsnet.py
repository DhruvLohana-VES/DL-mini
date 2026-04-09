import torch
import torch.nn as nn
import torch.nn.functional as F


def squash(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Squash non-linearity used in capsule networks."""
    squared_norm = (x * x).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1.0 + squared_norm)
    return scale * x / torch.sqrt(squared_norm + eps)


class PrimaryCapsules(nn.Module):
    """Convolutional layer reshaped into a set of capsules."""

    def __init__(
        self,
        in_channels: int,
        num_capsules: int,
        capsule_dim: int,
        kernel_size: int,
        stride: int,
    ) -> None:
        super().__init__()
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        self.conv = nn.Conv2d(
            in_channels,
            num_capsules * capsule_dim,
            kernel_size=kernel_size,
            stride=stride,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        batch_size, _, h, w = out.shape
        out = out.view(batch_size, self.num_capsules, self.capsule_dim, h, w)
        out = out.permute(0, 3, 4, 1, 2).contiguous()
        out = out.view(batch_size, -1, self.capsule_dim)
        return squash(out)


class FaceCapsules(nn.Module):
    """Class-level capsules with dynamic routing by agreement."""

    def __init__(
        self,
        num_routes: int,
        in_dim: int,
        num_capsules: int,
        out_dim: int,
        routing_iters: int = 3,
    ) -> None:
        super().__init__()
        self.num_routes = num_routes
        self.num_capsules = num_capsules
        self.out_dim = out_dim
        self.routing_iters = routing_iters

        self.W = nn.Parameter(
            0.01 * torch.randn(1, num_routes, num_capsules, out_dim, in_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        x = x.unsqueeze(2).unsqueeze(-1)
        W = self.W.expand(batch_size, -1, -1, -1, -1)
        u_hat = torch.matmul(W, x).squeeze(-1)

        b_ij = torch.zeros(
            batch_size,
            self.num_routes,
            self.num_capsules,
            device=x.device,
            dtype=x.dtype,
        )

        for i in range(self.routing_iters):
            c_ij = F.softmax(b_ij, dim=-1).unsqueeze(-1)
            s_j = (c_ij * u_hat).sum(dim=1)
            v_j = squash(s_j)

            if i < self.routing_iters - 1:
                agreement = (u_hat * v_j.unsqueeze(1)).sum(dim=-1)
                b_ij = b_ij + agreement

        return v_j


class CapsNet(nn.Module):
    """Capsule Network for face identity recognition."""

    def __init__(self, num_classes: int, routing_iters: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, stride=2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=5, stride=2)
        self.primary_caps = PrimaryCapsules(
            in_channels=128,
            num_capsules=16,
            capsule_dim=8,
            kernel_size=3,
            stride=2,
        )

        # For 64x64 images this yields 16 capsule grids of size 6x6 => 576 routes.
        self.face_caps = FaceCapsules(
            num_routes=16 * 6 * 6,
            in_dim=8,
            num_capsules=num_classes,
            out_dim=16,
            routing_iters=routing_iters,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.conv1(x), inplace=True)
        x = F.relu(self.conv2(x), inplace=True)
        primary = self.primary_caps(x)
        face_caps = self.face_caps(primary)
        class_scores = torch.linalg.norm(face_caps, dim=-1)
        return class_scores, face_caps


class MarginLoss(nn.Module):
    """Margin loss used to train class capsules."""

    def __init__(self, m_plus: float = 0.9, m_minus: float = 0.1, lambda_: float = 0.5):
        super().__init__()
        self.m_plus = m_plus
        self.m_minus = m_minus
        self.lambda_ = lambda_

    def forward(self, class_scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_one_hot = F.one_hot(target, num_classes=class_scores.size(1)).float()
        left = F.relu(self.m_plus - class_scores).pow(2)
        right = F.relu(class_scores - self.m_minus).pow(2)
        loss = target_one_hot * left + self.lambda_ * (1.0 - target_one_hot) * right
        return loss.sum(dim=1).mean()