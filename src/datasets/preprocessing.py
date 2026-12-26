"""One preprocessing pipeline for training, evaluation, inference and demo."""
import torch
from torchvision import transforms

from src.datasets.shirt_dataset import LetterboxResize

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def eval_transform(size=224):
    return transforms.Compose([
        LetterboxResize(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def train_transform(size=224):
    # Appearance changes only. Flips, rotations or crops would change the true pose.
    return transforms.Compose([
        LetterboxResize(size),
        transforms.ColorJitter(brightness=0.5, contrast=0.5),
        transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 2.0))], p=0.3),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x + 0.05 * torch.rand(1) * torch.randn_like(x)).clamp(0, 1)),
        transforms.Normalize(MEAN, STD),
    ])
