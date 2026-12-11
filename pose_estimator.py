"""Estimate a pose [x, y, z, qw, qx, qy, qz] from an image with a CNN."""

# Sources: NeuralNets_Participation_26Fa Notebook from class,
#          https://www.geeksforgeeks.org/python/working-images-python/,
#          https://www.geeksforgeeks.org/python/how-to-convert-images-to-numpy-array/,
#          https://docs.pytorch.org/docs/2.15/nn.html,
#          https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html
#          https://purl.stanford.edu/wv398fc4383

from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from data_loader import load_trajectory

MODEL_PATH = Path(__file__).resolve().parent / "pose_model.pt"
POSE_DIMS = 7  # x, y, z, qw, qx, qy, qz
MAX_PIXEL_VALUE = 255.0

loaded_models = {}


def load_image(image_path, image_size=(120, 192)):
    """Return one image as a tensor of shape (1, 1, height, width), values 0 to 1."""
    height, width = image_size
    with Image.open(image_path) as source:
        image = source.convert("L").resize((width, height))
        number_grid = (
            np.asarray(image, dtype=np.float32) / MAX_PIXEL_VALUE
        )  # shape (height, width)
    return torch.tensor(number_grid).reshape(
        1, 1, height, width
    )  # (batch, channels, height, width)


def load_dataset(
    frame_step=10,
    data_dir="shirtv1",
    trajectory="roe1",
    domain="synthetic",
    image_size=(120, 192),
):
    """Load evenly spaced frames and return images (N, 1, height, width) and poses (N, POSE_DIMS)."""
    frames, _ = load_trajectory(data_dir, trajectory, domain)
    frames = frames[::frame_step]
    x = torch.cat([load_image(f["image_path"], image_size) for f in frames])
    y = torch.tensor([f["pose"] for f in frames], dtype=torch.float32)
    return x, y


def load_speedplus(
    split="train",
    num_images=5000,
    data_dir="speedplusv2",
    image_size=(120, 192),
):
    """Load a random subset of SPEED+ synthetic images and poses, shaped like load_dataset."""
    folder = Path(data_dir) / "synthetic"
    with open(folder / f"{split}.json") as f:
        entries = json.load(
            f
        )  # list of {"filename", "r_Vo2To_vbs_true", "q_vbs2tango_true"}

    random.Random(0).shuffle(
        entries
    )  # poses are independent, so a random subset is fine
    entries = entries[:num_images]

    x = torch.cat(
        [
            load_image(folder / "images" / e["filename"], image_size).half()
            for e in entries
        ]
    )
    y = torch.tensor(
        [e["r_Vo2To_vbs_true"] + e["q_vbs2tango_true"] for e in entries],
        dtype=torch.float32,
    )  # [x, y, z, qw, qx, qy, qz]
    return x, y


def evaluate(x, y, model_path=MODEL_PATH):
    """Return the mean position error (m) and rotation error (deg) of a saved model."""
    model, saved = load_saved_model(model_path)
    guess = predict_poses(model, x, saved["pos_mean"], saved["pos_std"])
    return position_error_m(guess, y).mean().item(), rotation_error_deg(
        guess, y
    ).mean().item()


class PerImageNorm(nn.Module):
    """Give every image zero mean and unit spread, so brightness and contrast shifts matter less."""

    def forward(self, x):
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        return (x - mean) / (std + 1e-5)


class PoseCNN(nn.Module):
    """A CNN that maps one grayscale image to a pose (x, y, z, qw, qx, qy, qz)."""

    def __init__(
        self,
        num_filters=32,
        filter_growth=2,
        num_blocks=3,
        kernel_size=3,
        pool_size=(4, 6),
        activation_func=nn.ReLU,
        hidden_size=256,
        normalize_input=True,
    ):
        super().__init__()
        layers = []
        if normalize_input:
            layers.append(PerImageNorm())  # first layer, so it also runs at test time
        in_channels = 1
        out_channels = num_filters

        for _ in range(num_blocks):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, padding=1))
            layers.append(activation_func())
            layers.append(nn.MaxPool2d(2))  # halve height and width
            in_channels = out_channels
            out_channels = out_channels * filter_growth

        layers.append(
            nn.AdaptiveAvgPool2d(pool_size)
        )  # average each feature map down to a pool size grid
        layers.append(nn.Flatten())  # flatten for the linear layer
        flat_size = in_channels * pool_size[0] * pool_size[1]
        if hidden_size is None:
            layers.append(nn.Linear(flat_size, POSE_DIMS))  # the old head
        else:
            layers.append(nn.Linear(flat_size, hidden_size))
            layers.append(activation_func())
            layers.append(nn.Linear(hidden_size, POSE_DIMS))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        """Run a batch of images through the layers and return a batch of poses."""
        return self.layers(x)


def position_loss(guess_pose, true_pose, loss_func=F.mse_loss):
    """Loss on x, y, z (the first 3 numbers of the pose)."""
    return loss_func(guess_pose[:, :3], true_pose[:, :3])


def rotation_loss(guess_pose, true_pose):
    """Loss on the quaternion: 0 for the same rotation, larger for a bigger angle."""
    guess_q = F.normalize(guess_pose[:, 3:], dim=1)  # scale to length 1
    true_q = true_pose[:, 3:]

    dot = (guess_q * true_q).sum(dim=1).abs()  # q and -q are the same rotation
    return (1 - dot).mean()


def total_pose_loss(
    guess_pose,
    true_pose,
    position_loss_func=F.mse_loss,
    rotation_weight=1.0,
):
    """Return position loss + rotation loss for poses of shape (batch, POSE_DIMS)."""
    position = position_loss(guess_pose, true_pose, position_loss_func)
    rotation = rotation_loss(guess_pose, true_pose)
    return position + rotation_weight * rotation


def augment_images(images):
    """Randomly change brightness, contrast, blur and noise (the pose stays the same)."""
    batch = images.size(0)
    device = images.device

    contrast = 0.6 + 0.8 * torch.rand(batch, 1, 1, 1, device=device)  # 0.6 to 1.4
    brightness = 0.4 * (torch.rand(batch, 1, 1, 1, device=device) - 0.5)  # -0.2 to 0.2
    images = (images - 0.5) * contrast + 0.5 + brightness

    blurred = F.avg_pool2d(
        images, kernel_size=3, stride=1, padding=1, count_include_pad=False
    )  # 3x3 box blur
    use_blur = torch.rand(batch, 1, 1, 1, device=device) < 0.5  # blur half the images
    images = torch.where(use_blur, blurred, images)

    images = images + 0.03 * torch.randn_like(images)  # sensor-like noise
    return images.clamp(0.0, 1.0)


def train_model(
    model,
    x_train,
    y_train,
    epochs=100,
    batch_size=16,
    learning_rate=0.01,
    optimizer_class=torch.optim.Adam,
    rotation_weight=1.0,
    augment=False,
):
    """Train the model in place and print the average loss each epoch."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on", device)
    model.to(device)  # must happen before the optimizer is created
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(epochs * 0.75), int(epochs * 0.9)], gamma=0.1
    )  # cut the learning rate 10x at 75% and 90% of training

    for epoch in range(epochs):
        total_loss = 0.0
        for images, true_poses in train_loader:
            images = images.to(
                device
            ).float()  # move the batch to the GPU; half to float
            true_poses = true_poses.to(device)
            if augment:
                images = augment_images(images)
            prediction = model(images)  # forward pass
            loss = total_pose_loss(
                prediction, true_poses, rotation_weight=rotation_weight
            )  # compute loss

            optimizer.zero_grad()  # clear old gradients
            loss.backward()  # backward pass
            optimizer.step()  # update the weights

            total_loss += loss.item() * len(images)
        scheduler.step()
        print(f"Epoch {epoch + 1}/{epochs} - loss: {total_loss / len(x_train):.4f}")
    model.cpu()  # back to the CPU so the saved file loads on any machine


def train_and_save(
    x,
    y,
    path=MODEL_PATH,
    epochs=25,
    learning_rate=0.001,
    rotation_weight=1.0,
    pool_size=(4, 6),
    image_size=(120, 192),
    seed=0,
    num_blocks=3,
    hidden_size=256,
    num_filters=32,
    augment=True,
    normalize_input=True,
):
    """Train one model on all the frames and save it for estimate_pose."""
    pos_mean = y[:, :3].mean(dim=0)
    pos_std = y[:, :3].std(dim=0)
    y_scaled = y.clone()
    y_scaled[:, :3] = (y[:, :3] - pos_mean) / pos_std

    torch.manual_seed(seed)
    model = PoseCNN(
        num_filters=num_filters,
        pool_size=pool_size,
        num_blocks=num_blocks,
        hidden_size=hidden_size,
        normalize_input=normalize_input,
    )
    train_model(
        model,
        x,
        y_scaled,
        epochs=epochs,
        learning_rate=learning_rate,
        rotation_weight=rotation_weight,
        augment=augment,
    )

    torch.save(
        {
            "weights": model.state_dict(),
            "model_settings": {
                "num_filters": num_filters,
                "pool_size": pool_size,
                "num_blocks": num_blocks,
                "hidden_size": hidden_size,
                "normalize_input": normalize_input,
            },
            "image_size": image_size,
            "pos_mean": pos_mean,
            "pos_std": pos_std,
        },
        path,
    )
    return model, pos_mean, pos_std


def position_error_m(guess_pose, true_pose):
    """Distance in meters between guessed and true positions."""
    diff = guess_pose[:, :3] - true_pose[:, :3]
    return torch.linalg.norm(diff, dim=1)


def rotation_error_deg(guess_pose, true_pose):
    """Angle in degrees between guessed and true rotations, one number per image."""
    guess_q = F.normalize(guess_pose[:, 3:], dim=1)  # scale to length 1
    true_q = true_pose[:, 3:]

    dot = (guess_q * true_q).sum(dim=1)
    dot = dot.abs()  # q and -q are the same rotation
    dot = dot.clamp(max=1.0)  # rounding can push it just over 1

    angle_rad = 2 * torch.acos(dot)
    return torch.rad2deg(angle_rad)


def predict_poses(model, images, pos_mean, pos_std, batch_size=16):
    """Run the model on images and return poses with positions converted back to meters."""
    model.eval()
    with torch.inference_mode():
        guesses = []
        for start in range(0, images.size(0), batch_size):
            batch = images[start : start + batch_size]  # next batch_size images
            guesses.append(model(batch.float()))
        guess = torch.cat(guesses)

        position = guess[:, :3] * pos_std + pos_mean  # undo the standardizing
        quaternion = guess[:, 3:]
        return torch.cat([position, quaternion], dim=1)


def load_saved_model(model_path):
    """Return the trained model, plus the saved image size and position mean and standard deviation."""
    saved = torch.load(model_path, weights_only=True)
    model_settings = saved["model_settings"]
    if model_settings.keys() == {"pool_size", "num_blocks"}:
        # Earlier checkpoints stored only these two settings and used the original head.
        model_settings = dict(model_settings, num_filters=16, hidden_size=None, normalize_input=False)
    model = PoseCNN(**model_settings)
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, saved


def estimate_pose(image_path, model_path=MODEL_PATH):
    """Return [x, y, z, qw, qx, qy, qz] in meters with a unit quaternion."""
    if model_path not in loaded_models:
        loaded_models[model_path] = load_saved_model(model_path)
    model, saved = loaded_models[model_path]

    image = load_image(image_path, saved["image_size"])  # shape (1, 1, height, width)
    pose = predict_poses(model, image, saved["pos_mean"], saved["pos_std"])[
        0
    ]  # [0] = the only image

    quaternion = F.normalize(pose[3:], dim=0)  # scale to length 1
    if quaternion[0] < 0:  # q and -q are the same rotation, so keep w positive
        quaternion = -quaternion
    return torch.cat([pose[:3], quaternion]).numpy().astype(np.float64)


if __name__ == "__main__":
    x, y = load_speedplus("train", num_images=None)  # all ~50k images
    x_val, y_val = load_speedplus("validation", num_images=1000)
    train_and_save(x, y)  # saves pose_model.pt

    print("SPEED+ validation:", evaluate(x_val, y_val))
    for trajectory in ("roe1", "roe2"):  # SHIRT is test only
        for domain in ("synthetic", "lightbox"):
            x_t, y_t = load_dataset(trajectory=trajectory, domain=domain)
            print("SHIRT", trajectory, domain, evaluate(x_t, y_t))
