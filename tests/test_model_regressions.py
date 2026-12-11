from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from model_adapters import predict_gdf
from pose_estimator import PoseCNN, load_image, load_saved_model


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_cnn_loader_converts_color_images_to_grayscale(mode):
    image = BytesIO()
    color = (255, 0, 0) if mode == "RGB" else (255, 0, 0, 255)
    Image.new(mode, (4, 3), color).save(image, format="PNG")
    image.seek(0)

    loaded = load_image(image, image_size=(2, 3))

    assert tuple(loaded.shape) == (1, 1, 2, 3)
    np.testing.assert_allclose(loaded.numpy(), 76 / 255)


@pytest.mark.parametrize("horizon", [1, 10])
def test_gdf_preserves_constant_positions(horizon):
    position = np.array([0.0, 1.0, -2.5])
    history = np.repeat(position[None, :], 10, axis=0)

    forecast = predict_gdf(history, horizon, 5)

    np.testing.assert_allclose(forecast, position, rtol=0, atol=1e-12)


def test_loading_settings_from_earlier_pose_checkpoint_preserves_predictions():
    import torch

    settings = {"num_blocks": 1, "pool_size": (1, 1)}
    original = PoseCNN(**settings, num_filters=16, hidden_size=None, normalize_input=False)
    checkpoint = BytesIO()
    torch.save({"weights": original.state_dict(), "model_settings": settings}, checkpoint)
    checkpoint.seek(0)
    loaded, _ = load_saved_model(checkpoint)
    images = torch.ones((1, 1, 16, 16))
    torch.testing.assert_close(loaded(images), original(images))
