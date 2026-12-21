"""GRIP classifier loading and sequence inference."""

from .checkpoints import load_weights
from .inference import _evaluation_batch, _scalar_outputs, load_config


def load_classifier(
    checkpoint_path,
    *,
    sha256,
    profile,
    config_path=None,
    state_dict_key=None,
    device="cpu",
):
    """Load a classifier with the specified normalization profile in evaluation mode."""
    from .model.classifier import ClassifierModel

    config = load_config(config_path)
    model = ClassifierModel(config, profile=profile)
    load_weights(model, checkpoint_path, sha256=sha256, state_dict_key=state_dict_key)
    model.to(device).eval()
    return model, config


def classify_record(model, record, config):
    """Return the logit and sigmoid score for one record."""
    import torch

    from .model.classifier import ClassifierModel

    if not isinstance(model, ClassifierModel):
        raise TypeError("model must be a loaded ClassifierModel")
    batch = _evaluation_batch(model, record, config)
    with torch.inference_mode():
        outputs = model(batch)
    return _scalar_outputs(outputs, ("logit", "score"))
