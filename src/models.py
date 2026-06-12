import torch
from torch import nn


class SegmentationModelWrapper(nn.Module):
    def __init__(self, model, family):
        super().__init__()
        self.model = model
        self.family = family

    def forward(self, images):
        if self.family == "segformer":
            return self.model(pixel_values=images).logits
        return self.model(images)


def get_segformer(num_labels: int = 6, model_name: str = "nvidia/segformer-b5-finetuned-ade-640-640"):
    from transformers import SegformerForSemanticSegmentation

    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )
    return SegmentationModelWrapper(model, "segformer")


def get_smp_model(arch: str = "unet", encoder_name: str = "resnet34", num_classes: int = 6, pretrained_encoder: bool = True):
    import segmentation_models_pytorch as smp

    arch = arch.lower()
    if arch == "unet":
        model = smp.Unet(encoder_name=encoder_name, in_channels=3, classes=num_classes, encoder_weights="imagenet" if pretrained_encoder else None)
    elif arch in ("deeplabv3+", "deeplabv3plus", "deeplab"):
        model = smp.DeepLabV3Plus(encoder_name=encoder_name, in_channels=3, classes=num_classes, encoder_weights="imagenet" if pretrained_encoder else None)
    else:
        raise ValueError(f"Unsupported SMP architecture: {arch}")

    return SegmentationModelWrapper(model, "smp")


def get_mask2former_stub():
    raise NotImplementedError("Mask2Former requires detectron2 / official implementation. See docs for setup instructions.")


def build_model(architecture="segformer-b5", num_classes=6, encoder_name="resnet34", pretrained_encoder=True):
    architecture = architecture.lower()
    if architecture in ("segformer", "segformer-b5", "b5"):
        return get_segformer(num_classes)
    if architecture in ("unet", "u-net"):
        return get_smp_model("unet", encoder_name, num_classes, pretrained_encoder)
    if architecture in ("deeplabv3+", "deeplabv3plus", "deeplab"):
        return get_smp_model("deeplabv3plus", encoder_name, num_classes, pretrained_encoder)
    if architecture == "mask2former":
        return get_mask2former_stub()
    raise ValueError(f"Unsupported architecture: {architecture}")
