"""Pretrained weight locations. No torch import, so the controller can use it."""


def microscopynet_url(encoder: str, kind: str) -> str:
    """Weight URL, following pretrained_microscopy_models.util (NASA, MIT license)."""
    if encoder == "resnext101_32x8d":
        return ("https://nasa-public-data.s3.amazonaws.com/microscopy_segmentation_models/"
                "resnext101_pretrained_microscopynet_v1.0.pth.tar")
    version = "1.1" if (encoder, kind) == ("resnet50", "micronet") else "1.0"
    name = {"micronet": "microscopynet", "image-micronet": "imagenet-microscopynet"}[kind]
    return ("https://nasa-public-data.s3.amazonaws.com/microscopy_segmentation_models/"
            f"{encoder}_pretrained_{name}_v{version}.pth.tar")
