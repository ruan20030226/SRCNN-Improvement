"""Six-block variant of the experimental multi-scale Sobel-gated model."""
from improved_srcnn import QualityBlock, QualityGate, QualitySRCNN


def make_deeper_model():
    """Construct the architecture for the saved six-block checkpoint."""
    model = QualityGate(QualitySRCNN())
    for _ in range(3):
        model.base.blocks.append(QualityBlock())
    return model
