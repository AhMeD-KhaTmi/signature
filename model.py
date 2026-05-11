import torch
import torch.nn as nn
import torchvision.models as models


class SignatureEmbeddingNet(nn.Module):
    def __init__(self):
        super(SignatureEmbeddingNet, self).__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.fc = nn.Linear(512, 128)

    def forward(self, x):
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def load_trained_model(checkpoint_path, device=None):
    """Load a trained checkpoint and return (model, threshold)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = SignatureEmbeddingNet().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    threshold = ckpt.get("threshold", 0.80)
    return model, threshold
