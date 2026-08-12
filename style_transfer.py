"""
Neural Style Transfer using a pretrained VGG19 (Gatys et al., 2015)

Usage:
    python style_transfer.py --content content.jpg --style style.jpg --output out.jpg

Requires: torch, torchvision, pillow
    pip install torch torchvision pillow
"""

import argparse
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet normalization stats (VGG was trained with these)
MEAN = torch.tensor([0.485, 0.456, 0.406]).to(device)
STD = torch.tensor([0.229, 0.224, 0.225]).to(device)

IMG_SIZE = 512 if torch.cuda.is_available() else 256


# ---------------------------------------------------------------------------
# Image loading / saving
# ---------------------------------------------------------------------------
def load_image(path, size=IMG_SIZE):
    image = Image.open(path).convert("RGB")
    loader = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    return loader(image).unsqueeze(0).to(device, torch.float)


def save_image(tensor, path):
    image = tensor.cpu().clone().squeeze(0).clamp(0, 1)
    image = transforms.ToPILImage()(image)
    image.save(path)


# ---------------------------------------------------------------------------
# Loss layers
# ---------------------------------------------------------------------------
class Normalization(nn.Module):
    """Wraps the network's input so we can normalize inside the model graph."""
    def __init__(self, mean, std):
        super().__init__()
        self.mean = mean.view(-1, 1, 1)
        self.std = std.view(-1, 1, 1)

    def forward(self, img):
        return (img - self.mean) / self.std


class ContentLoss(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target.detach()

    def forward(self, x):
        self.loss = nn.functional.mse_loss(x, self.target)
        return x


def gram_matrix(x):
    b, c, h, w = x.size()
    features = x.view(b * c, h * w)
    G = torch.mm(features, features.t())
    return G.div(b * c * h * w)


class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()

    def forward(self, x):
        G = gram_matrix(x)
        self.loss = nn.functional.mse_loss(G, self.target)
        return x


# ---------------------------------------------------------------------------
# Build the model with loss layers spliced in
# ---------------------------------------------------------------------------
CONTENT_LAYERS = ["conv_4"]
STYLE_LAYERS = ["conv_1", "conv_2", "conv_3", "conv_4", "conv_5"]


def build_model_and_losses(content_img, style_img):
    vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()
    for p in vgg.parameters():
        p.requires_grad_(False)

    normalization = Normalization(MEAN, STD)
    model = nn.Sequential(normalization)

    content_losses, style_losses = [], []
    i = 0
    for layer in vgg.children():
        if isinstance(layer, nn.Conv2d):
            i += 1
            name = f"conv_{i}"
        elif isinstance(layer, nn.ReLU):
            name = f"relu_{i}"
            layer = nn.ReLU(inplace=False)  # in-place breaks the loss layers
        elif isinstance(layer, nn.MaxPool2d):
            name = f"pool_{i}"
        elif isinstance(layer, nn.BatchNorm2d):
            name = f"bn_{i}"
        else:
            continue

        model.add_module(name, layer)

        if name in CONTENT_LAYERS:
            target = model(content_img).detach()
            loss = ContentLoss(target)
            model.add_module(f"content_loss_{i}", loss)
            content_losses.append(loss)

        if name in STYLE_LAYERS:
            target_feature = model(style_img).detach()
            loss = StyleLoss(target_feature)
            model.add_module(f"style_loss_{i}", loss)
            style_losses.append(loss)

        if len(content_losses) == len(CONTENT_LAYERS) and len(style_losses) == len(STYLE_LAYERS):
            break

    # trim off layers after the last loss we need
    for j in range(len(model) - 1, -1, -1):
        if isinstance(model[j], (ContentLoss, StyleLoss)):
            break
    model = model[: j + 1]

    return model, content_losses, style_losses


# ---------------------------------------------------------------------------
# Run style transfer
# ---------------------------------------------------------------------------
def run_style_transfer(content_img, style_img, input_img,
                        num_steps=300, style_weight=1e6, content_weight=1):
    model, content_losses, style_losses = build_model_and_losses(content_img, style_img)
    optimizer = optim.LBFGS([input_img.requires_grad_()])

    print("Optimizing...")
    step = [0]
    while step[0] <= num_steps:

        def closure():
            with torch.no_grad():
                input_img.clamp_(0, 1)

            optimizer.zero_grad()
            model(input_img)

            style_score = sum(sl.loss for sl in style_losses)
            content_score = sum(cl.loss for cl in content_losses)
            loss = style_weight * style_score + content_weight * content_score
            loss.backward()

            step[0] += 1
            if step[0] % 50 == 0:
                print(f"step {step[0]:4d}  style: {style_score.item():.4f}  "
                      f"content: {content_score.item():.4f}")

            return loss

        optimizer.step(closure)

    with torch.no_grad():
        input_img.clamp_(0, 1)

    return input_img


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--content", required=True)
    parser.add_argument("--style", required=True)
    parser.add_argument("--output", default="output.jpg")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--style-weight", type=float, default=1e6)
    parser.add_argument("--content-weight", type=float, default=1)
    args = parser.parse_args()

    content_img = load_image(args.content)
    style_img = load_image(args.style)
    input_img = content_img.clone()  # start from the content image

    output = run_style_transfer(
        content_img, style_img, input_img,
        num_steps=args.steps,
        style_weight=args.style_weight,
        content_weight=args.content_weight,
    )
    save_image(output, args.output)
    print(f"Saved to {args.output}")