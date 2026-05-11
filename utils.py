import cv2
import torch
import numpy as np
from torchvision import transforms
from sklearn.metrics.pairwise import cosine_similarity


transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    img = transform(img)
    return img.unsqueeze(0)


def compute_similarity(embedding1, embedding2):
    emb1 = embedding1.detach().cpu().numpy()
    emb2 = embedding2.detach().cpu().numpy()
    return cosine_similarity(emb1, emb2)[0][0]
