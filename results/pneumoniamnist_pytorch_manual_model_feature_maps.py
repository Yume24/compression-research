#!/usr/bin/env python
# coding: utf-8

# In[7]:


import numpy as np

from PIL import Image
import io

import torch
from torch import nn
from torch import optim
from torchvision import models

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import accuracy_score, f1_score


# In[8]:


torch.cuda.is_available()


# In[9]:


with np.load('pneumoniamnist_224.npz') as data:
    train_images = data['train_images'].astype('float32')
    val_images = data['val_images'].astype('float32')
    test_images = data['test_images'].astype('float32')
    train_labels = data['train_labels']
    val_labels = data['val_labels']
    test_labels = data['test_labels']

print("Data shapes:")
print(f"Train images: {train_images.shape}")
print(f"Val images: {val_images.shape}")
print(f"Test images: {test_images.shape}")
print(f"Train labels: {train_labels.shape}")
print(f"Val labels: {val_labels.shape}")
print(f"Test labels: {test_labels.shape}")


# In[10]:


def jpeg_compress(images, quality):
    compressed = []

    for img in images:
        img = img.astype(np.uint8).squeeze()
        pil_img = Image.fromarray(img)

        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG', quality=quality)
        buf.seek(0)

        compressed_img = np.array(Image.open(buf)).astype(np.float32) / 255.0
        compressed.append(compressed_img)

    return np.expand_dims(np.array(compressed), -1)


# In[11]:


def prepare_images(quality, images):
    if quality == "original":
        images_tensor = torch.from_numpy(images / 255.0).float().unsqueeze(-1)
    else:
        images_tensor = torch.from_numpy(jpeg_compress(images, quality=quality)).float()

    images_tensor = images_tensor.permute(0, 3, 1, 2)

    images_tensor = images_tensor.repeat(1, 3, 1, 1)

    # mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float).view(1, 3, 1, 1)
    # std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float).view(1, 3, 1, 1)
    #
    # images_tensor = (images_tensor - mean) / std

    return images_tensor


# In[12]:


def train_model(train_images, train_labels, quality, epochs = 10, model_name = "model.pcs", save = False):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  train_images_tensor = prepare_images(quality, train_images)
  train_labels_tensor = torch.tensor(train_labels, dtype=torch.float)

  model = nn.Sequential(
      nn.Conv2d(3, 32, 3, padding="same"),
      nn.BatchNorm2d(32),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(32, 64, 3, padding="same"),
      nn.BatchNorm2d(64),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(64, 128, 3, padding="same"),
      nn.BatchNorm2d(128),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(128, 256, 3, padding="same"),
      nn.BatchNorm2d(256),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.AdaptiveAvgPool2d((1, 1)),
      nn.Flatten(),

      nn.Linear(256, 64),
      nn.BatchNorm1d(64),
      nn.ReLU(),
      nn.Dropout(0.2),

      nn.Linear(64, 1)
  )

  model = model.to(device)

  criterion = nn.BCEWithLogitsLoss()
  optimizer = optim.Adam(model.parameters(), lr=.001)

  dataset = TensorDataset(train_images_tensor, train_labels_tensor)
  loader = DataLoader(dataset, batch_size=32, shuffle=True, pin_memory=True)
  model.train()

  for n in range(epochs):
    epoch_loss = 0.0
    num_of_batches = 0

    for images, labels in loader:
      predictions = model(images.to(device))
      loss = criterion(predictions, labels.to(device))
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()

      num_of_batches += 1
      epoch_loss += loss.item()

    avg_loss = epoch_loss / num_of_batches
    print(f"Epoch: {n + 1}, BCE Loss: {avg_loss}")

  if save:
    torch.save(model.state_dict(), model_name)

  return model


# In[13]:


def eval_model(model, test_images, test_labels, quality):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  dataset_test = TensorDataset(prepare_images(quality, test_images), torch.tensor(test_labels, dtype=torch.float))
  loader_test = DataLoader(dataset_test, batch_size=32, pin_memory=True)

  all_preds = []
  all_labels = []

  model.eval()
  with torch.no_grad():
    for images, labels in loader_test:
        images = images.to(device)
        probs = torch.sigmoid(model(images))
        preds = (probs > 0.5).int().cpu()
        all_preds.append(preds)
        all_labels.append(labels)

  all_preds = torch.cat(all_preds, dim=0).numpy()
  all_labels = torch.cat(all_labels, dim=0).numpy()

  accuracy = accuracy_score(all_labels, all_preds)
  f1 = f1_score(all_labels, all_preds)
  return { "accuracy": accuracy, "f1": f1}


# In[14]:


import matplotlib.pyplot as plt

def visualize_feature_maps(model, sample_image, quality, max_features=6):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    sample_image = prepare_images(quality, sample_image[np.newaxis, ...]).to(device)

    # Store activations
    activations = []
    def hook_fn(module, input, output):
        activations.append(output.detach().cpu())

    hooks = []
    for name, layer in model.named_children():
        if isinstance(layer, nn.Conv2d):
            hooks.append(layer.register_forward_hook(hook_fn))

    _ = model(sample_image)

    for h in hooks:
        h.remove()

    # Visualize first few conv layers
    for i, activation in enumerate(activations):
        num_features = activation.shape[1]
        fig, axes = plt.subplots(1, min(6, num_features), figsize=(12, 2.5))

        for j in range(min(6, num_features)):
          ax = axes[j]
          ax.imshow(activation[0, j, :, :], cmap='viridis')
          ax.axis('off')

        plt.suptitle(f"Feature Maps - Layer {i+1} - Quality {quality}")
    plt.tight_layout()
    plt.show()



# In[15]:


jpeg_qualities = ['original', 100, 80, 60, 40, 20, 10, 5, 1]
# jpeg_qualities = ['original']
runs = 10
results = {}

for train_quality in jpeg_qualities:
  model = train_model(train_images, train_labels, train_quality)
  visualize_feature_maps(model, test_images[0], train_quality)


# In[16]:


import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score

def fisher_separability(X, y, eps=1e-8):
    """Compute Fisher separability (J) for a layer's features X (N x C)."""
    classes = np.unique(y)
    mu = X.mean(axis=0)
    Sb, Sw = 0.0, 0.0
    for c in classes:
        Xc = X[y == c]
        mu_c = Xc.mean(axis=0)
        Sb += len(Xc) * np.sum((mu_c - mu)**2)
        Sw += np.sum((Xc - mu_c)**2)
    return Sb / (Sw + eps)

def high_frequency_energy(fm, device=None):
    """Compute Laplacian-based High-Frequency Energy (HFE) for a feature map tensor."""
    laplacian_kernel = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32)
    laplacian_kernel = laplacian_kernel.unsqueeze(0).unsqueeze(0)
    if device is not None:
        laplacian_kernel = laplacian_kernel.to(device)
    N,C,H,W = fm.shape
    conv = F.conv2d(fm.view(N*C,1,H,W), laplacian_kernel, padding=1)
    HFE = (conv**2).mean().item()
    return HFE

def sparsity_rate(fm, tau=1e-6):
    """Compute sparsity (fraction of near-zero activations) for a feature map tensor."""
    return (fm.abs() < tau).float().mean().item()

def compute_sar(feature_maps, labels, ref_maps=None,
                alpha=0.6, beta=0.0, gamma=0.4,
                lambda_=0.7, mu=0.3, eps=1e-8):
    """
    Compute SAR for a list of feature maps.

    Args:
        feature_maps (list of torch.Tensor): Each tensor is (N, C, H, W)
        labels (torch.Tensor or np.ndarray): Class labels (N,)
        ref_maps (list of torch.Tensor, optional): Reference maps for SSIM (same shape as feature_maps)
        alpha, beta, gamma: weights for IPS components
        lambda_, mu: weights for ADS components
        eps: numerical stability

    Returns:
        dict with:
            'SAR_layers': list of per-layer SAR
            'gSAR': global SAR (mean)
            'gSAR_harm': harmonic global SAR
    """
    device = feature_maps[0].device
    N = feature_maps[0].shape[0]
    y = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else np.array(labels)

    IPS_MI, IPS_J, IPS_SSIM = [], [], []
    ADS_HFE, ADS_Sparsity = [], []

    # Precompute IPS components
    for idx, fm in enumerate(feature_maps):
        # Global-average pooling
        pooled = fm.mean(dim=[2,3]).cpu().numpy()  # shape N x C_l

        # Linear-probe accuracy as MI proxy
        clf = LogisticRegression(max_iter=500).fit(pooled, y)
        acc = accuracy_score(y, clf.predict(pooled))
        IPS_MI.append(acc)

        # Fisher separability
        J = fisher_separability(pooled, y)
        IPS_J.append(J)

        # SSIM if reference is provided
        if ref_maps is not None:
            from skimage.metrics import structural_similarity as ssim
            ref_fm = ref_maps[idx]
            N, C, H, W = fm.shape
            ssim_vals = []
            for i in range(N):
                for c in range(C):
                    ssim_vals.append(ssim(fm[i,c].cpu().numpy(), ref_fm[i,c].cpu().numpy()))
            IPS_SSIM.append(np.mean(ssim_vals))
        else:
            IPS_SSIM.append(0.0)

        # Artifact terms
        HFE = high_frequency_energy(fm, device=device)
        ADS_HFE.append(HFE)
        sparsity = sparsity_rate(fm)
        ADS_Sparsity.append(sparsity)

    # Normalize IPS and ADS components
    IPS_MI = MinMaxScaler().fit_transform(np.array(IPS_MI).reshape(-1,1)).flatten()
    IPS_J = MinMaxScaler().fit_transform(np.array(IPS_J).reshape(-1,1)).flatten()
    if ref_maps is not None:
        IPS_SSIM = MinMaxScaler().fit_transform(np.array(IPS_SSIM).reshape(-1,1)).flatten()

    ADS_HFE = MinMaxScaler().fit_transform(np.array(ADS_HFE).reshape(-1,1)).flatten()
    ADS_Sparsity = MinMaxScaler().fit_transform(np.array(ADS_Sparsity).reshape(-1,1)).flatten()

    SAR_layers = []
    for i in range(len(feature_maps)):
        IPS = alpha*IPS_MI[i] + beta*IPS_SSIM[i] + gamma*IPS_J[i]
        ADS = lambda_*ADS_HFE[i] + mu*ADS_Sparsity[i]
        SAR_layers.append(IPS / (ADS + eps))

    gSAR = np.mean(SAR_layers)
    gSAR_harm = len(SAR_layers) / np.sum([1/(s + eps) for s in SAR_layers])

    return {
        'SAR_layers': SAR_layers,
        'gSAR': gSAR,
        'gSAR_harm': gSAR_harm
    }


# In[1]:


import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# --- Assume train_model, prepare_images, and compute_sar are already defined/imported ---

jpeg_qualities = ['original', 100, 80, 60, 40, 20, 10, 5, 1]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 32

# --- Step 0: Compute reference feature maps on the original validation set ---
print("Extracting reference feature maps...")
model = train_model(train_images, train_labels, quality='original', epochs=10)
model.eval()

# Prepare original images batch
val_tensor = prepare_images('original', val_images).to(device)
labels_tensor = torch.tensor(val_labels, dtype=torch.long).to(device)

# Collect reference feature maps
ref_activations = []
def hook_fn(module, input, output):
    ref_activations.append(output.detach().cpu())

hooks = []
for name, layer in model.named_children():
    if isinstance(layer, torch.nn.Conv2d):
        hooks.append(layer.register_forward_hook(hook_fn))

# Forward pass to get reference maps
with torch.no_grad():
    _ = model(val_tensor)

for h in hooks:
    h.remove()

# --- Step 1: Compute SAR for each JPEG quality ---
sar_results = {}
for q in jpeg_qualities:
    print(f"\nProcessing JPEG quality: {q}")
    # Prepare compressed images
    images_tensor = prepare_images(q, val_images).to(device)

    # Collect feature maps
    activations = []
    hooks = []
    for name, layer in model.named_children():
        if isinstance(layer, torch.nn.Conv2d):
            hooks.append(layer.register_forward_hook(lambda m, i, o: activations.append(o.detach().cpu())))

    with torch.no_grad():
        _ = model(images_tensor)

    for h in hooks:
        h.remove()

    sar_result = compute_sar(activations, labels_tensor.cpu(), ref_maps=ref_activations)
    sar_results[q] = sar_result
    print(f"gSAR: {sar_result['gSAR']}, gSAR harmonic: {sar_result['gSAR_harm']}")

# --- Step 2: Plot SAR vs JPEG quality ---
qualities_numeric = [100 if q=='original' else q for q in jpeg_qualities]
gSAR_values = [sar_results[q]['gSAR'] for q in jpeg_qualities]
gSAR_harm_values = [sar_results[q]['gSAR_harm'] for q in jpeg_qualities]

plt.figure(figsize=(8,5))
plt.plot(qualities_numeric, gSAR_values, marker='o', label='gSAR (arithmetic mean)')
plt.plot(qualities_numeric, gSAR_harm_values, marker='x', label='gSAR (harmonic mean)')
plt.xlabel("JPEG Quality")
plt.ylabel("gSAR")
plt.title("Feature Map SAR vs JPEG Quality")
plt.gca().invert_xaxis()  # Higher quality on left
plt.grid(True)
plt.legend()
plt.show()

