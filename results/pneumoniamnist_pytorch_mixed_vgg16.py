#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np

from PIL import Image
import io

import torch
from torch import nn
from torch import optim
from torchvision import models

from torch.utils.data import DataLoader, TensorDataset, Dataset

from sklearn.metrics import accuracy_score, f1_score


# In[2]:


torch.cuda.is_available()


# In[3]:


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


# In[4]:


def jpeg_compress(image, quality):
    img = image.astype(np.uint8).squeeze()
    pil_img = Image.fromarray(img)

    buf = io.BytesIO()
    pil_img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)

    compressed_img = np.array(Image.open(buf)).astype(np.float32) / 255.0
    return np.expand_dims(compressed_img, -1)


# In[5]:


def prepare_image(quality, image):
    if quality == "original":
        image_tensor = torch.from_numpy(image / 255.0).float().unsqueeze(-1)
    else:
        image_tensor = torch.from_numpy(jpeg_compress(image, quality=quality)).float()

    image_tensor = image_tensor.permute(2, 0, 1)

    image_tensor = image_tensor.repeat(3, 1, 1)

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float).view(3, 1, 1)

    image_tensor = (image_tensor - mean) / std
    return image_tensor


# In[6]:


class MixedDataset(Dataset):
  def  __init__(self, images, labels, qualities=[5, 20, 60, 100]):
    self.images = images
    self.labels = labels
    self.qualities = qualities

  def __len__(self):
    return len(self.images)

  def __getitem__(self, idx):
    image = self.images[idx]
    label = self.labels[idx]

    compressed_images = torch.stack([prepare_image(quality, image) for quality in self.qualities])
    labels = torch.full((len(self.qualities),), float(label), dtype=torch.float)
    return compressed_images, labels


# In[7]:


def train_model(train_images, train_labels, epochs = 10, model_name = "model.pcs", save = False):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  model = models.vgg16(pretrained=True)

  for param in model.features.parameters():
    param.requires_grad = False

  for param in model.classifier.parameters():
    param.requires_grad = True

  num_features = model.classifier[6].in_features
  model.classifier[6] = nn.Linear(num_features, 1)

  model = model.to(device)

  criterion = nn.BCEWithLogitsLoss()
  optimizer = optim.Adam(model.parameters(), lr=.001)

  dataset = MixedDataset(train_images, train_labels)
  loader = DataLoader(dataset, batch_size=8, shuffle=True, pin_memory=True)
  model.train()

  for n in range(epochs):
    epoch_loss = 0.0
    num_of_batches = 0

    for images, labels in loader:
      B, K, C, H, W = images.shape
      images = images.view(B*K, C, H, W)
      labels = labels.view(B*K, 1)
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


# In[8]:


def eval_model_compressed(model, test_images, test_labels, quality=50, batch_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    images_tensor = torch.stack([prepare_image(quality, img) for img in test_images])
    labels_tensor = torch.tensor(test_labels, dtype=torch.float)

    dataset_test = TensorDataset(images_tensor, labels_tensor)
    loader_test = DataLoader(dataset_test, batch_size=batch_size, pin_memory=True)

    all_preds = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for images, labels in loader_test:
            images = images.to(device)
            labels = labels.cpu().numpy()

            probs = torch.sigmoid(model(images))
            preds = (probs > 0.5).int().cpu().numpy().flatten()

            all_preds.append(preds)
            all_labels.append(labels)

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    return {"accuracy": accuracy, "f1": f1}


# In[ ]:


import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

qualities = ["original", 100, 80, 60, 40, 20, 10, 5, 1]
num_runs = 10

all_metrics = {q: {"accuracy": [], "f1": []} for q in qualities}

for run in range(num_runs):
    print(f"\n=== Run {run+1}/{num_runs} ===")

    model = train_model(train_images, train_labels, save=False)

    for q in qualities:
        metrics = eval_model_compressed(model, test_images, test_labels, quality=q)
        all_metrics[q]["accuracy"].append(metrics["accuracy"])
        all_metrics[q]["f1"].append(metrics["f1"])
        print(f"Quality={q}: Accuracy={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}")

avg_metrics = {}
for q in qualities:
    avg_accuracy = np.mean(all_metrics[q]["accuracy"])
    avg_f1 = np.mean(all_metrics[q]["f1"])
    avg_metrics[q] = {"accuracy": avg_accuracy, "f1": avg_f1}

print("\n=== Average metrics over 10 runs ===")
for q in qualities:
    print(f"Quality={q}: Accuracy={avg_metrics[q]['accuracy']:.4f}, F1={avg_metrics[q]['f1']:.4f}")


# In[ ]:


results

