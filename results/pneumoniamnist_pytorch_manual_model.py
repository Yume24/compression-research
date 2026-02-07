#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np

from PIL import Image
import io

import torch
from torch import nn
from torch import optim
from torchvision import models

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import accuracy_score, f1_score


# In[ ]:


torch.cuda.is_available()


# In[ ]:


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


# In[ ]:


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


# In[ ]:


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


# In[ ]:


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


# In[ ]:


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


# In[ ]:


from tqdm import tqdm
jpeg_qualities = ['original', 100, 80, 60, 40, 20, 10, 5, 1]
runs = 10
results = {}

for train_quality in tqdm(jpeg_qualities):
  print("Training with quality:", train_quality)
  results[train_quality] = {q: { "accuracy": 0.0, "f1": 0.0 } for q in jpeg_qualities}
  for run in range(runs):
    print("Run", run + 1)
    model = train_model(train_images, train_labels, train_quality, epochs=10)
    for test_quality in jpeg_qualities:
      evaluation = eval_model(model, test_images, test_labels, test_quality)
      results[train_quality][test_quality]["accuracy"] += evaluation["accuracy"]
      results[train_quality][test_quality]["f1"] += evaluation["f1"]
  for test_quality in jpeg_qualities:
    results[train_quality][test_quality]["accuracy"] /= runs
    results[train_quality][test_quality]["f1"] /= runs


# In[ ]:


results

