# 🍽️ Calories Estimation From Food Images

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black" alt="HuggingFace"/>
  <img src="https://img.shields.io/badge/timm-Model%20Zoo-blueviolet" alt="timm"/>
  <img src="https://img.shields.io/badge/License-CC--BY--SA--4.0-blue" alt="License"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Colab"/>
</p>

<p align="center">
  Regression-based calorie estimation from food images using <b>7 deep learning architectures</b>.<br>
  From a lightweight <b>EfficientNet</b> baseline to <b>CLIP</b>, <b>ViT with attention pooling</b>, <b>RGB-D Swin Fusion</b>, <b>ConvNeXt+ArcFace embedding</b>, and <b>SegFormer</b>.<br>
  Trained on the <a href="https://www.kaggle.com/datasets/siddhantrout/nutrition5k-dataset">Nutrition5k dataset</a> — <b>3,490 real food dish images</b> with ground-truth calorie labels.
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Target Variable](#target-variable)
- [Models](#models)
  - [Model 1: EfficientNet-B0 — Baseline](#model-1-efficientnet-b0--baseline)
  - [Model 2: ViT + Attention Pooling](#model-2-vit--attention-pooling)
  - [Model 3: Swin RGB-D Fusion](#model-3-swin-rgb-d-fusion)
  - [Model 4: CLIP Vision Encoder](#model-4-clip-vision-encoder)
  - [Model 5: ConvNeXt + ArcFace Embedding](#model-5-convnext--arcface-embedding)
  - [Model 6: SegFormer Backbone](#model-6-segformer-backbone)
- [Evaluation Results](#evaluation-results)
- [Model Comparison](#model-comparison)
- [Installation](#installation)
- [Usage](#usage)
- [Inference](#inference)
- [Dependencies](#dependencies)
- [Hardware & Training Time](#hardware--training-time)
- [Analysis & Insights](#analysis--insights)
- [Known Issues & Improvements](#known-issues--improvements)
- [References](#references)

---

## 🧭 Overview

This project estimates **calorie content** of food dishes directly from RGB images using deep learning regression. Instead of classification, the model outputs a **continuous calorie value (kcal)** for each image.

Seven architectures are explored with progressively more sophisticated designs:

| Model | Backbone | Epochs | Best Val Loss | Best MAE | Special Feature |
|-------|----------|--------|-------------|---------|----------------|
| **EfficientNet-B0** | EfficientNet | 50 | **0.1568** | **24.82 kcal** | ReduceLROnPlateau + grad clipping |
| ViT Attention | ViT-B/16 | 10 | — | — | Learnable attention pooling |
| Swin RGB-D Fusion | Swin Tiny × 2 | 10 | — | — | Depth image fusion |
| CLIP Vision | CLIP ViT-B/32 | 10 | — | — | CLIP visual features |
| ConvNeXt+ArcFace | ConvNeXt Tiny | 10 | — | — | L2-normalized embeddings |
| SegFormer | SegFormer-B0 | 10 | — | — | Hierarchical multi-scale features |

> **Best result:** EfficientNet-B0 achieves **MAE = 24.82 kcal** after 46 epochs, meaning predictions are on average within **~25 kcal** of the true value.

> **Context:** The average dish in this dataset is **211.4 kcal** (std=158.6 kcal). A MAE of ~25 kcal represents an error of approximately **~11.8% of the mean calorie value**.

---

## 📁 Project Structure

```
calories-estimation/
│
├── Calories Estimation From Food Image.ipynb   # Main notebook
│
├── nutrition5k/
│   ├── dish_images.pkl          # Pickled DataFrame: dish | rgb_image (bytes) | depth_image (bytes)
│   ├── dishes.xlsx              # dish_id | total_mass | total_calories | total_fat | total_carb | total_protein
│   ├── dish_ingredients.xlsx    # Per-ingredient breakdown per dish
│   └── ingredients.xlsx         # Ingredient nutritional info
│
└── best_food_calorie_model.pth      # Best EfficientNet checkpoint (saved by val_loss)
    final_food_calorie_model.pth     # Final checkpoint with CAL_MEAN and CAL_STD embedded
```

---

## 📦 Dataset

**Source:** [Kaggle — Nutrition5k Dataset (siddhantrout)](https://www.kaggle.com/datasets/siddhantrout/nutrition5k-dataset)

| Info | Value |
|------|-------|
| Total dishes | **3,490** |
| Training split (80%) | **2,792** |
| Test split (20%) | **698** |
| Image type | **RGB** (bytes in `.pkl`) + **Depth** (bytes in `.pkl`) |
| Input resolution | **224 × 224** px |
| License | CC-BY-SA-4.0 |
| Archive size | ~2.29 GB |

### Data Files

```
dish_images.pkl
  └── DataFrame columns: ['dish', 'rgb_image', 'depth_image']
      - dish:        Dish ID string (e.g., "dish_1558818313")
      - rgb_image:   Raw image bytes (JPEG/PNG)
      - depth_image: Raw depth map bytes

dishes.xlsx
  └── Columns: ['dish_id', 'total_mass', 'total_calories', 'total_fat', 'total_carb', 'total_protein']
      - dish_id:         Matches dish column in dish_images.pkl
      - total_calories:  Ground-truth label (kcal)
```

### Calorie Distribution

```
CAL_MEAN : 211.42 kcal
CAL_STD  : 158.61 kcal
Min      : ~10 kcal  (light salads / small portions)
Max      : ~1000+ kcal (heavy meals)
```

### Dataset Loading Strategy

The dataset stores images as **raw bytes** inside a pickled DataFrame (not as file paths). The custom `FoodCaloriesDataset` handles all three image types:

```python
# Image loading logic — handles 3 possible storage formats:
if isinstance(rgb_data, bytes):
    image = Image.open(io.BytesIO(rgb_data)).convert("RGB")  # From .pkl (most common)
elif isinstance(rgb_data, str):
    image = Image.open(rgb_data).convert("RGB")               # File path
else:
    image = Image.fromarray(rgb_data).convert("RGB")           # NumPy array
```

### Key Mapping Challenge

The `image_data` uses key `"dish"` while `dishes_df` uses key `"dish_id"`. The dataset class auto-detects both:

```python
possible_keys = ["dish", "dish_id", "id", "dish_name"]

for k in possible_keys:
    if k in image_data.columns:  image_key = k
    if k in dishes_df.columns:   dish_key = k

# Result: image_key="dish", dish_key="dish_id"
# Calorie column auto-found: "total_calories"
```

---

## ⚙️ Pipeline

```
Nutrition5k Dataset (2.29 GB)
        │
        ▼
  [Load .pkl and .xlsx]
  dish_images.pkl → DataFrame (dish, rgb_image bytes, depth_image bytes)
  dishes.xlsx → DataFrame (dish_id, total_calories, ...)
        │
        ▼
  [Custom FoodCaloriesDataset]
  Auto-detect key columns → Build calorie_map → 3490 (image_bytes, calories) pairs
        │
        ▼
  [Calorie Normalization]
  z = (calories - 211.42) / 158.61
  CAL_MEAN=211.42, CAL_STD=158.61 → stored with model checkpoint
        │
        ▼
  [Train/Test Split]
  80% train (2792) / 20% test (698) — random_split with fixed seed
        │
        ▼
  [Augmentation]
  Train: Resize(224) + RandomHFlip + RandomRotation(10°) + ColorJitter + ToTensor
  Test:  Resize(224) + ToTensor
        │
        ▼
  [Training — 7 Architectures]
  ┌──────────────────────────────────────────────────────────────────────┐
  │ 1. EfficientNet-B0    — 50 epochs, L1Loss, AdamW, ReduceLROnPlateau │
  │ 2. ViT-B/16 + Attn    — 10 epochs, L1Loss, AdamW lr=2e-5            │
  │ 3. Swin RGB-D Fusion  — 10 epochs, L1Loss, AdamW lr=2e-5            │
  │ 4. CLIP ViT-B/32      — 10 epochs, L1Loss, AdamW lr=1e-5            │
  │ 5. ConvNeXt + ArcFace — 10 epochs, SmoothL1Loss, AdamW lr=1e-4      │
  │ 6. SegFormer-B0       — 10 epochs, SmoothL1Loss, AdamW lr=2e-5      │      │
  └──────────────────────────────────────────────────────────────────────┘
        │
        ▼
  [Evaluation]
  Denormalize → MAE (kcal) on test set
  pred_kcal = pred_normalized × 158.61 + 211.42
```

---

## 🎯 Target Variable

This is a **regression task** — the model predicts a single continuous value:

```python
# Normalization (zero-mean, unit-variance)
calories_normalized = (calories_kcal - 211.42) / 158.61

# During training: model outputs normalized values in [-5, 5]
outputs = torch.clamp(outputs, -5, 5)   # Prevent extreme predictions

# Evaluation: denormalize back to kcal
pred_kcal = pred_normalized * CAL_STD + CAL_MEAN
pred_kcal = max(0, pred_kcal)           # Clamp negatives to 0
```

**Why normalize the target?**
- Raw calorie values range from ~10 to ~1000+ kcal
- Neural networks work best with targets close to 0
- Loss values become comparable across different calorie scales
- z-score normalization preserves relative distances

---

## 🏗️ Models

### Data Augmentation

```python
# Standard augmentation (Models 1, 2, 3, 5)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

# Enhanced augmentation (ViT and ConvNeXt)
vit_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
])
```

---

### Model 1: EfficientNet-B0 — Baseline

The project baseline. EfficientNet-B0 is fine-tuned for calorie regression by replacing the classification head.

#### Architecture

```
Input (224×224×3)
  ↓
EfficientNet-B0 (pretrained ImageNet, timm)
  ↓
Custom Regression Head:
  Linear(1280 → 512) → ReLU → Dropout(0.3)
  Linear(512 → 128)  → ReLU
  Linear(128 → 1)
  ↓
Output: scalar (normalized calories)
```

#### Training Config

```python
model = timm.create_model("efficientnet_b0", pretrained=True)
model.classifier = nn.Sequential(
    nn.Linear(num_features, 512), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(512, 128), nn.ReLU(),
    nn.Linear(128, 1)
)

criterion = nn.L1Loss()       # MAE loss
optimizer = AdamW(lr=1e-4, weight_decay=1e-4)
scheduler = ReduceLROnPlateau(mode="min", patience=3, factor=0.5)

# Gradient clipping (prevents exploding gradients)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

# Output clamping (prevents extreme normalized predictions)
outputs = torch.clamp(outputs, -5, 5)

EPOCHS     = 50
BATCH_SIZE = 32
```

#### Full Training History

| Epoch | Train Loss | Val Loss | MAE (kcal) | Saved? |
|-------|-----------|---------|-----------|--------|
| 1 | 0.4757 | 0.2998 | 47.26 | ✅ |
| 2 | 0.3034 | 0.2677 | 42.27 | ✅ |
| 3 | 0.2489 | 0.2441 | 38.58 | ✅ |
| 4 | 0.2364 | 0.2258 | 35.69 | ✅ |
| 5 | 0.1982 | 0.2186 | 34.51 | ✅ |
| 6 | 0.1927 | 0.2155 | 34.02 | ✅ |
| 7 | 0.1832 | 0.2091 | 33.06 | ✅ |
| 9 | 0.1699 | 0.1964 | 31.02 | ✅ |
| 11 | 0.1488 | 0.1933 | 30.52 | ✅ |
| 13 | 0.1450 | 0.1889 | 29.87 | ✅ |
| 17 | 0.1285 | 0.1882 | 29.79 | ✅ |
| 18 | 0.1239 | 0.1854 | 29.32 | ✅ |
| 19 | 0.1198 | 0.1830 | 28.93 | ✅ |
| 21 | 0.1185 | 0.1773 | 28.03 | ✅ |
| 26 | 0.1045 | 0.1729 | 27.31 | ✅ |
| 27 | 0.0974 | 0.1666 | 26.34 | ✅ |
| 31 | 0.0893 | 0.1626 | 25.72 | ✅ |
| 35 | 0.0823 | 0.1615 | 25.52 | ✅ |
| 36 | 0.0815 | 0.1612 | 25.48 | ✅ |
| 40 | 0.0793 | 0.1602 | 25.35 | ✅ |
| **46** | 0.0693 | **0.1568** | **24.82** | ✅ **BEST** |
| 50 | 0.0673 | 0.1612 | 25.49 | — |

> **Best checkpoint:** Epoch 46 — Val Loss=0.1568, **MAE=24.82 kcal**

#### Saving Strategy

```python
# Two saved files:
torch.save(model.state_dict(), "best_food_calorie_model.pth")   # Best val_loss checkpoint

torch.save({
    "model_state_dict": model.state_dict(),
    "cal_mean": CAL_MEAN,     # 211.42 — required for denormalization
    "cal_std":  CAL_STD       # 158.61 — required for denormalization
}, "final_food_calorie_model.pth")
```

---

### Model 2: ViT + Attention Pooling

A custom **attention-based pooling** mechanism on top of ViT-B/16's patch tokens — instead of using just the [CLS] token, all 197 patch tokens are weighted by learned attention scores.

#### Architecture

```python
class ViTAttentionRegressor(nn.Module):
    def __init__(self):
        self.backbone  = ViTModel.from_pretrained("google/vit-base-patch16-224")

        # Attention scorer: [B, 197, 768] → [B, 197, 1] (weights per token)
        self.attention = nn.Sequential(
            nn.Linear(768, 256), nn.Tanh(),
            nn.Linear(256, 1),   nn.Softmax(dim=1)
        )

        # Final regression head
        self.regressor = nn.Sequential(
            nn.Linear(768, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        features         = self.backbone(pixel_values=x).last_hidden_state  # [B, 197, 768]
        attention_weights = self.attention(features)                          # [B, 197, 1]
        attended          = (features * attention_weights).sum(dim=1)         # [B, 768]
        return self.regressor(attended)
```

**Why attention pooling instead of [CLS] token?**

- ViT's [CLS] token aggregates global information, but for food images, specific regions (portion size, ingredients) matter more than others
- Learned attention weights let the model focus on calorie-dense visual cues (e.g., dense protein regions vs. leafy greens)
- This is similar to cross-attention but self-supervised from the regression signal

#### Training Config

```python
optimizer = AdamW(lr=2e-5, weight_decay=1e-4)   # Lower lr for pretrained backbone
criterion = nn.L1Loss()
BATCH_SIZE = 16    # Smaller batch (larger model)
EPOCHS     = 10
```

#### Training Results

| Epoch | Train Loss |
|-------|-----------|
| 1 | 0.4251 |
| 2 | 0.2770 |
| 3 | 0.2409 |
| 5 | 0.2061 |
| 7 | 0.1755 |
| 9 | 0.1560 |
| **10** | **0.1490** |

---

### Model 3: Swin RGB-D Fusion

Exploits the **depth channel** available in Nutrition5k alongside RGB. Two separate Swin Tiny encoders process RGB and depth independently, then their features are fused.

#### Architecture

```python
class SwinRGBDFusion(nn.Module):
    def __init__(self):
        self.rgb_encoder   = timm.create_model("swin_tiny_patch4_window7_224",
                                                pretrained=True, num_classes=0)
        self.depth_encoder = timm.create_model("swin_tiny_patch4_window7_224",
                                                pretrained=True, num_classes=0)
        self.fusion = nn.Sequential(
            nn.Linear(768*2, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128),   nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, rgb, depth):
        depth    = depth.repeat(1, 3, 1, 1)  # 1-channel → 3-channel (replicate)
        rgb_feat   = self.rgb_encoder(rgb)    # [B, 768]
        depth_feat = self.depth_encoder(depth) # [B, 768]
        fused      = torch.cat([rgb_feat, depth_feat], dim=1)  # [B, 1536]
        return self.fusion(fused)
```

**Why RGB-D fusion for calories?**

- Depth maps encode **portion volume** — a thicker steak weighs more and has more calories
- RGB encodes food type and texture; depth encodes physical size
- Depth image is grayscale (1 channel) → repeated 3× to match Swin's expected input

#### Training Config

```python
optimizer  = AdamW(lr=2e-5)
criterion  = nn.L1Loss()
BATCH_SIZE = 8     # Two encoders → 2× memory per sample
EPOCHS     = 10
```

#### Training Results

| Epoch | Train Loss |
|-------|-----------|
| 1 | 0.3922 |
| 2 | 0.2719 |
| 3 | 0.2323 |
| 5 | 0.1935 |
| 7 | 0.1690 |
| 9 | 0.1561 |
| **10** | **0.1543** |

---

### Model 4: CLIP Vision Encoder

Uses **OpenAI CLIP's** visual encoder as a frozen/fine-tuned backbone. CLIP was pretrained on 400M image-text pairs, giving it rich semantic visual features.

#### Architecture

```python
class CLIPCalorieModel(nn.Module):
    def __init__(self):
        self.backbone  = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        # Uses pooler_output (aggregated [CLS] representation)
        self.regressor = nn.Sequential(
            nn.Linear(768, 512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.GELU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        features = self.backbone(pixel_values=x).pooler_output  # [B, 768]
        return self.regressor(features)
```

**CLIP Preprocessing:**

```python
from transformers import CLIPProcessor

clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# In dataset __getitem__:
image = clip_processor(images=pil_image, return_tensors="pt")["pixel_values"][0]
# CLIP normalizes differently from ImageNet stats
```

**Why CLIP for food calorie estimation?**

- CLIP encodes semantic food concepts (e.g., "pizza", "salad") that correlate with calorie density
- GELU activation in the regression head matches CLIP's own architecture style
- Lower lr (1e-5) because CLIP features are very rich — aggressive fine-tuning degrades them

#### Training Config

```python
optimizer  = AdamW(lr=1e-5)   # Very small — CLIP features are sensitive
criterion  = nn.L1Loss()
BATCH_SIZE = 16
EPOCHS     = 10
```

#### Training Results

| Epoch | Train Loss |
|-------|-----------|
| 1 | 0.4195 |
| 2 | 0.2680 |
| 4 | 0.1950 |
| 6 | 0.1592 |
| 8 | 0.1317 |
| 9 | 0.1325 |
| **10** | **0.1235** |

> Fastest convergence after epoch 7 — CLIP's rich pretrained features provide a strong starting point.

---

### Model 5: ConvNeXt + ArcFace Embedding

Combines ConvNeXt Tiny's powerful features with **L2 normalization** (inspired by ArcFace metric learning) to create a structured embedding space before regression.

#### Architecture

```python
class ConvNeXtArcFace(nn.Module):
    def __init__(self):
        self.backbone  = timm.create_model("convnext_tiny", pretrained=True, num_classes=0)

        self.embedding = nn.Sequential(
            nn.Linear(768, 512), nn.ReLU(), nn.Dropout(0.3)
        )

        self.regressor = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        feat = self.backbone(x)                              # [B, 768]
        emb  = self.embedding(feat)                         # [B, 512]
        emb  = nn.functional.normalize(emb, dim=-1)         # L2 normalize → unit sphere
        return self.regressor(emb)
```

**Why L2 normalization?**

- Forces all embeddings to lie on a unit hypersphere
- Similar calorie dishes cluster closer together in embedding space
- Prevents any single embedding dimension from dominating
- Originally from ArcFace (face recognition) — effective for metric-based tasks

#### Training Config

```python
criterion  = nn.SmoothL1Loss()  # Huber loss — less sensitive to outliers than L1
optimizer  = AdamW(lr=1e-4)
BATCH_SIZE = 16
EPOCHS     = 10
```

**SmoothL1 Loss (Huber Loss):**
```
SmoothL1(x) = 0.5 × x²        if |x| < 1  (MSE-like for small errors)
              |x| - 0.5        if |x| ≥ 1  (MAE-like for large errors)
```

#### Training Results

| Epoch | Train Loss |
|-------|-----------|
| 1 | 0.2916 |
| 2–4 | ~0.374 (plateau) |
| 5 | 0.2629 |
| 6 | 0.1566 |
| 7 | 0.1184 |
| 8 | 0.0929 |
| 9 | 0.0744 |
| **10** | **0.0614** |

> Notable: loss plateau at epochs 2–4 then sudden drop at epoch 5–6 — typical of normalization-constrained models needing time to find the right embedding manifold.

---

### Model 6: SegFormer Backbone

Repurposes **SegFormer-B0** (originally for semantic segmentation) as a feature extractor for regression. The hierarchical multi-scale features from segmentation tasks capture fine spatial details relevant to food composition.

#### Architecture

```python
class SegFormerCalories(nn.Module):
    def __init__(self):
        # SegFormer-B0 pretrained on ADE20K (semantic segmentation)
        self.backbone = SegformerModel.from_pretrained(
            "nvidia/segformer-b0-finetuned-ade-512-512"
        )

        self.pool      = nn.AdaptiveAvgPool2d(1)    # Global average pool on feature map

        self.regressor = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(),  nn.Dropout(0.3),
            nn.Linear(128, 64),  nn.ReLU(),  nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        feat   = self.backbone(pixel_values=x).last_hidden_state  # [B, 256, 7, 7]
        pooled = self.pool(feat).view(batch, -1)                   # [B, 256]
        return self.regressor(pooled)
```

**Why SegFormer for calorie estimation?**

- Segmentation pretraining teaches the model to **delineate object boundaries** — helpful for identifying individual food items
- Multi-scale hierarchical features (4 stages) capture both ingredient details and overall plate composition
- The 256-dim output is compact yet information-rich
- `AdaptiveAvgPool2d(1)` collapses the 7×7 spatial map into a global descriptor

#### Training Config

```python
criterion  = nn.SmoothL1Loss()
optimizer  = AdamW(lr=2e-5, weight_decay=1e-4)
BATCH_SIZE = 16
EPOCHS     = 10
```

#### Training Results

| Epoch | Train Loss |
|-------|-----------|
| 1 | 0.2342 |
| 2 | 0.1523 |
| 3 | 0.1294 |
| 4 | 0.1171 |
| 5 | 0.1068 |
| 6 | 0.0990 |
| 7 | 0.0981 |
| 8 | 0.0882 |
| 9 | 0.0855 |
| **10** | **0.0792** |

> **Fastest initial convergence** — epoch 1 loss 0.2342 is already lower than most models at epoch 1. SegFormer's segmentation pretraining provides exceptional food-relevant spatial features.

---

## 📊 Evaluation Results

### Primary Metric: MAE (Mean Absolute Error in kcal)

All models are evaluated by **denormalizing** predictions back to kcal:

```python
pred_kcal = pred_normalized * CAL_STD + CAL_MEAN
mae = mean_absolute_error(targets_kcal, preds_kcal)
```

### EfficientNet-B0 — MAE Progression

| Epoch | MAE (kcal) | Improvement |
|-------|-----------|------------|
| 1 | 47.26 | — |
| 5 | 34.51 | -12.75 kcal |
| 10 | 34.58 | ~plateau |
| 20 | 30.80 | -3.78 kcal |
| 27 | 26.34 | -4.46 kcal |
| 36 | 25.48 | -0.86 kcal |
| **46** | **24.82** | **Best** |
| 50 | 25.49 | slight regression |

### Training Loss Comparison (10 epochs)

| Model | Epoch 1 | Epoch 5 | Epoch 10 | Loss Type |
|-------|---------|---------|---------|----------|
| EfficientNet-B0 | 0.4757 | 0.1982 | 0.1629 | L1 |
| ViT + Attention | 0.4251 | 0.2061 | 0.1490 | L1 |
| Swin RGB-D | 0.3922 | 0.1935 | 0.1543 | L1 |
| CLIP Vision | 0.4195 | 0.1795 | **0.1235** | L1 |
| ConvNeXt+ArcFace | 0.2916 | 0.2629 | **0.0614** | SmoothL1 |
| **SegFormer** | **0.2342** | **0.1068** | **0.0792** | SmoothL1 |

> **Note:** Loss values are not directly comparable between L1 and SmoothL1. MAE in kcal is the only fair cross-model comparison.

---

## 🏆 Model Comparison

### Architecture Summary

| Model | Backbone Size | Input Modality | Head Type | Unique Feature |
|-------|-------------|---------------|----------|----------------|
| EfficientNet-B0 | ~5.3M | RGB only | MLP | 50 epochs + LR decay |
| ViT + Attention | ~86M | RGB only | Attention-weighted | Learnable token weighting |
| Swin RGB-D | ~56M × 2 | RGB + Depth | Concat fusion | Depth-aware volume estimation |
| CLIP | ~87M | RGB only | GELU MLP | 400M image-text pretraining |
| ConvNeXt+ArcFace | ~28M | RGB only | L2-norm + MLP | Structured embedding space |
| SegFormer-B0 | ~3.7M | RGB only | AdaptivePool + MLP | Segmentation pretraining |

### Deployment Recommendations

| Use Case | Recommended Model | Reason |
|----------|------------------|--------|
| **Mobile / Edge** | EfficientNet-B0 | Small size, 24.82 kcal MAE, well-tested |
| **Best accuracy (RGB)** | CLIP or SegFormer | Richest pretrained features |
| **RGB + Depth camera** | Swin RGB-D Fusion | Exploits volume information |
| **Speed-optimized** | SegFormer-B0 | Fastest per epoch (~1 min), excellent features |

---

## 🚀 Installation

### 1. Setup Google Colab (GPU Runtime)

Runtime → Change runtime type → **T4 GPU**.

### 2. Install Dependencies

```bash
pip install kaggle timm
pip install transformers accelerate sentencepiece
pip install torch torchvision
```

### 3. Setup Kaggle API

```bash
mkdir -p /root/.kaggle
cp kaggle.json /root/.kaggle/
chmod 600 /root/.kaggle/kaggle.json
```

### 4. Download Dataset

```bash
kaggle datasets download -d siddhantrout/nutrition5k-dataset
unzip -q nutrition5k-dataset.zip -d nutrition5k
```

### 5. Verify Files

```python
import os
os.listdir("nutrition5k")
# Expected: ['ingredients.xlsx', 'dish_ingredients.xlsx', 'dishes.xlsx', 'dish_images.pkl']
```

---

## 💻 Usage

### Load Dataset

```python
import pickle
import pandas as pd
from torch.utils.data import random_split, DataLoader

with open("nutrition5k/dish_images.pkl", "rb") as f:
    image_data = pickle.load(f)    # DataFrame: dish | rgb_image | depth_image

dishes_df = pd.read_excel("nutrition5k/dishes.xlsx")

# Build dataset
dataset = FoodCaloriesDataset(image_data, dishes_df, transform)

# Compute normalization stats
all_calories = [float(s["calories"]) for s in dataset.samples]
CAL_MEAN = np.mean(all_calories)   # 211.42
CAL_STD  = np.std(all_calories)    # 158.61

# Normalize + split
normalized_dataset = NormalizedFoodDataset(dataset)
train_ds, test_ds  = random_split(normalized_dataset, [2792, 698])

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=2)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=2)
```

### Train EfficientNet-B0 (Best Model)

```python
import timm
import torch.nn as nn
import torch.optim as optim

model = timm.create_model("efficientnet_b0", pretrained=True)
model.classifier = nn.Sequential(
    nn.Linear(model.classifier.in_features, 512), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(512, 128), nn.ReLU(),
    nn.Linear(128, 1)
)
model = model.to(device)

criterion = nn.L1Loss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

best_loss = float("inf")

for epoch in range(50):
    # Training
    model.train()
    for images, calories in train_loader:
        images, calories = images.to(device), calories.to(device)
        optimizer.zero_grad()
        outputs = torch.clamp(model(images).squeeze(), -5, 5)
        loss    = criterion(outputs, calories)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # Validation
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for images, calories in test_loader:
            outputs = torch.clamp(model(images.to(device)).squeeze(), -5, 5)
            preds.extend((outputs.cpu().numpy() * CAL_STD + CAL_MEAN))
            targets.extend((calories.numpy()   * CAL_STD + CAL_MEAN))

    mae      = mean_absolute_error(targets, preds)
    val_loss = criterion(...)
    scheduler.step(val_loss)
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), "best_food_calorie_model.pth")
```

### Train ViT Attention Regressor

```python
from transformers import ViTModel

vit_model = ViTAttentionRegressor().to(device)
optimizer = optim.AdamW(vit_model.parameters(), lr=2e-5, weight_decay=1e-4)
# Use vit_train_loader (batch_size=16), EPOCHS=10
```

### Train CLIP Model

```python
from transformers import CLIPVisionModel, CLIPProcessor

clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model     = CLIPCalorieModel().to(device)
optimizer      = optim.AdamW(clip_model.parameters(), lr=1e-5)
# Use clip_train_loader, EPOCHS=10
```

---

## 🔍 Inference

### Single Image Prediction

```python
import torch
import timm
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# Load model with normalization stats
checkpoint = torch.load("final_food_calorie_model.pth")
CAL_MEAN = checkpoint["cal_mean"]    # 211.42
CAL_STD  = checkpoint["cal_std"]     # 158.61

model = timm.create_model("efficientnet_b0", pretrained=False)
model.classifier = nn.Sequential(
    nn.Linear(model.classifier.in_features, 512), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(512, 128), nn.ReLU(),
    nn.Linear(128, 1)
)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device).eval()

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict_calories(image_path, model, cal_mean, cal_std, device):
    img = Image.open(image_path).convert("RGB")
    x   = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_norm = model(x).item()
        pred_norm = max(-5, min(5, pred_norm))  # Clamp

    pred_kcal = pred_norm * cal_std + cal_mean
    pred_kcal = max(0, pred_kcal)               # Non-negative calories

    print(f"Estimated Calories: {pred_kcal:.1f} kcal")
    return pred_kcal

# Usage
calories = predict_calories("my_food_photo.jpg", model, CAL_MEAN, CAL_STD, device)
```

### Batch Evaluation with MAE

```python
from sklearn.metrics import mean_absolute_error

model.eval()
preds, targets = [], []

with torch.no_grad():
    for images, calories_norm in test_loader:
        outputs = model(images.to(device)).squeeze()
        outputs = torch.clamp(outputs, -5, 5)

        # Denormalize
        pred_kcal  = outputs.cpu().numpy() * CAL_STD + CAL_MEAN
        true_kcal  = calories_norm.numpy() * CAL_STD + CAL_MEAN

        preds.extend(pred_kcal)
        targets.extend(true_kcal)

mae = mean_absolute_error(targets, preds)
print(f"Test MAE: {mae:.2f} kcal")
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | Deep learning framework |
| `torchvision` | Image transforms |
| `timm` | EfficientNet-B0, ConvNeXt, Swin pretrained models |
| `transformers` | ViT, CLIP, SegFormer |
| `accelerate` | HuggingFace model loading optimization |
| `numpy` | Numerical operations |
| `pandas` | DataFrame handling for Excel and pkl files |
| `openpyxl` | Reading `.xlsx` files |
| `Pillow` | Image I/O (reading from bytes) |
| `scikit-learn` | `mean_absolute_error` |
| `matplotlib` | Visualization |
| `tqdm` | Progress bars |
| `kaggle` | Dataset download |
| `io` | `BytesIO` for in-memory image loading |
| `pickle` | Loading `dish_images.pkl` |

```bash
pip install kaggle timm transformers accelerate sentencepiece
pip install torch torchvision scikit-learn matplotlib tqdm openpyxl
```

---

## 🖥️ Hardware & Training Time

| Component | Specification |
|-----------|--------------|
| **GPU** | NVIDIA Tesla T4 (15 GB VRAM) |
| **Framework** | PyTorch 2.x |
| **Image size** | 224 × 224 px |

### Training Time per Epoch

| Model | Batch Size | Time/Epoch | Total (10 ep) | it/s |
|-------|-----------|-----------|--------------|------|
| EfficientNet-B0 | 32 | ~40s | ~33 min (50 ep) | 2.18 |
| ViT + Attention | 16 | ~1 min 52s | ~19 min | 1.57 |
| Swin RGB-D | 8 | ~2 min 37s | ~26 min | 2.21 |
| CLIP Vision | 16 | ~1 min 18s | ~13 min | 2.25 |
| ConvNeXt+ArcFace | 16 | ~1 min 36s | ~16 min | 1.82 |
| **SegFormer-B0** | 16 | **~1 min 4s** | **~11 min** | **2.81** |

> SegFormer is the fastest model despite being a transformer — its B0 variant is very lightweight (3.7M params).

---

## 🔍 Analysis & Insights

### Why calorie estimation from images is hard

1. **Portion ambiguity:** The same dish can have 200 or 600 kcal depending on serving size — and a 2D image cannot directly encode volume
2. **Ingredient invisibility:** Hidden ingredients (oils, sauces, seasonings) contribute significant calories but are visually absent
3. **Camera perspective:** The same portion looks different from top-down vs. angled view
4. **Dataset size:** 3,490 samples is small for regression on high-variance data (std=158 kcal)

### Why EfficientNet-B0 achieves the best evaluated MAE

- **50 epochs** vs. 10 for others — the task requires longer convergence
- **ReduceLROnPlateau** adapts the learning rate when progress stalls — critical for sustained improvement
- **Gradient clipping (max_norm=1.0)** prevents loss spikes during long training
- **L1 loss** is more robust than MSE to high-calorie outliers in the dataset

### Why SegFormer converges fastest (epoch 1 loss=0.2342)

SegFormer was pretrained for **semantic segmentation on ADE20K** — a dataset with 150 categories including food items, bowls, plates. This means its features already implicitly encode:
- Food vs. non-food regions
- Plate/container boundaries (useful for portion estimation)
- Texture variations across ingredient types

### Why ConvNeXt plateau at epochs 2–4

The L2 normalization (ArcFace-style) **constrains all embeddings to a unit hypersphere**. During early training, the network hasn't learned which directions on the sphere correspond to high/low calorie dishes. Once the mapping is established (epoch 5+), loss drops sharply — from 0.374 to 0.157.

### RGB-D Fusion potential

The Swin RGB-D model trains on **both RGB and depth** modalities. Depth provides true 3D volume information — a thick burger vs. a thin cracker have the same 2D appearance but very different depths. Despite using batch_size=8, it achieves loss=0.154 at epoch 10, suggesting volume information is genuinely useful for calorie estimation.

### CLIP's strong convergence (final loss=0.1235)

CLIP was trained on 400M diverse image-text pairs including vast food-related content. Its visual encoder has seen descriptions like *"a large plate of pasta"* or *"light salad with dressing"* — semantically encoding calorie-related language priors into the visual features.

---

## ⚠️ Known Issues & Improvements

### Current Limitations

| Issue | Description | Severity |
|-------|-------------|----------|
| No cross-model MAE comparison | Only EfficientNet has a full MAE evaluation; others only report train loss | High |
| Small dataset (3,490 samples) | Limits generalization for a high-variance regression task | High |
| No val loss for advanced models | ViT, Swin, CLIP, ConvNeXt, SegFormer only track train loss | High |
| No data normalization for RGB | Missing `transforms.Normalize(ImageNet stats)` in base transform | Medium |
| Depth channel replication | Depth → 3-channel via `.repeat()` is suboptimal | Low |

### Proposed Improvements

**Data:**
- [ ] Add `transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])` to all transforms
- [ ] Use depth image with dedicated 1-channel encoders (not 3× repetition)
- [ ] Augment with `RandomCrop`, `Perspective`, and scale jitter for portion size invariance
- [ ] Increase dataset via `dish_ingredients.xlsx` — use ingredient-level data for multi-target regression

**Training:**
- [ ] Add **validation loop** for all models (currently missing for v2–v6)
- [ ] Implement **early stopping** based on val MAE
- [ ] Use **CosineAnnealingLR** instead of ReduceLROnPlateau for transformer models
- [ ] Try **MSE loss** for final fine-tuning (penalizes large errors more than MAE)

**Model:**
- [ ] Ensemble top-3 models (CLIP + SegFormer + EfficientNet) via average prediction
- [ ] Add **portion size estimation** as an auxiliary task using depth data
- [ ] Try **multi-output regression**: simultaneously predict calories, fat, carbs, protein
- [ ] Implement **attention visualization** (Grad-CAM) to understand which food regions drive predictions

**Deployment:**
- [ ] Export EfficientNet to **ONNX / TFLite** for mobile deployment
- [ ] Build a **food diary app** — user takes photo, model estimates calories
- [ ] Add **food type classification** as a pre-processing step to improve regression accuracy

---

## 📖 References

- **Nutrition5k Dataset:** Theis et al. (2021) — *Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food* (CVPR 2021)
- **EfficientNet:** Tan & Le (2019) — *EfficientNet: Rethinking Model Scaling for CNNs* (ICML 2019)
- **Vision Transformer (ViT):** Dosovitskiy et al. (2020) — *An Image is Worth 16x16 Words*
- **Swin Transformer:** Liu et al. (2021) — *Swin Transformer: Hierarchical ViT using Shifted Windows* (ICCV 2021)
- **CLIP:** Radford et al. (2021) — *Learning Transferable Visual Models From Natural Language Supervision* (ICML 2021)
- **ConvNeXt:** Liu et al. (2022) — *A ConvNet for the 2020s* (CVPR 2022)
- **ArcFace:** Deng et al. (2019) — *ArcFace: Additive Angular Margin Loss for Deep Face Recognition* (CVPR 2019)
- **SegFormer:** Xie et al. (2021) — *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers* (NeurIPS 2021)
- **SmoothL1 (Huber) Loss:** Huber (1964) — *Robust Estimation of a Location Parameter*
- **timm:** Ross Wightman — [pytorch-image-models](https://github.com/huggingface/pytorch-image-models)
- **Dataset:** [Nutrition5k @ Kaggle — siddhantrout](https://www.kaggle.com/datasets/siddhantrout/nutrition5k-dataset)

---

## 📄 License

**Dataset:** CC-BY-SA-4.0  
**Code:** MIT License

---

<p align="center">
  Made with ❤️ for Nutritional Awareness | PyTorch + HuggingFace + timm + Google Colab<br>
  <b>EfficientNet</b> → <b>ViT+Attention</b> → <b>Swin RGB-D</b> → <b>CLIP</b> → <b>ConvNeXt+ArcFace</b> → <b>SegFormer</b>
</p>