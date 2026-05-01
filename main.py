# %%
# Step 1: Import and define constants
import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from glob import glob

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
# import torchvision.transforms as T
import torchvision.transforms.functional as TF
import torch.nn.functional as F
from datetime import datetime

import argparse
args = argparse.ArgumentParser()
args.add_argument('--gpu', type=str, default='0', help='GPU ID')
args.add_argument('--batch_size', type=int, default=8, help='Batch size')
args.add_argument('--target_size', type=int, default=512, help='Target size for images')
args.add_argument('--learning_rate', type=float, default=1e-5, help='Learning rate')
args = args.parse_args()

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu   # Set the GPU ID

LEARNING_RATE = args.learning_rate
BATCH_SIZE = args.batch_size
TARGET_SIZE = (args.target_size, args.target_size)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
time_stamp = datetime.now().strftime("%m%d_%H%M%S")
output_root = os.path.join("./output", f"{time_stamp}_b{BATCH_SIZE}_lr{LEARNING_RATE}_s{TARGET_SIZE[0]}x{TARGET_SIZE[1]}")
print(f"{output_root = }")
os.makedirs(output_root, exist_ok=True)
os.makedirs(f'{output_root}/predict', exist_ok=True)

# Color to label mapping
COLOR_MAP = {
    (60, 180, 90): 0,    # Cushion
    (110, 40, 40): 1,    # Armrest
    (50, 10, 70): 2,     # Leg
    (180, 200, 60): 3,   # Seat base
    (100, 100, 100): 4,  # Backrest
    (0, 0, 0): 5,        # Background
}
NUM_CLASSES = len(COLOR_MAP)

# %%
# Step 2: Dataset
class ChairDataset(Dataset):
    def __init__(self, input_dir, mask_dir, transform=True, target_size=(900, 900)):
        self.input_paths = sorted(glob(os.path.join(input_dir, "*.png")))
        self.mask_paths = sorted(glob(os.path.join(mask_dir, "*.png")))
        self.transform = transform
        self.target_size = target_size  # e.g., (900, 900)

    def __len__(self):
        return len(self.input_paths)

    def mask_to_label(self, mask):
        label = np.zeros((mask.shape[0], mask.shape[1]), dtype=np.uint8)
        for rgb, class_idx in COLOR_MAP.items():
            mask_rgb = np.all(mask == rgb, axis=-1)
            label[mask_rgb] = class_idx
        return label

    def letterbox_resize(self, image, size, fill_value=0, is_mask=False):
        """ Resize image to target size using padding (letterbox) """
        h, w = image.shape[:2]
        target_h, target_w = size
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        # resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR if image.ndim == 3 else cv2.INTER_NEAREST)
        interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
        if image.ndim != 3:
            interp = cv2.INTER_NEAREST
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
        pad_w = target_w - new_w
        pad_h = target_h - new_h
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        if image.ndim == 3:
            padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(fill_value,)*3)
        else:
            padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=fill_value)
        return padded

    def __getitem__(self, idx):
        img = cv2.imread(self.input_paths[idx])[:, :, ::-1]  # BGR to RGB
        # mask = cv2.imread(self.mask_paths[idx])[:, :, ::-1]

        # img = self.letterbox_resize(img, self.target_size, fill_value=0, is_mask=False)
        # mask = self.letterbox_resize(mask, self.target_size, fill_value=0, is_mask=True)

        # label = self.mask_to_label(mask)
        mask = cv2.imread(self.mask_paths[idx])[:, :, ::-1]
        # A. 先轉成 label，再做 letterbox （2D array 走到 nearest 分支）
        label = self.mask_to_label(mask)
        img = self.letterbox_resize(img, self.target_size, fill_value=0)
        label = self.letterbox_resize(label, self.target_size, fill_value=0)

        if self.transform:
            img = TF.to_tensor(img)
            label = torch.tensor(label, dtype=torch.long)

        return img, label


# %%
class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

# %%
class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = (DoubleConv(n_channels, 64))
        self.down1 = (Down(64, 128))
        self.down2 = (Down(128, 256))
        self.down3 = (Down(256, 512))
        factor = 2 if bilinear else 1
        self.down4 = (Down(512, 1024 // factor))
        self.up1 = (Up(1024, 512 // factor, bilinear))
        self.up2 = (Up(512, 256 // factor, bilinear))
        self.up3 = (Up(256, 128 // factor, bilinear))
        self.up4 = (Up(128, 64, bilinear))
        self.outc = (OutConv(64, n_classes))

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits

    def use_checkpointing(self):
        self.inc = torch.utils.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        self.up1 = torch.utils.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint(self.up4)
        self.outc = torch.utils.checkpoint(self.outc)

# %%
# # Step 3: U-Net model
# class UNet(nn.Module):
#     def __init__(self, n_classes):
#         super().__init__()

#         def CBR(in_ch, out_ch):
#             return nn.Sequential(
#                 nn.Conv2d(in_ch, out_ch, 3, padding=1),
#                 nn.BatchNorm2d(out_ch),
#                 nn.ReLU(inplace=True),
#             )

#         self.encoder1 = CBR(3, 64)
#         self.encoder2 = CBR(64, 128)
#         self.encoder3 = CBR(128, 256)
#         self.encoder4 = CBR(256, 512)
#         self.pool = nn.MaxPool2d(2)

#         self.bottleneck = CBR(512, 1024)

#         self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
#         self.decoder4 = CBR(1024, 512)
#         self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
#         self.decoder3 = CBR(512, 256)
#         self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
#         self.decoder2 = CBR(256, 128)
#         self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
#         self.decoder1 = CBR(128, 64)

#         self.final = nn.Conv2d(64, n_classes, kernel_size=1)

#     def forward(self, x):
#         def crop(enc, dec):
#             _, _, h, w = dec.shape
#             return TF.center_crop(enc, [h, w])

#         e1 = self.encoder1(x)
#         e2 = self.encoder2(self.pool(e1))
#         e3 = self.encoder3(self.pool(e2))
#         e4 = self.encoder4(self.pool(e3))

#         b = self.bottleneck(self.pool(e4))

#         u4 = self.upconv4(b)
#         e4_crop = crop(e4, u4)
#         d4 = self.decoder4(torch.cat([u4, e4_crop], dim=1))

#         u3 = self.upconv3(d4)
#         e3_crop = crop(e3, u3)
#         d3 = self.decoder3(torch.cat([u3, e3_crop], dim=1))

#         u2 = self.upconv2(d3)
#         e2_crop = crop(e2, u2)
#         d2 = self.decoder2(torch.cat([u2, e2_crop], dim=1))

#         u1 = self.upconv1(d2)
#         e1_crop = crop(e1, u1)
#         d1 = self.decoder1(torch.cat([u1, e1_crop], dim=1))

#         out = self.final(d1)
#         return out


# %%
# Step 4: Evaluation metrics
def compute_iou(pred, target, num_classes):
    ious = []
    pred = pred.view(-1)
    target = target.view(-1)
    for cls in range(num_classes):
        pred_inds = pred == cls
        target_inds = target == cls
        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()
        if union == 0:
            ious.append(float('nan'))
        else:
            ious.append(intersection / union)
    return ious

def compute_psnr(pred_img, target_img):
    mse = np.mean((pred_img.astype(np.float32) - target_img.astype(np.float32)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

# %%
# Step 5: Training loop
def train(model, dataloader, optimizer, criterion, epoch):
    model.train()
    total_loss = 0
    print(f"[Epoch {epoch}] Training...")
    for images, masks in tqdm(dataloader):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Loss: {total_loss / len(dataloader):.4f}")

# %%
# Step 6: Utility for colorizing label
def label_to_color(label):
    h, w = label.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    inv_color_map = {v: k for k, v in COLOR_MAP.items()}
    for idx, rgb in inv_color_map.items():
        color_mask[label == idx] = rgb
    return color_mask

# %%
CLASS_NAMES = ['Cushion', 'Armrest', 'Leg', 'Seat base', 'Backrest', 'Background']

def validate(model, dataloader, epoch):
    model.eval()
    total_iou = []
    total_psnr = []
    print(f"[Epoch {epoch}] Validating...")
    with torch.no_grad():
        for images, masks in tqdm(dataloader):
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu()

            for pred, gt in zip(preds, masks):
                ious = compute_iou(pred, gt, NUM_CLASSES)
                print("compute_iou returned:", ious)
                if ious is not None and len(ious) == len(CLASS_NAMES):
                    total_iou.append(ious)
                else:
                    print("Warning: Invalid IoU returned from compute_iou")

                pred_rgb = label_to_color(pred.numpy())
                gt_rgb = label_to_color(gt.numpy())
                psnr = compute_psnr(pred_rgb, gt_rgb)
                total_psnr.append(psnr)
    if len(total_iou) == 0:
        print("Warning: total_iou is empty!")
        iou_per_class = np.array([float('nan')] * len(CLASS_NAMES)) 
    else:
        iou_per_class = np.nanmean(np.array(total_iou), axis=0)

    # 計算指標
    iou_per_class = np.nanmean(np.array(total_iou), axis=0)
    mean_iou = np.nanmean(iou_per_class)
    mean_psnr = np.mean(total_psnr)

    # 螢幕印出
    for i, iou in enumerate(iou_per_class):
        print(f"{CLASS_NAMES[i]} IoU: {iou:.4f}")
    print(f"[Epoch {epoch}] mIoU: {mean_iou:.4f}, Mean PSNR: {mean_psnr:.2f} dB")

    # 寫入 log 檔
    
    with open(f"{output_root}/log.txt", "a") as f:
        f.write(f"[Epoch {epoch}] mIoU: {mean_iou:.4f}, Mean PSNR: {mean_psnr:.2f} dB\n")
        for i, iou in enumerate(iou_per_class):
            f.write(f"{CLASS_NAMES[i]} IoU: {iou:.4f}\n")
        f.write(f"mIoU: {mean_iou:.4f}, PSNR: {mean_psnr:.2f} dB\n\n")

    # 儲存前幾張圖的預測與 GT 結果
    # for i in range(min(5, len(preds))):  # 只儲存前 5 張以節省空間
    for i in range(len(preds)):
        pred_rgb = label_to_color(preds[i].cpu().numpy())
        gt_rgb = label_to_color(masks[i].cpu().numpy())
        cv2.imwrite(f"{output_root}/predict/epoch_{epoch}_pred_{i}.png", cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR))


# %%
# Step 8: Prediction & Save
def predict_and_save(model, input_dir, output_dir):
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    input_paths = sorted(glob(os.path.join(input_dir, "*.png")))
    for path in tqdm(input_paths, desc="Predicting"):
        img = Image.open(path).convert("RGB")
        img_tensor = TF.to_tensor(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(img_tensor)
        pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy()
        color_mask = label_to_color(pred)
        fname = os.path.basename(path)
        cv2.imwrite(os.path.join(output_dir, fname), cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))

# %%
# Step 9: Save validation results
import matplotlib.pyplot as plt

def save_val_visual(pred, gt, input_img, save_path):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    axs[0].imshow(input_img); axs[0].set_title('Input')
    axs[1].imshow(gt); axs[1].set_title('Ground Truth')
    axs[2].imshow(pred); axs[2].set_title('Prediction')
    for ax in axs: ax.axis('off')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# %%
# Step 10: Run everything
train_set = ChairDataset("./data/train/input", "./data/train/GT", target_size=TARGET_SIZE)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)

test_set = ChairDataset("./data/test/input", "./data/test/GT", target_size=TARGET_SIZE)
test_loader = DataLoader(test_set, batch_size=10, shuffle=False)

# model = UNet(NUM_CLASSES).to(device)
model = UNet(3, NUM_CLASSES).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()

for epoch in range(1, 30):
    train(model, train_loader, optimizer, criterion, epoch)
    # if epoch in [5, 10, 20, 30, 40, 50]:
    validate(model, test_loader, epoch)
    # if epoch in range(1, 51, 1):
    #     validate(model, test_loader, epoch)

predict_and_save(model, "./data/test/input", f"{output_root}/predict")



