import argparse
import math
import os
import random
import sys

import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import yaml

sys.modules["torchvision.transforms.functional_tensor"] = torchvision.transforms.functional

from transform import video_transforms, volume_transforms
from VideoMamba.videomamba.video_sm.models.videomamba_3m import DualVideoMambaS3_pcss_ini
from MambaS3.models.MambaS3 import MambaS3_3modal_pinn_plus_pcss_ini_feed


CONFIG_PATH = "./config/config.yaml"

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, input, target):
        bce_loss = F.binary_cross_entropy_with_logits(input, target, reduction='none')
        p_t = torch.exp(-bce_loss)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_loss = alpha_t * (1 - p_t) ** self.gamma * bce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
def parse_args():
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    parser = argparse.ArgumentParser(description="Train and test a model.")
    parser.set_defaults(**config)
    args = parser.parse_args()

    return args
class KZDataset():
    def __init__(self, path_0_local=None, path_1_local=None, path_0_global=None, path_1_global=None, ki=0, K=5, typ='train', transform=None, rand=False):
        self.data_info_0_local = self.get_img_info(path_0_local)
        self.data_info_1_local = self.get_img_info(path_1_local)
        self.data_info_0_global = self.get_img_info(path_0_global)
        self.data_info_1_global = self.get_img_info(path_1_global)
        if rand:
            random.seed(42)
            random.shuffle(self.data_info_0_local)
            random.shuffle(self.data_info_1_local)
            random.shuffle(self.data_info_0_global)
            random.shuffle(self.data_info_1_global)
        leng_0_local = len(self.data_info_0_local)
        every_z_len_0_local = leng_0_local / K
        leng_1_local = len(self.data_info_1_local)
        every_z_len_1_local = leng_1_local / K
        leng_0_global = len(self.data_info_0_global)
        every_z_len_0_global = leng_0_global / K    
        leng_1_global = len(self.data_info_1_global)
        every_z_len_1_global = leng_1_global / K

        if typ == 'val':
            self.data_info_0_local = self.data_info_0_local[math.ceil(every_z_len_0_local * ki): math.ceil(every_z_len_0_local * (ki + 1))]
            self.data_info_1_local = self.data_info_1_local[math.ceil(every_z_len_1_local * ki): math.ceil(every_z_len_1_local * (ki + 1))]
            self.data_info_local = self.data_info_0_local + self.data_info_1_local
            self.data_info_0_global = self.data_info_0_global[math.ceil(every_z_len_0_global * ki): math.ceil(every_z_len_0_global * (ki + 1))]
            self.data_info_1_global = self.data_info_1_global[math.ceil(every_z_len_1_global * ki): math.ceil(every_z_len_1_global * (ki + 1))]
            self.data_info_global = self.data_info_0_global + self.data_info_1_global
            # self.data_info = self.data_info_local + self.data_info_global
        elif typ == 'train':
            self.data_info_0_local = self.data_info_0_local[: math.ceil(every_z_len_0_local * ki)] + self.data_info_0_local[math.ceil(every_z_len_0_local * (ki + 1)):]
            self.data_info_1_local = self.data_info_1_local[: math.ceil(every_z_len_1_local * ki)] + self.data_info_1_local[math.ceil(every_z_len_1_local * (ki + 1)):]
            self.data_info_local = self.data_info_0_local + self.data_info_1_local
            self.data_info_0_global = self.data_info_0_global[: math.ceil(every_z_len_0_global * ki)] + self.data_info_0_global[math.ceil(every_z_len_0_global * (ki + 1)):]
            self.data_info_1_global = self.data_info_1_global[: math.ceil(every_z_len_1_global * ki)] + self.data_info_1_global[math.ceil(every_z_len_1_global * (ki + 1)):]
            self.data_info_global = self.data_info_0_global + self.data_info_1_global
            # self.data_info = self.data_info_local + self.data_info_global
        if typ == 'val':
            self.data_transform = video_transforms.Compose([
                video_transforms.Resize(224, interpolation='bilinear'),
                video_transforms.CenterCrop(size=(224, 448)),
                volume_transforms.ClipToTensor(),
                video_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        elif typ == 'train':
            self.data_transform = video_transforms.Compose([
                video_transforms.Resize(224, interpolation='bilinear'),
                video_transforms.RandomCrop(size=(224, 448)),
                volume_transforms.ClipToTensor(),
                video_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        self.transform = transform

    def __getitem__(self, index):
        img_pth_local, label_local = self.data_info_local[index]
        img_local = sitk.ReadImage(img_pth_local)
        img_local = sitk.GetArrayFromImage(img_local)
        img_pth_global, label = self.data_info_global[index]
        img_global = sitk.ReadImage(img_pth_global)
        img_global = sitk.GetArrayFromImage(img_global)
        patient = img_pth_global.split('\\')[-1][:-4].split('_')[0]

        img_local = self.data_transform(img_local)
        img_local = img_local.transpose(0, 1)

        img_global = self.data_transform(img_global)
        img_global = img_global.transpose(0, 1)

        return img_local, img_global, label, patient

    def __len__(self):
        return len(self.data_info_local)

    @staticmethod
    def get_img_info(txt_path):
        data_info = []
        data = open(txt_path, 'r')
        data_lines = data.readlines()
        for data_line in data_lines:
            data_line = data_line.replace(",", " ").replace("\n", "")
            data_line = data_line.split()
            img_pth = data_line[0]
            label = int(data_line[1])
            data_info.append((img_pth, label))
        return data_info
    
def train(nb_epoch, batch_size, store_name, start_epoch=0):
    exp_dir = store_name
    args = parse_args()
    mambaS3 = MambaS3_3modal_pinn_plus_pcss_ini_feed(**args.dualvideomambaS3)

    if not os.path.isdir(exp_dir):
        os.makedirs(exp_dir)
    K = 5
    for ki in range(K)[0:5]:
        trainset = KZDataset(path_0_local='<DATA_ROOT>/breast/data_local/data_train/list0.txt',
                 path_1_local='<DATA_ROOT>/breast/data_local/data_train/list1.txt',
                 path_0_global='<DATA_ROOT>/breast/data_global/data_train/list0.txt',
                 path_1_global='<DATA_ROOT>/breast/data_global/data_train/list1.txt',
                     ki=ki, K=K, typ='train', rand=False)
        valset = KZDataset(path_0_local='<DATA_ROOT>/breast/data_local/data_train/list0.txt',
               path_1_local='<DATA_ROOT>/breast/data_local/data_train/list1.txt',
               path_0_global='<DATA_ROOT>/breast/data_global/data_train/list0.txt',
               path_1_global='<DATA_ROOT>/breast/data_global/data_train/list1.txt',
                   ki=ki, K=K, typ='val', rand=False)
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
        v = DualVideoMambaS3_pcss_ini(num_classes=2,mambaS3=mambaS3,pretrained=True)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        v.to(device)
        CELoss = FocalLoss(alpha=0.35, gamma=2.2, reduction='mean')
        base_lr = 8.0e-6
        min_lr = 6.0e-7
        warmup_epochs = 4
        optimizer = optim.AdamW(v.parameters(), lr=base_lr, weight_decay=0.06)
        accumulation_steps = 4
        best_val_acc = -1.0

        def pde_weight(epoch: int) -> float:
            return max(0.3, 0.4 * math.exp(-0.12 * epoch))

        def lr_schedule(epoch: int) -> float:
            if epoch < warmup_epochs:
                return min_lr + (base_lr - min_lr) * float(epoch + 1) / float(warmup_epochs)
            progress = (epoch - warmup_epochs) / max(1, (nb_epoch - warmup_epochs))
            return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
        
        for epoch in range(start_epoch, nb_epoch):
            print('\nEpoch: %d' % epoch)
            lambda_pde = pde_weight(epoch)
            lamba_ce = 1.0 - lambda_pde
            v.train()
            train_loss = 0
            correct = 0
            total = 0
            idx = 0
            optimizer.zero_grad()
            
            for batch_idx, (inputs_local, inputs_global, targets, patients) in enumerate(trainloader):
                inputs_local = inputs_local.permute(0, 2, 1, 3, 4).float()
                inputs_global = inputs_global.permute(0, 2, 1, 3, 4).float()
                contrast_video_local = inputs_local[:, :, ::2, :, 224:]
                contrast_video_global = inputs_global[:, :, ::2, :, 224:]
                B, C, T, H, W = inputs_local.shape
                gray_video_local = inputs_local[:, :, ::2, :, :224]
                gray_video_global = inputs_global[:, :, ::2, :, :224]
                idx = batch_idx
                if gray_video_local.shape[0] < batch_size:
                    continue
                contrast_video_local = contrast_video_local.to(device)
                contrast_video_global = contrast_video_global.to(device)
                targets = targets.to(device)
                gray_video_local = gray_video_local.to(device)
                gray_video_global = gray_video_global.to(device)

                current_lr = lr_schedule(epoch)
                for group in optimizer.param_groups:
                    group['lr'] = current_lr

                output_concat, pde_loss = v(gray_video_local, gray_video_global, contrast_video_local, contrast_video_global)
                if output_concat.shape[1] == 2:
                    output_bce = output_concat[:, 1] - output_concat[:, 0]
                else:
                    output_bce = output_concat.squeeze(-1)
                targets_bce = (targets == 1).float()
                concat_loss = CELoss(output_bce, targets_bce)
                total_loss = lamba_ce * concat_loss + lambda_pde * pde_loss
                loss = total_loss / accumulation_steps
                loss.backward()
                if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(trainloader):
                    torch.nn.utils.clip_grad_norm_(v.parameters(), max_norm=0.8)
                    optimizer.step()
                    optimizer.zero_grad()
                _, predicted = torch.max(output_concat.data, 1)
                total += targets.size(0)
                correct += predicted.eq(targets.data).cpu().sum()
                train_loss += total_loss.item()
                if batch_idx % 2 == 0:
                    print(
                        'K-fold %d,Step: %d| Loss: %.3f | Acc: %.3f%% (%d/%d)' % (
                            ki, batch_idx, train_loss / (batch_idx + 1),
                            100. * float(correct) / total, correct, total))
            train_acc = 100. * float(correct) / total
            train_loss = train_loss / (idx + 1)
            with open(exp_dir + '/results_train_np_%d.txt' % ki, 'a') as file:
                file.write(
                    'K-fold %d, Iteration %d | train_acc = %.5f | train_loss = %.5f\n' % (
                        ki, epoch, train_acc, train_loss))
            valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=0)
            val_loss = 0
            correct = 0
            total = 0
            idx = 0
            v.eval()
            with torch.no_grad():
                for batch_idx, (inputs_local, inputs_global, targets, patients) in enumerate(valloader):
                    inputs_local = inputs_local.permute(0, 2, 1, 3, 4).float()
                    inputs_global = inputs_global.permute(0, 2, 1, 3, 4).float()
                    contrast_video_local = inputs_local[:, :, ::2, :, 224:]
                    contrast_video_global = inputs_global[:, :, ::2, :, 224:]
                    B, C, T, H, W = inputs_local.shape
                    gray_video_local = inputs_local[:, :, ::2, :, :224]
                    gray_video_global = inputs_global[:, :, ::2, :, :224]

                    idx = batch_idx
                    if gray_video_local.shape[0] < batch_size:
                        continue

                    contrast_video_local = contrast_video_local.to(device)
                    contrast_video_global = contrast_video_global.to(device)
                    targets = targets.to(device)
                    gray_video_local = gray_video_local.to(device)
                    gray_video_global = gray_video_global.to(device)

                    output, pde_loss = v(gray_video_local, gray_video_global, contrast_video_local, contrast_video_global)
                    if output.shape[1] == 2:
                        output_bce = output[:, 1] - output[:, 0]
                    else:
                        output_bce = output.squeeze(-1)
                    targets_bce = (targets == 1).float()
                    concat_loss = CELoss(output_bce, targets_bce)

                    total_loss = lamba_ce * concat_loss + lambda_pde * pde_loss
                    val_loss += total_loss.item()
                    _, predicted = torch.max(output.data, 1)
                    total += targets.size(0)
                    correct += predicted.eq(targets.data).cpu().sum()
            val_acc = 100. * float(correct) / total
            val_loss = val_loss / (idx + 1)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                v.cpu()
                torch.save(v, f'./{store_name}/model_cp_3m_5fold_{ki}_best.pth')
                v.to(device)
            with open(exp_dir + '/results_train_np_%d.txt' % ki, 'a') as file:
                file.write(
                    f'Epoch {epoch} | train_acc = {train_acc:.5f} | val_acc = {val_acc:.5f} | train_loss = {train_loss:.5f} | val_loss = {val_loss:.5f}\n')


train(nb_epoch=30,
    batch_size=2,
    store_name='<OUTPUT_DIR>',
    start_epoch=0)
