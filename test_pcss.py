import math
import os
import random
import sys

import numpy as np
import SimpleITK as sitk
import torch
import torchvision
from sklearn.metrics import accuracy_score, auc, confusion_matrix, roc_curve

from transform import video_transforms, volume_transforms

sys.modules["torchvision.transforms.functional_tensor"] = torchvision.transforms.functional

MODEL_DIR = "<MODEL_DIR>"
DATA_ROOT = "<DATA_ROOT>"

class KZDataset_test():
    def __init__(self, path_0_local=None, path_1_local=None, path_0_global=None, path_1_global=None, transform=None, rand=False):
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
        self.data_info_local = self.data_info_0_local + self.data_info_1_local
        self.data_info_global = self.data_info_0_global + self.data_info_1_global
        self.data_transform = video_transforms.Compose([
            video_transforms.Resize(224, interpolation='bilinear'),
            video_transforms.CenterCrop(size=(224, 448)),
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
        with open(txt_path, 'r') as data:
            data_lines = data.readlines()
            for data_line in data_lines:
                data_line = data_line.replace(",", " ").replace("\n", "")
                data_line = data_line.split()
                img_pth = data_line[0]
                label = int(data_line[1])
                data_info.append((img_pth, label))
        return data_info
    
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
        elif typ == 'train':
            self.data_info_0_local = self.data_info_0_local[: math.ceil(every_z_len_0_local * ki)] + self.data_info_0_local[math.ceil(every_z_len_0_local * (ki + 1)):]
            self.data_info_1_local = self.data_info_1_local[: math.ceil(every_z_len_1_local * ki)] + self.data_info_1_local[math.ceil(every_z_len_1_local * (ki + 1)):]
            self.data_info_local = self.data_info_0_local + self.data_info_1_local
            self.data_info_0_global = self.data_info_0_global[: math.ceil(every_z_len_0_global * ki)] + self.data_info_0_global[math.ceil(every_z_len_0_global * (ki + 1)):]
            self.data_info_1_global = self.data_info_1_global[: math.ceil(every_z_len_1_global * ki)] + self.data_info_1_global[math.ceil(every_z_len_1_global * (ki + 1)):]
            self.data_info_global = self.data_info_0_global + self.data_info_1_global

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
    
def run_eval(model, loader, device):
    labels = []
    preds = []
    preds_cls = []
    model.eval()
    with torch.no_grad():
        for inputs_local, inputs_global, targets, patients in loader:
            inputs_local = inputs_local.permute(0, 2, 1, 3, 4).float()
            inputs_global = inputs_global.permute(0, 2, 1, 3, 4).float()
            contrast_video_local = inputs_local[:, :, ::2, :, 224:]
            contrast_video_global = inputs_global[:, :, ::2, :, 224:]
            B, C, T, H, W = inputs_local.shape
            gray_video_local = inputs_local[:, :, ::2, :, :224]
            gray_video_global = inputs_global[:, :, ::2, :, :224]

            contrast_video_local = contrast_video_local.to(device)
            contrast_video_global = contrast_video_global.to(device)
            gray_video_local = gray_video_local.to(device)
            gray_video_global = gray_video_global.to(device)
            targets = targets.to(device)

            output_concat, pde_loss = model(gray_video_local, gray_video_global, contrast_video_local, contrast_video_global)
            pred = output_concat[:, 1]
            _, predicted_cls = torch.max(output_concat, 1)

            labels.extend(list(targets.cpu().numpy()))
            preds.extend(list(pred.cpu().numpy()))
            preds_cls.extend(list(predicted_cls.cpu().numpy()))
    return labels, preds, preds_cls


def compute_metrics(labels, preds, preds_cls):
    acc = accuracy_score(labels, preds_cls)
    try:
        fpr, tpr, _ = roc_curve(labels, preds, pos_label=1)
        auc_val = auc(fpr, tpr)
        confu = confusion_matrix(labels, preds_cls, labels=list(set(labels)))
        sens = confu[1][1] / (confu[1][1] + confu[1][0])
        spec = confu[0][0] / (confu[0][0] + confu[0][1])
    except Exception:
        auc_val, sens, spec = 0.0, 0.0, 0.0
    return acc, auc_val, sens, spec


K = 5
val_results = []
test_results = []

for ki in range(K):
    model_path = os.path.join(MODEL_DIR, f"model_cp_3m_5fold_{ki}_best.pth")
    v = torch.load(model_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    v.to(device)
    batch_size = 4

    valset = KZDataset(
        path_0_local=f"{DATA_ROOT}/breast/data_local/data_train/list0.txt",
        path_1_local=f"{DATA_ROOT}/breast/data_local/data_train/list1.txt",
        path_0_global=f"{DATA_ROOT}/breast/data_global/data_train/list0.txt",
        path_1_global=f"{DATA_ROOT}/breast/data_global/data_train/list1.txt",
        ki=ki, K=K, typ='val', rand=False
    )
    valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=0)
    val_lab, val_pred, val_pred_cls = run_eval(v, valloader, device)
    val_acc, val_auc, val_sens, val_spec = compute_metrics(val_lab, val_pred, val_pred_cls)
    val_results.append({'fold': ki, 'acc': val_acc, 'auc': val_auc, 'sens': val_sens, 'spec': val_spec})

    testset = KZDataset_test(
        path_0_local=f"{DATA_ROOT}/breast/data_local/data_test/list0.txt",
        path_1_local=f"{DATA_ROOT}/breast/data_local/data_test/list1.txt",
        path_0_global=f"{DATA_ROOT}/breast/data_global/data_test/list0.txt",
        path_1_global=f"{DATA_ROOT}/breast/data_global/data_test/list1.txt",
        rand=False
    )
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_lab, test_pred, test_pred_cls = run_eval(v, testloader, device)
    test_acc, test_auc, test_sens, test_spec = compute_metrics(test_lab, test_pred, test_pred_cls)
    test_results.append({'model': ki, 'acc': test_acc, 'auc': test_auc, 'sens': test_sens, 'spec': test_spec})

val_acc_list = [result['acc'] for result in val_results]
val_auc_list = [result['auc'] for result in val_results]
val_sens_list = [result['sens'] for result in val_results]
val_spec_list = [result['spec'] for result in val_results]

test_acc_list = [result['acc'] for result in test_results]
test_auc_list = [result['auc'] for result in test_results]
test_sens_list = [result['sens'] for result in test_results]
test_spec_list = [result['spec'] for result in test_results]

print("Validation summary:")
for result in val_results:
    print(f"Fold {result['fold']}: ACC={result['acc']:.4f}, AUC={result['auc']:.4f}, SENS={result['sens']:.4f}, SPEC={result['spec']:.4f}")
print(f"Validation mean ACC: {np.mean(val_acc_list):.4f} ± {np.std(val_acc_list):.4f}")
print(f"Validation mean AUC: {np.mean(val_auc_list):.4f} ± {np.std(val_auc_list):.4f}")
print(f"Validation mean SENS: {np.mean(val_sens_list):.4f} ± {np.std(val_sens_list):.4f}")
print(f"Validation mean SPEC: {np.mean(val_spec_list):.4f} ± {np.std(val_spec_list):.4f}")

print("Test summary:")
for result in test_results:
    print(f"Model {result['model']}: ACC={result['acc']:.4f}, AUC={result['auc']:.4f}, SENS={result['sens']:.4f}, SPEC={result['spec']:.4f}")
print(f"Test mean ACC: {np.mean(test_acc_list):.4f} ± {np.std(test_acc_list):.4f}")
print(f"Test mean AUC: {np.mean(test_auc_list):.4f} ± {np.std(test_auc_list):.4f}")
print(f"Test mean SENS: {np.mean(test_sens_list):.4f} ± {np.std(test_sens_list):.4f}")
print(f"Test mean SPEC: {np.mean(test_spec_list):.4f} ± {np.std(test_spec_list):.4f}")
print(f"  AUC: {np.mean(val_auc_list):.4f} ± {np.std(val_auc_list):.4f}")
print(f"  Sensitivity: {np.mean(val_sens_list):.4f} ± {np.std(val_sens_list):.4f}")
print(f"  Specificity: {np.mean(val_spec_list):.4f} ± {np.std(val_spec_list):.4f}")
print("\nTest set mean results across five models:")
print(f"  Accuracy: {np.mean(test_acc_list):.4f} ± {np.std(test_acc_list):.4f}")
print(f"  AUC: {np.mean(test_auc_list):.4f} ± {np.std(test_auc_list):.4f}")
print(f"  Sensitivity: {np.mean(test_sens_list):.4f} ± {np.std(test_sens_list):.4f}")
print(f"  Specificity: {np.mean(test_spec_list):.4f} ± {np.std(test_spec_list):.4f}")

print("\nEvaluation complete.")
print("="*60)


if len(val_results) > 0 and len(test_results) > 0:

    save_path = os.path.join(MODEL_DIR, 'crossval_test_results.txt')
    with open(save_path, 'w') as f:
        f.write('Validation results per fold:\n')
        for result in val_results:
            f.write(f"Fold {result['fold']}: ACC={result['acc']:.4f}, AUC={result['auc']:.4f}, SENS={result['sens']:.4f}, SPEC={result['spec']:.4f}\n")
        f.write('\nTest results per fold:\n')
        for result in test_results:
            f.write(f"Model {result['model']}: ACC={result['acc']:.4f}, AUC={result['auc']:.4f}, SENS={result['sens']:.4f}, SPEC={result['spec']:.4f}\n")
        f.write('\nValidation mean results:\n')
        f.write(f'Average accuracy: {np.mean(val_acc_list):.4f} ± {np.std(val_acc_list):.4f}\n')
        f.write(f'Average AUC: {np.mean(val_auc_list):.4f} ± {np.std(val_auc_list):.4f}\n')
        f.write(f'Average sensitivity: {np.mean(val_sens_list):.4f} ± {np.std(val_sens_list):.4f}\n')
        f.write(f'Average specificity: {np.mean(val_spec_list):.4f} ± {np.std(val_spec_list):.4f}\n')
        f.write('\nTest mean results:\n')
        f.write(f'Average accuracy: {np.mean(test_acc_list):.4f} ± {np.std(test_acc_list):.4f}\n')
        f.write(f'Average AUC: {np.mean(test_auc_list):.4f} ± {np.std(test_auc_list):.4f}\n')
        f.write(f'Average sensitivity: {np.mean(test_sens_list):.4f} ± {np.std(test_sens_list):.4f}\n')
        f.write(f'Average specificity: {np.mean(test_spec_list):.4f} ± {np.std(test_spec_list):.4f}\n')
    print(f"Saved cross-validation and test results to {save_path}")

