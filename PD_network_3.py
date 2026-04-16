import os
import re
import random
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import soundfile as sf
import matplotlib.pyplot as plt
import numpy as np

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


BASE_DATA_DIR = os.getenv("DATA_DIR", "./data") 
patologicas_dir = os.path.join(BASE_DATA_DIR, "merged_patologicas")
control_dir = os.path.join(BASE_DATA_DIR, "merged_control")
OUT_DIR = "/net/storage/pr3/plgrid/YOUR_USER_HERE"
PLOT_DIR = os.path.join(OUT_DIR, "plots_v5")
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def extract_patient(filename):
    m = re.match(r"(AVPEPUDEAC\d+)", filename)
    if m:
        return m.group(1), 0  # control
    m = re.match(r"(AVPEPUDEA\d+)", filename)
    if m:
        return m.group(1), 1  # patologicas
    return None, None


def collect_patients(data_dir):
    patients = {}
    for f in os.listdir(data_dir):
        if not f.endswith(".wav"):
            continue
        pid, label = extract_patient(f)
        if pid is None:
            continue
        patients.setdefault(pid, {"label": label, "files": []})
        patients[pid]["files"].append(os.path.join(data_dir, f))
    return patients


def split_by_patients(patients, seed=42):
    keys = list(patients.keys())
    random.Random(seed).shuffle(keys)

    train_p, test_p = train_test_split(keys, test_size=0.2, random_state=seed)
    train_p, val_p = train_test_split(train_p, test_size=0.2, random_state=seed)

    def collect(plist):
        files, labels = [], []
        for p in plist:
            files.extend(patients[p]["files"])
            labels.extend([patients[p]["label"]] * len(patients[p]["files"]))
        return files, labels

    return collect(train_p), collect(val_p), collect(test_p)

class AudioDataset1D(Dataset):
    def __init__(self, files, labels, sr=16000, max_len=16000):
        self.files = files
        self.labels = labels
        self.sr = sr
        self.max_len = max_len

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        audio, sr = sf.read(self.files[idx])
        audio = torch.tensor(audio).float()
        if audio.ndim > 1:
            audio = audio.mean(dim=0)

        #normalizacja [-1,1]
        audio=audio / (audio.abs().max() + 1e-9)

        if sr != self.sr:
            audio = torchaudio.functional.resample(audio, sr, self.sr)

        audio = audio[:self.max_len]
        audio = F.pad(audio, (0, self.max_len - audio.shape[0]))

        return audio.unsqueeze(0), self.labels[idx]


def collate_1d(batch):
    x, y = zip(*batch)
    return torch.stack(x), torch.tensor(y)


class AudioDataset2D(Dataset):
    def __init__(self, files, labels, sr=16000, max_len=16000, n_mels=80):
        self.files = files
        self.labels = labels
        self.sr = sr
        self.max_len = max_len
        self.mel = torchaudio.transforms.MelSpectrogram(sr, n_mels=n_mels)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        audio, sr = sf.read(self.files[idx])
        audio = torch.tensor(audio).float()
        if audio.ndim > 1:
            audio = audio.mean(dim=0)

        #normalizacja [-1,1]
        audio=audio / (audio.abs().max() + 1e-9)

        if sr != self.sr:
            audio = torchaudio.functional.resample(audio, sr, self.sr)

        audio = audio[:self.max_len]
        audio = F.pad(audio, (0, self.max_len - audio.shape[0]))

        mel = self.mel(audio.unsqueeze(0)).cpu()
        return mel, self.labels[idx]


def collate_2d(batch):
    x, y = zip(*batch)
    return torch.stack(x), torch.tensor(y)



class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 5, 2, 2),
            nn.ReLU(),
            nn.Conv1d(16, 32, 5, 2, 2),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, 2, 2),
            nn.ReLU(),
        )
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.net(x)
        x = x.mean(dim=2)
        return self.fc(x)



#fine-tuning
from CommonVoiceTraining_4 import AudioAutoencoder1D, AudioAutoencoder2D


# 1D
class FinetuningClassifier1D(nn.Module):
    def __init__(self, pretrained_model, num_classes, device="cuda"):
        super().__init__()
        self.encoder = pretrained_model.encoder
        self.device = device

        embed_dim = self.encoder.encoder.layers[0].linear1.in_features
    
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim*2),
            nn.Dropout(0.1),   
            nn.Linear(embed_dim*2, num_classes).to(device)
        )

    def forward(self, x):
        x = x.to(self.device)
        z = self.encoder(x)  
        mean_pool = z.mean(dim=1)  #pool
        max_pool, _ = z.max(dim=1)
        pool = torch.cat([mean_pool, max_pool], dim=1)
        #pool = F.layer_norm(pool, pool.shape[1:])
        return self.classifier(pool)


def train_classifier1d(pretrained_1d_path, train_dataset, val_dataset, num_speakers, batch_size=8, lr=1e-4, device="cuda"):
    checkpoint = torch.load(pretrained_1d_path, map_location="cpu")
    state_dict = checkpoint["model_state_dict"]

    pretrained_model = AudioAutoencoder1D(input_dim=1, embed_dim=128, depth=6, nhead=8, max_len=16000, mask_p=0.5, mask_len=400)
    pretrained_model.load_state_dict(state_dict)
    pretrained_model.to(device)

    
    # zamrożenie enkodera
    for p in pretrained_model.encoder.parameters():
        p.requires_grad = False
    
    #rozmrazamy ostatnia warstwe enkodera
    for name, p in pretrained_model.encoder.named_parameters():
        if "layers.4" in name or "layers.5" in name:
            p.requires_grad=True

    classifier = FinetuningClassifier1D(pretrained_model, num_classes=num_speakers)
    classifier.to(device)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_1d)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_1d)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, classifier.parameters()), lr=lr)

    best_val_acc = 0.0
    val_acc_1d = []

    for epoch in range(50):
        classifier.train()
        total_loss, correct, total = 0, 0, 0
        for audio, label in train_loader:
            audio, label = audio.to(device), label.to(device)
            optimizer.zero_grad()
            logits = classifier(audio)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == label).sum().item()
            total += label.size(0)

            torch.cuda.empty_cache()

        train_acc = correct / total

        # walidacja
        classifier.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for audio, label in val_loader:
                audio, label = audio.to(device), label.to(device)
                logits = classifier(audio)
                pred = logits.argmax(dim=1)
                val_correct += (pred == label).sum().item()
                val_total += label.size(0)

                torch.cuda.empty_cache()

        val_acc = val_correct / val_total
        val_acc_1d.append(val_acc)

        logging.info(f"1D: Epoch {epoch}: loss={total_loss:.4f}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(classifier.state_dict(), "best_classifier_1d.pt")
            logging.info("nowy najlepszy checkpoint")

    return classifier, val_acc_1d


#  2D

class FinetuningClassifier2D(nn.Module):
    def __init__(self, pretrained_model, num_classes, device="cuda"):
        super().__init__()
        self.encoder = pretrained_model.encoder
        self.device = device
        
        embed_dim = self.encoder.encoder.layers[0].linear1.in_features
        
        #print(f"Detected encoder embed_dim: {embed_dim}")
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes).to(device)

    def forward(self, x):
        x = x.to(self.device)
        z, H_p, W_p = self.encoder(x)  
        pool = z.mean(dim=1)  
        pool = self.norm(pool)
        return self.classifier(pool)


    


def train_classifier2d(pretrained_2d_path, train_dataset, val_dataset, num_speakers, batch_size=8, lr=1e-4, device="cuda"):
    checkpoint = torch.load(pretrained_2d_path, map_location="cpu")
    state_dict = checkpoint["model_state_dict"]

    #in_channels_ckpt = state_dict["encoder.cnn.0.weight"].shape[1]
    #embed_dim_ckpt = state_dict["encoder.cnn.0.weight"].shape[0]

    pretrained_model = AudioAutoencoder2D(in_channels=1, embed_dim=128, patch_size=4, depth=6, nhead=8, mask_p=0.5, mask_time=10)
    pretrained_model.load_state_dict(state_dict)
    pretrained_model.to(device)


    # zamrożenie enkodera
    for p in pretrained_model.encoder.parameters():
        p.requires_grad = False
  
    #rozmrazamy ostatnia warstwe enkodera
    for name, p in pretrained_model.encoder.named_parameters():
        if "layers.4" in name or "layers.5" in name:
            p.requires_grad=True

    classifier = FinetuningClassifier2D(pretrained_model, num_classes=num_speakers)
    classifier.to(device)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_2d)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_2d)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, classifier.parameters()), lr=lr)

    best_val_acc = 0.0
    val_acc_2d = []

    for epoch in range(50):
        classifier.train()
        total_loss, correct, total = 0, 0, 0
        for mel, label in train_loader:
            mel, label = mel.to(device), label.to(device)
            optimizer.zero_grad()
            logits = classifier(mel)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == label).sum().item()
            total += label.size(0)

            torch.cuda.empty_cache()

        train_acc = correct / total

        # walidacja
        classifier.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for mel, label in val_loader:
                mel, label = mel.to(device), label.to(device)
                logits = classifier(mel)
                pred = logits.argmax(dim=1)
                val_correct += (pred == label).sum().item()
                val_total += label.size(0)

                torch.cuda.empty_cache()

        val_acc = val_correct / val_total
        val_acc_2d.append(val_acc)

        logging.info(f"2D: Epoch {epoch}: loss={total_loss:.4f}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(classifier.state_dict(), "best_classifier_2d.pt")
            logging.info("nowy najlepszy checkpoint")

    return classifier, val_acc_2d


def train(model, train_dl, val_dl, epochs=50):
    model.to(DEVICE)
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    for ep in range(epochs):
        model.train()
        total_loss, corr, tot = 0,0,0

        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()

            total_loss += loss.item()
            corr += (out.argmax(1) == y).sum().item()
            tot += y.size(0)

        train_loss = total_loss / len(train_dl)
        train_acc = corr/tot

        model.eval()
        total_loss, corr, tot = 0,0,0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                loss = loss_fn(out,y)

                total_loss += loss.item()
                corr += (out.argmax(1) == y).sum().item()
                tot += y.size(0)

        val_loss = total_loss/len(val_dl)
        val_acc = corr/tot
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        logging.info(f"Epoch {ep}: "
                     f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                     f"train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "best.pt"))

    return history




#Wukresy


def evaluate_and_confusion(model, dataloader, device, title, fname):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(1)

            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)
    acc = cm.trace() / cm.sum()

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["control", "pathological"]
    )

    disp.plot(cmap="Blues")
    plt.title(f"{title} (acc={acc:.3f})")
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, fname)
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"[SAVED] {path}")
    return acc

 


def plot_all_histories(baseline_hist, acc_1d, acc_2d):
    plt.figure(figsize=(7,5))

    plt.plot(baseline_hist, label="Baseline CNN", linewidth=2)
    plt.plot(acc_1d, label="Fine-tuning 1D", linewidth=2)
    plt.plot(acc_2d, label="Fine-tuning 2D", linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "val_accuracy_comparison.png")
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"[SAVED] {path}")


def plot_test_accuracy(acc_baseline, acc_1d, acc_2d):
    labels = ["Baseline CNN", "Fine-tuning 1D", "Fine-tuning 2D"]
    accs = [acc_baseline, acc_1d, acc_2d]

    plt.figure(figsize=(6,4))
    bars = plt.bar(labels, accs)

    plt.ylabel("Test Accuracy")
    plt.ylim(0,1)
    plt.title("Test Accuracy Comparison")

    for b in bars:
        h = b.get_height()
        plt.text(b.get_x()+b.get_width()/2, h+0.01, f"{h:.2f}",
                 ha="center", va="bottom")

    plt.grid(axis="y")
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "test_accuracy_comparison.png")
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"[SAVED] {path}")

def plot_loss_curves(history, title, fname):
    plt.figure(figsize=(7,5))
    plt.plot(history["train_loss"], label="Train Loss", linewidth=2)
    plt.plot(history["val_loss"], label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, fname), dpi=200)
    plt.close()

def plot_overfitting_gap(history, title, fname):
    gap = [
        t - v for t, v in zip(
            history["train_loss"],
            history["val_loss"]
        )
    ]

    plt.figure(figsize=(7,5))
    plt.plot(gap, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss − Val Loss")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, fname), dpi=200)
    plt.close()


from sklearn.metrics import roc_curve, auc

def evaluate_with_probs(model, dataloader, device):
    model.eval()
    y_true, y_prob = [], []

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[:,1]

            y_true.extend(y.cpu().numpy())
            y_prob.extend(probs.cpu().numpy())

    return np.array(y_true), np.array(y_prob)


def plot_roc(y_true, y_prob, title, fname):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1], [0,1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, fname), dpi=200)
    plt.close()

    return roc_auc

def plot_confidence_hist(y_true, y_prob, title, fname):
    plt.figure(figsize=(7,5))

    plt.hist(y_prob[y_true==0], bins=30, alpha=0.6, label="control")
    plt.hist(y_prob[y_true==1], bins=30, alpha=0.6, label="pathological")

    plt.xlabel("P(pathological)")
    plt.ylabel("Count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, fname), dpi=200)
    plt.close()


if __name__ == "__main__":

    pat = collect_patients(patologicas_dir)
    ctrl = collect_patients(control_dir)
    all_patients = {**pat, **ctrl}

    (tr_f, tr_l), (va_f, va_l), (te_f, te_l) = split_by_patients(all_patients)


    train_ds = AudioDataset1D(tr_f, tr_l)
    val_ds   = AudioDataset1D(va_f, va_l)
    test_ds  = AudioDataset1D(te_f, te_l)

    train_dl = DataLoader(train_ds, 8, shuffle=True, collate_fn=collate_1d)
    val_dl   = DataLoader(val_ds, 8, collate_fn=collate_1d)
    test_dl  = DataLoader(test_ds, 8, collate_fn=collate_1d)

    model = AudioCNN()
    history = train(model, train_dl, val_dl)

    plot_loss_curves(
        history,
        title="Baseline CNN – Train vs Validation Loss",
        fname="loss_baseline.png"
    )

    plot_overfitting_gap(
        history,
        title="Baseline CNN – Overfitting Gap",
        fname="overfitting_gap_baseline.png"
    )

    acc_baseline = evaluate_and_confusion(
        model, test_dl, DEVICE,
        title="Baseline CNN",
        fname="confusion_baseline.png"
    )

    y_true, y_prob = evaluate_with_probs(model, test_dl, DEVICE)

    auc_baseline = plot_roc(
        y_true, y_prob,
        title="Baseline CNN – ROC",
        fname="roc_baseline.png"
    )

    plot_confidence_hist(
        y_true, y_prob,
        title="Baseline CNN – Confidence",
        fname="conf_baseline.png"
    )



# fine-tuning
    classifier_1d, val_acc_1d = train_classifier1d(
        "last_checkpoint_1d_v2.pt",
        AudioDataset1D(tr_f, tr_l),
        AudioDataset1D(va_f, va_l),
        num_speakers=2,
        device=DEVICE
    )

    test_dl_1d = DataLoader(AudioDataset1D(te_f, te_l), 8, collate_fn=collate_1d)


    acc_1d = evaluate_and_confusion(
        classifier_1d, test_dl_1d, DEVICE,
        title="Fine-tuning 1D",
        fname="confusion_finetune_1d.png"
    )

    y_true_1d, y_prob_1d = evaluate_with_probs(classifier_1d, test_dl_1d, DEVICE)

    auc_1d = plot_roc(
        y_true_1d, y_prob_1d,
        title="Fine-tuning 1D – ROC",
        fname="roc_finetune_1d.png"
    )

    plot_confidence_hist(
        y_true_1d, y_prob_1d,
        title="Fine-tuning 1D – Confidence",
        fname="conf_finetune_1d.png"
    )




    classifier_2d, val_acc_2d = train_classifier2d(
        "last_checkpoint_2d_v2.pt",
        AudioDataset2D(tr_f, tr_l),
        AudioDataset2D(va_f, va_l),
        num_speakers=2,
        device=DEVICE
    )

    test_dl_2d = DataLoader(AudioDataset2D(te_f, te_l), 8, collate_fn=collate_2d)

    acc_2d = evaluate_and_confusion(
        classifier_2d, test_dl_2d, DEVICE,
        title="Fine-tuning 2D",
        fname="confusion_finetune_2d.png"
    )


    y_true_2d, y_prob_2d = evaluate_with_probs(classifier_2d, test_dl_2d, DEVICE)

    auc_2d = plot_roc(
        y_true_2d, y_prob_2d,
        title="Fine-tuning 2D – ROC",
        fname="roc_finetune_2d.png"
    )

    plot_confidence_hist(
        y_true_2d, y_prob_2d,
        title="Fine-tuning 2D – Confidence",
        fname="conf_finetune_2d.png"
    )




    #porownanie
    plot_all_histories(history["val_acc"], val_acc_1d, val_acc_2d)

    plot_test_accuracy(acc_baseline, acc_1d, acc_2d)

    print("\n===== SUMMARY =====")
    print(f"Baseline   acc={acc_baseline:.3f}, AUC={auc_baseline:.3f}")
    print(f"FT 1D      acc={acc_1d:.3f}, AUC={auc_1d:.3f}")
    print(f"FT 2D      acc={acc_2d:.3f}, AUC={auc_2d:.3f}")