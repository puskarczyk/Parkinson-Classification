import argparse
import logging
import os
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import random
import glob
import re
import gc
import matplotlib.pyplot as plt
MAX_SAMPLES = 100_000

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')




def preprocess(csv_in, out_dir, max_len_sec=5, target_sr=16000):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_in)
    rows = []

    resampler_cache= {}

    for i, row in df.iterrows():
        save_path = os.path.join(out_dir, f"{i}.pt")
        if os.path.exists(save_path):
            # plik już istnieje – pomijamy
            rows.append({'path': save_path, 'sentence': row.get('sentence', '')})
            continue

        src_path = row['path']
        try:
            audio, sr = sf.read(src_path)
        except Exception as e:
            logging.warning(f"Can't read {src_path}: {e}")
            continue

        if audio.ndim == 1:
            audio = audio[:, None]

        waveform = torch.tensor(audio.T, dtype=torch.float32)

        if sr != target_sr:
            key= (sr, target_sr)
            if key not in resampler_cache:
                resampler_cache[key] = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            waveform = resampler_cache[key](waveform)

    
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        max_samples = int(max_len_sec*target_sr)
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]
        else:
            # padding do naprawy dlugosci
            pad_len = max_samples - waveform.shape[1]
            waveform = F.pad(waveform, (0, pad_len))

        torch.save(waveform, save_path)
        rows.append({'path': save_path, 'sentence': row.get('sentence', '')})


        if (i+1) % 500 == 0:
            logging.info(f"Preprocessed {i+1} files")

    out_df = pd.DataFrame(rows)
    out_csv = os.path.splitext(csv_in)[0] + '_preprocessed.csv'
    out_df.to_csv(out_csv, index=False)
    logging.info(f"Preprocessing finished, saved csv: {out_csv}")
    return out_csv


class PreprocessedAudioDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        if isinstance(csv_path, str):
            self.df = pd.read_csv(csv_path)
        else:
            self.df = csv_path
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        waveform = torch.load(row['path'])  
        if self.transform:
            waveform = self.transform(waveform)
        transcript = row.get('sentence', '')
        return waveform, waveform.clone(), transcript




def simple_collate(batch):
    inputs, targets, transcripts = zip(*batch)
    inputs=torch.stack(inputs)  #[B,C,sT]
    targets=torch.stack(targets)
    return inputs, targets, transcripts




class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=10000):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0,max_len).unsqueeze(1)   # max_len => [max_len, 1]
        div = torch.exp(torch.arange(0,dim,2)* -(torch.log(torch.tensor(10000.0))/dim))
        pe[:, 0::2]=torch.sin(position*div)
        pe[:, 1::2]=torch.cos(position*div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        seq_len = x.size(1)
        if seq_len <= self.pe.size(1):
            pe = self.pe[:, :seq_len, :]
        else:
            pe = F.interpolate(self.pe.permute(0, 2, 1), size=seq_len, mode='linear', align_corners=False).permute(0, 2, 1)
        return x+pe.to(x.device)




class RandomMask1D(nn.Module):
    def __init__(self, p=0.5, mask_len=16000):
        super().__init__()
        self.p=p
        self.mask_len=mask_len

    def forward(self, x):
        if not self.training or self.p <= 0:
            return x
        B, C, T = x.shape
        device = x.device
        mask = torch.ones_like(x, device=device)

        probs = torch.rand(B, device=device)
        for i in range(B):
            if probs[i] < self.p:
                if T <= self.mask_len:
                    mask[i]=0
                else:
                    start = torch.randint(0, T - self.mask_len + 1, (1,), device=device).item()
                    mask[i, :, start:start + self.mask_len]= 0
        return x * mask



class RandomMask2D(nn.Module):
    def __init__(self, p=0.5, mask_time=10):
        super().__init__()
        self.p=p
        self.mask_time=mask_time

    def forward(self, x):
        if not self.training or self.p <= 0:
            return x
        B, C, H, W = x.shape
        device = x.device
        mask = torch.ones_like(x, device=device)
        probs = torch.rand(B, device=device)
        for i in range(B):
            if probs[i] < self.p:
                tlen = min(self.mask_time, W)
                start = torch.randint(0, W - tlen + 1, (1,), device=device).item()
                mask[i, :, :, start:start + tlen]= 0
        return x * mask




#1D

class AudioEncoder1D(nn.Module):
    def __init__(self, input_dim=1, embed_dim=128, conv_dim=64, depth=6, nhead=8, max_len=16000):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, conv_dim, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(conv_dim),
            nn.ReLU(),
            nn.Conv1d(conv_dim, embed_dim, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU()
        )
        self.pos_enc = PositionalEncoding(embed_dim, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=nhead, dim_feedforward=512, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):
        x=self.cnn(x)
        x=x.permute(0, 2, 1)
        x=self.pos_enc(x)
        x=self.encoder(x)
        return x

class AudioDecoder1D(nn.Module):
    def __init__(self, embed_dim=128, hidden_dim=128, output_dim=1):
        super().__init__()
        self.decoder= nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        B, T, D = x.shape
        out= self.decoder(x)
        out = out.permute(0, 2, 1)
        return out



class AudioAutoencoder1D(nn.Module):
    def __init__(self, input_dim=1, embed_dim=128, depth=6, nhead=8, max_len=16000, mask_p=0.5, mask_len=16000):
        super().__init__()
        self.mask = RandomMask1D(p=mask_p, mask_len=mask_len)
        self.encoder = AudioEncoder1D(input_dim=input_dim, embed_dim=embed_dim, depth=depth, nhead=nhead, max_len=max_len)
        self.decoder = AudioDecoder1D(embed_dim, output_dim=input_dim)

    def forward(self, x):
        x_masked = self.mask(x)
        z = self.encoder(x_masked)
        out = self.decoder(z)
        return out




# 2D


class AudioEncoder2D(nn.Module):
    def __init__(self, in_channels=1, embed_dim=128, patch_size=4, depth=6, nhead=8):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU()
        )
        self.patch_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_enc = PositionalEncoding(embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=nhead, dropout=0.1)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.patch_size = patch_size

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.patch_proj(x)
        B, D, H_p, W_p = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.pos_enc(x)
        x = x.permute(1, 0, 2)
        encoded = self.encoder(x).permute(1, 0, 2)
        return encoded, H_p, W_p


class AudioDecoder2D(nn.Module):
    def __init__(self, embed_dim=128, out_channels=1, patch_size=4):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim*2, patch_size*patch_size*out_channels)
        )
        self.out_channels = out_channels
        self.patch_size = patch_size

    def forward(self, x, H_p, W_p):
        B, N, D = x.shape
        #assert N == H_p * W_p, f"mismatch: N={N}, H_p*W_p={H_p*W_p}"
        x = self.decoder(x)
        x = x.view(B, H_p, W_p, self.out_channels, self.patch_size, self.patch_size)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous().view(B, self.out_channels, H_p * self.patch_size, W_p * self.patch_size)
        return x


class AudioAutoencoder2D(nn.Module):
    def __init__(self, in_channels=1, embed_dim=128, patch_size=4, depth=6, nhead=8, mask_p=0.5, mask_time=10):
        super().__init__()
        self.mask = RandomMask2D(p=mask_p, mask_time=mask_time)
        self.encoder = AudioEncoder2D(in_channels, embed_dim, patch_size, depth, nhead)
        self.decoder = AudioDecoder2D(embed_dim, in_channels, patch_size)

    def forward(self, x):
        x_masked = self.mask(x)
        z, H_p, W_p = self.encoder(x_masked)
        return self.decoder(z, H_p, W_p)


# zapis checkpointow

def save_checkpoint(path, state):
    torch.save(state, path)
    logging.info(f"Checkpoint saved: {path}")


def find_latest_checkpoint(pattern):
    ch = sorted(glob.glob(pattern), key=lambda x: int(re.search(r"(\d+)", x).group(1)) if re.search(r"(\d+)", x) else 0)
    return ch[-1] if ch else None



# Trening 1D

def train_1d(csv_path, checkpoint_path, resume=False, batch_size=8, epochs=50, lr=1e-4, num_workers=0, device=None, chunk_size=500, save_every=5, mask_p=0.5, mask_len=16000):
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    logging.info(f"Training 1D on device {device}")
    best_path = checkpoint_path.replace('last_', 'best_')

    model = AudioAutoencoder1D(input_dim=1, embed_dim=128, depth=6, nhead=8, max_len=16000, mask_p=mask_p, mask_len=400).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    
    start_epoch=0
    start_chunk=0
    start_batch=0
    train_losses=[]
    val_losses=[]
    best_val=float('inf')

    if resume and os.path.exists(checkpoint_path):
        ck = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scheduler.load_state_dict(ck['scheduler_state_dict'])
        start_epoch = ck.get('epoch', 0) 
        start_chunk = ck.get('chunk_idx', 0)
        start_batch = ck.get('batch_idx', 0)
        train_losses = ck.get('train_losses', [])
        val_losses = ck.get('val_losses', [])
        best_val = ck.get('best_val_loss', best_val)
        logging.info(f"Resumed from checkpoint {checkpoint_path}: epoch {start_epoch}, chunk {start_chunk}, batch {start_batch}")



    full_df = pd.read_csv(csv_path)
    logging.info(f"Loaded CSV with {len(full_df)} samples")

    if len(full_df) > MAX_SAMPLES:
        full_df = full_df.sample(n=MAX_SAMPLES, random_state=42).reset_index(drop=True)
        logging.info(f"Subsampled to {len(full_df)} samples")


    for epoch in range(start_epoch, epochs):
        model.train()
        running = 0.0
        chunk_idx = 0
        num_batches=0

        

        chunk_iter =(
            full_df[i:i+chunk_size]
            for i in range(0, len(full_df), chunk_size)
        )


        for chunk_idx, chunk in enumerate(chunk_iter):
            if epoch == start_epoch and chunk_idx < start_chunk:
                continue

            dataset = PreprocessedAudioDataset(chunk)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=simple_collate, num_workers=num_workers, pin_memory=True)

            logging.info(f"Epoch {epoch} | Chunk {chunk_idx} | size={len(dataset)} | batches={len(loader)}")

            for batch_idx, (masked, target, _) in enumerate(loader):
                if epoch == start_epoch:
                    if chunk_idx < start_chunk: 
                        continue
                    if chunk_idx == start_chunk and batch_idx < start_batch:
                        continue

                masked = masked.to(device)
                target = target.to(device)

                optimizer.zero_grad()
                output = model(masked)

                # dopasowanie wymiarow
                if output.shape != target.shape:
                    min_T = min(output.shape[-1], target.shape[-1])
                    output = output[..., :min_T]
                    target = target[..., :min_T]

                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                running += loss.item()
                num_batches += 1

                if batch_idx %50 == 0:
                    logging.info( f"Epoch {epoch} | Chunk {chunk_idx} | Batch {batch_idx}/{len(loader)} | Loss {loss.item():.6f}")

                if batch_idx % save_every == 0:
                    torch.save(
                        {
                            "epoch": epoch,
                            "chunk_idx": chunk_idx,
                            "batch_idx": batch_idx + 1,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(),
                            "train_losses": train_losses,
                            "val_losses": val_losses,
                            "best_val_loss": best_val,
                        },
                        checkpoint_path,
                    )

            
            torch.save(
                {
                    "epoch": epoch,
                    "chunk_idx": chunk_idx,
                    "batch_idx": 0,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "best_val_loss": best_val,
                },
                checkpoint_path,
            )

            start_chunk=0
            start_batch =0

            del dataset, loader, chunk
            gc.collect()
            torch.cuda.empty_cache()

        avg_train = running / max(1, num_batches)
        train_losses.append(avg_train)


        # walidacja 

        model.eval()
        val_loss = 0.0
        val_batches =0
        with torch.no_grad():
            #for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
            for i in range (0, len(full_df), chunk_size):
                chunk = full_df[i:i+chunk_size] 
                sample = chunk.sample(frac=0.1)
                if len(sample) == 0:
                    continue
                dataset = PreprocessedAudioDataset(sample)
                loader = DataLoader(dataset, batch_size=batch_size, collate_fn=simple_collate, num_workers=num_workers)
                for masked, target, _ in loader:
                    masked = masked.to(device)
                    target = target.to(device)
                    output = model(masked)
                    if output.shape != target.shape:
                        min_T = min(output.shape[-1], target.shape[-1])
                        output = output[..., :min_T]
                        target = target[..., :min_T]
                    val_loss += criterion(output, target).item()
                    val_batches += 1
                
                break

        avg_val = val_loss / max(1, val_batches)
        val_losses.append(avg_val)
        scheduler.step(avg_val)

        logging.info(f"Epoch {epoch}: | Train {avg_train:.6f} | Val {avg_val:.6f}")

        if avg_val < best_val:
            best_val = avg_val
            torch.save(
                {
                    "epoch": epoch,
                    "chunk_idx": 0,
                    "batch_idx": 0,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "best_val_loss": best_val,
                },
                best_path,
            )

        

    return train_losses, val_losses



# Trening 2D

def train_2d(csv_path, checkpoint_path, resume=False, batch_size=16, epochs=100, lr=1e-4, num_workers=0, device=None, chunk_size=5000, save_every=5, mask_p=0.5, mask_time=10):
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    logging.info(f"Training 2D on device {device}")

    model = AudioAutoencoder2D(in_channels=1, embed_dim=128, patch_size=4, depth=6, nhead=8, mask_p=mask_p, mask_time=mask_time).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val= float('inf')
    start_epoch=0
    start_chunk=0
    start_batch=0
    train_losses=[]
    val_losses=[]

    if resume and os.path.exists(checkpoint_path):
        ck = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scheduler.load_state_dict(ck['scheduler_state_dict'])
        best_val = ck.get('best_val_loss', best_val)
        start_epoch = ck.get('epoch', 0) + 1
        start_chunk = ck.get('chunk_idx', 0)
        start_batch = ck.get('batch_idx', 0)
        train_losses = ck.get('train_losses', [])
        val_losses = ck.get('val_losses', [])
        logging.info(f"Resumed from checkpoint {checkpoint_path}: epoch {start_epoch}, chunk {start_chunk}, batch {start_batch}")

    mel_transform = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, win_length=400, hop_length=160, n_mels=80)

    full_df = pd.read_csv(csv_path)
    logging.info(f"Loaded CSV with {len(full_df)} samples")

    if len(full_df) > MAX_SAMPLES:
        full_df = full_df.sample(n=MAX_SAMPLES, random_state=42).reset_index(drop=True)
        logging.info(f"Subsampled to {len(full_df)} samples")

    for epoch in range(start_epoch, epochs):
        model.train()
        running = 0.0
        chunk_idx = 0

        for i in range(0, len(full_df), chunk_size):
            chunk = full_df.iloc[i:i+chunk_size]


            dataset = PreprocessedAudioDataset(chunk, transform=None)
            """
            def mel_collate(batch):
                inputs, targets, transcripts = zip(*batch)
                mels = []
                for w in inputs:
                    m = mel_transform(w)
                    mels.append(m)
                mels = torch.stack(mels) 
                mels = mels.unsqueeze(1)
                targets_m = []
                for w in targets:
                    t = mel_transform(w)
                    targets_m.append(t)
                targets_m = torch.stack(targets_m).unsqueeze(1)
                return mels, targets_m, transcripts
            """
            def mel_collate(batch):
                inputs, targets, transcripts = zip(*batch)
                mels = torch.stack([mel_transform(w) for w in inputs])
                targets_m = torch.stack([mel_transform(w) for w in targets])
                if mels.dim() == 3:
                    mels= mels.unsqueeze(1)
                    targets_m =targets_m.unsqueeze(1)
                return mels, targets_m, transcripts

            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=mel_collate, num_workers=num_workers, pin_memory=True)
            logging.info(f"Chunk {chunk_idx} | dataset size = {len(dataset)}")
            logging.info(f"Chunk {chunk_idx} | batches = {len(loader)}")

            for batch_idx, (masked, target, _) in enumerate(loader):
                if epoch == start_epoch and chunk_idx == start_chunk and batch_idx < start_batch:
                    continue

                masked = masked.to(device)
                target = target.to(device)

                optimizer.zero_grad()
                output = model(masked)

                # dopasowanie ksztaltu
                if output.shape != target.shape:
                    min_H = min(output.shape[2], target.shape[2])
                    min_W = min(output.shape[3], target.shape[3])
                    output = output[:, :, :min_H, :min_W]
                    target = target[:, :, :min_H, :min_W]

                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                running += loss.item()

            chunk_idx += 1
            del dataset, loader, chunk
            gc.collect()
            torch.cuda.empty_cache()

        avg_train = running / max(1, chunk_idx)
        train_losses.append(avg_train)

        # walidacja
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for i in range(0, len(full_df), chunk_size):
                chunk = full_df.iloc[i:i+chunk_size]
                sample = chunk.sample(frac=0.1, random_state=42)

                if len(sample) == 0:
                    continue
                dataset = PreprocessedAudioDataset(sample)
                loader = DataLoader(dataset, batch_size=batch_size, collate_fn=lambda b: mel_collate(b), num_workers=num_workers)
                for masked, target, _ in loader:
                    masked = masked.to(device)
                    target = target.to(device)
                    output = model(masked)
                    if output.shape != target.shape:
                        min_H = min(output.shape[2], target.shape[2])
                        min_W = min(output.shape[3], target.shape[3])
                        output = output[:, :, :min_H, :min_W]
                        target = target[:, :, :min_H, :min_W]
                    val_loss += criterion(output, target).item()
                    val_batches += 1
                del dataset, loader, chunk
                break

        avg_val = val_loss / max(1, val_batches)
        val_losses.append(avg_val)
        scheduler.step(avg_val)

        logging.info(f"Epoch {epoch+1}: Train {avg_train:.6f}, Val {avg_val:.6f}")

        state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'chunk_idx': chunk_idx,
            'batch_idx': 0
        }

        if avg_val < best_val:
            best_val = avg_val
            state['best_val_loss'] = best_val
            save_checkpoint(checkpoint_path, state)

        if (epoch + 1) % save_every == 0:
            tmp = checkpoint_path.replace('.pt', f'_epoch_{epoch+1}.pt')
            save_checkpoint(tmp, state)

    return train_losses, val_losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preprocess', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--csv', type=str, default='commonvoice.csv')
    parser.add_argument('--out_dir', type=str, default='preprocessed')
    parser.add_argument('--max_len_sec', type=float, default=5.0)
    parser.add_argument('--mode', choices=['1d', '2d'], default='2d')
    parser.add_argument('--checkpoint', type=str, default='last_checkpoint_2d_v2.pt')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    if args.preprocess:
        out_csv = preprocess(args.csv, args.out_dir, max_len_sec=args.max_len_sec)
        logging.info(f"Preprocess done -> {out_csv}")

    if args.train:
        preprocessed_csv = args.csv
        if preprocessed_csv.endswith('.csv') and '_preprocessed' not in preprocessed_csv:
            # znajdz preprocessing
            candidate = os.path.splitext(preprocessed_csv)[0] + '_preprocessed.csv'
            if os.path.exists(candidate):
                preprocessed_csv = candidate
            else:
                logging.error("Nie znaleziono preprocessed csv. Uruchom preprocess najpierw.")
                return

        if args.mode == '1d':
            train_losses, val_losses = train_1d(preprocessed_csv, args.checkpoint, resume=args.resume, batch_size=args.batch_size, epochs=args.epochs, num_workers=args.num_workers)
        else:
            train_losses, val_losses = train_2d(preprocessed_csv, args.checkpoint, resume=args.resume, batch_size=args.batch_size, epochs=args.epochs, num_workers=args.num_workers)

        # save losses plot
        plt.figure(figsize=(6,4))
        plt.plot(train_losses, label='train')
        plt.plot(val_losses, label='val')
        plt.legend()
        plt.xlabel('epoch')
        plt.ylabel('loss')
        out_plot = os.path.join('/net/storage/pr3/plgrid/plggmiadl/puskarczyk', f'loss_{args.mode}.png')
        plt.savefig(out_plot, dpi=200)
        logging.info(f"Loss plot saved: {out_plot}")

if __name__ == '__main__':
    main()
