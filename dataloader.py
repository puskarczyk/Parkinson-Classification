from pydub import AudioSegment
from pathlib import Path

def convert_mp3_to_wav(clips_path):
  clips_path = Path(clips_path)

  for mp3_file in clips_path.glob("*.mp3"):
    wav_file = mp3_file.with_suffix(".wav")
    try:
      sound = AudioSegment.from_mp3(mp3_file)
      sound.export(wav_file, format="wav")
      print("Skonwertowano: {mp3_file.name}")
    except Exception as e:
      print(f"Blad podczas konwersji {mp3_file.name}: {e}")



import pandas as pd

def convert_tsv_to_csv(cv_path, output_csv='commonvoice.csv'):
    cv_path = Path(cv_path)
    tsv_path = cv_path/'validated.tsv'
    clips_path = cv_path/'clips'

    df = pd.read_csv(tsv_path, sep='\t', usecols=['path', 'sentence'])
    df.dropna(subset=['sentence'], inplace=True)
    df['path'] = df['path'].apply(lambda p: str(clips_path/Path(p).with_suffix(".wav")))   #zmiana rozszerzenie pliku
    df = df[df['path'].apply(lambda p: Path(p).exists())]
    df.to_csv(output_csv, index=False)


import os

base_path = os.getenv("CV_DATA_PATH", "./data/common_voice")
clips_dir = os.path.join(base_path, "clips")    
convert_mp3_to_wav(clips_dir)
convert_tsv_to_csv(base_path, output_csv="commonvoice.csv")



import torch
from torch.utils.data import Dataset
import torchaudio
import random

class MaskedCommonVoiceDataset(Dataset):
    def __init__(self, csv_path, mode='waveform', mask_prob=0.5, mask_length=16000, transform=None, target_transform=None):
            self.data=pd.read_csv(csv_path)
            self.mode=mode
            self.mask_prob=mask_prob
            self.mask_length=mask_length
            self.transform=transform
            self.target_transform=target_transform

            #melspectogram
            if self.mode == 'melspec':
                  self.melspec_transform = torchaudio.transforms.MelSpectrogram(
                        sample_rate=16000,
                        n_fft=400,
                        win_length=400,
                        hop_length=160,  #odstep miedzy kolejnymi oknami
                        n_mels=80,       #liczba kanalow
                  )
            else:
                  self.melspec_transform = None

    def __len__(self):
            return len(self.data)
    
    def mask_1d(self, waveform):
            length = waveform.shape[-1]   #ostatni wymiar = czas
            if length <= self.mask_length:
                    #za krotki to maska na caly
                    waveform[:] = 0
                    return waveform
            
            start = random.randint(0, length - self.mask_length)
            waveform[..., start:start +self.mask_length] = 0
            return waveform
    

    def mask_2d(self, spec):
            time_dim = spec.shape[-1]
            freq_dim = spec.shape[-2]
            mask_time_len = min(self.mask_length, time_dim)
            start_time = random.randint(0, time_dim-mask_time_len)
            spec[..., :, start_time:start_time+mask_time_len] = 0
            return spec
    
    def __getitem__(self, idx):
            audio_path = self.data.iloc[idx]['path']
            transcript = self.data.iloc[idx]['sentence']
            waveform, sample_rate = torchaudio.load(audio_path)

            #resample do 16kHz
            if sample_rate != 16000:
                    waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                    sample_rate=16000

            if self.transform:
                    waveform = self.transform(waveform)

            if self.mode == 'waveform':
                    masked_waveform = waveform.clone()
                    if random.random() < self.mask_prob:
                           masked_waveform = self.mask_1d(masked_waveform)
                    return masked_waveform, waveform, transcript
            
            elif self.mode == 'melspec':
                    spec = self.melspec_transform(waveform)
                    masked_spec = spec.clone()
                    if random.random() < self.mask_prob:
                            masked_spec = self.mask_2d(masked_spec)
                    return masked_spec, spec, transcript
                        

            
import torch.nn.functional as F

def collate_fn_waveform(batch):
    masked_inputs, targets, transcripts = zip(*batch)
    lengths = [x.shape[-1] for x in masked_inputs]
    max_length = max(lengths)
    #dopasowujemy, zeby tensory mialy taka sama dlugosc
    def pad(x): return F.pad(x, (0, max_length-x.shape[-1]))
    #laczymy liste tensorow w jeden
    masked_inputs = torch.stack([pad(x) for x in masked_inputs])
    targets = torch.stack([pad(x) for x in targets])

    return masked_inputs, targets, transcripts


def collate_fn_melspec(batch):
    masked_inputs, targets, transcripts = zip(*batch)
    lengths = [x.shape[-1] for x in masked_inputs]
    max_length = max(lengths)
    def pad(x): return F.pad(x, (0, max_length-x.shape[-1]))
    masked_inputs = torch.stack([pad(x) for x in masked_inputs])
    targets = torch.stack([pad(x) for x in targets])

    return masked_inputs, targets, transcripts



from torch.utils.data import DataLoader

#1D
dataset_wave = MaskedCommonVoiceDataset("commonvoice.csv", mode='waveform', mask_prob=0.5)
loader_wave = DataLoader(dataset_wave, batch_size=4, shuffle=True, collate_fn=collate_fn_waveform)

print("Batch z waveformami:")
for masked, target, text in loader_wave:
    print("masked:", masked.shape)
    print("target:", target.shape)
    break

#2D
dataset_mel = MaskedCommonVoiceDataset("commonvoice.csv", mode='melspec', mask_prob=0.5, mask_length=10)
loader_mel = DataLoader(dataset_mel, batch_size=4, shuffle=True, collate_fn=collate_fn_melspec)

print("\nBatch z melspectrogramami:")
for masked, target, text in loader_mel:
    print("masked:", masked.shape)
    print("target:", target.shape)
    break






