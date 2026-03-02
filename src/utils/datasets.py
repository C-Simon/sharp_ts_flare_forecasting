# utils/datasets.py
import numpy as np
import torch
import h5py
from torch.utils.data import Dataset

class FlareHDF5Dataset(Dataset):
    def __init__(self, h5_path, timesteps=121):
        with h5py.File(h5_path, "r") as hf:
            self.X = hf["X"][:][:, -timesteps:, :]
            self.mask = ~np.isnan(self.X)
            self.Y = hf["Y"][:].astype(str)
            valid = (self.mask.sum(axis=(1, 2)) > 0)
            print(f"⚠️ Dropped {(~valid).sum()} empty samples out of {len(valid)}")
            self.X = self.X[valid]
            self.mask = self.mask[valid]
            self.Y = self.Y[valid]
        self.X = torch.tensor(self.X).float()
        self.mask = torch.tensor(self.mask).float()
        self.Y = torch.tensor((self.Y == "YES").astype(float))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.mask[idx], self.Y[idx]
