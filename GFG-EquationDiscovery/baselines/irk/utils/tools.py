import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

class normalized_data(nn.Module):
    def __init__(self, x):
        super(normalized_data, self).__init__()
        self.x = x
        self.mean = [np.mean(self.x[:, :, i]) for i in range(self.x.shape[2])]
        self.std = [np.std(self.x[:, :, i]) for i in range(self.x.shape[2])]

    def normalize_meanstd(self):
        x_nor = np.zeros_like(self.x)
        for i in range(self.x.shape[2]):
            x_nor[:, :, i] = (self.x[:, :, i] - self.mean[i]) / self.std[i]
        return x_nor