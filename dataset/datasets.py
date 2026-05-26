import numpy as np
from torch.utils.data import Dataset
import scipy.io as scio
import torch
from utils import normalize


class WDCMDataset(Dataset):
    def __init__(self, mat_save_path, patch_h=16*1, patch_w=16*1, h_stride=6*1, w_stride=3*1, ratio=4*2, type='train'):
        super(WDCMDataset, self).__init__()
        self.mat_save_path = mat_save_path
        self.h_stride = h_stride
        self.w_stride = w_stride
        self.rows = 144*1
        self.cols = 37*1
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.ratio = ratio
        self.type = type
        # Generate samples and labels
        if self.type=='train':
           self.hsi_data, self.msi_data, self.label = self.generateTrain(self.patch_h, self.patch_w, self.ratio, s_h=25, s_w=8)
        if self.type=='eval':
            self.hsi_data, self.msi_data, self.label = self.generateEval(patch_h=16*1, patch_w=16*1, ratio=ratio)
        if self.type=='test':
            self.hsi_data, self.msi_data, self.label = self.generateTest(patch_h=16*1, patch_w=16*1, ratio=ratio)

    def getData(self, ratio):
        hrhsi = scio.loadmat(self.mat_save_path + 'DC_HRHSI.mat')['S']
        lrhsi = scio.loadmat(self.mat_save_path + 'DC_LRHSI_ratio{}.mat'.format(ratio))['HSI']
        hrmsi = scio.loadmat(self.mat_save_path + 'DC_MSI_Band10.mat')['MSI']
        # Data normalization and scaling[0, 1]
        hrhsi = normalize(hrhsi)
        lrhsi = normalize(lrhsi)
        hrmsi = normalize(hrmsi)

        return hrhsi, lrhsi, hrmsi

    def generateTrain(self, patch_h, patch_w, ratio, s_h, s_w):
        label_patch = np.zeros((s_h * s_w, patch_h * ratio, patch_w * ratio, 191), dtype=np.float32)
        hrmsi_patch = np.zeros((s_h * s_w, patch_h * ratio, patch_w * ratio, 10), dtype=np.float32)
        lrhsi_patch = np.zeros((s_h * s_w, patch_h, patch_w, 191), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[:self.rows*ratio, :, :]
        lrhsi = lrhsi[:self.rows, :, :]
        hrmsi = hrmsi[:self.rows*ratio, :, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        for x in range(0, self.rows - patch_h + 1, self.h_stride):
            for y in range(0, self.cols - patch_w + 1, self.w_stride):
                label_patch[count] = hrhsi[x * ratio:(x + patch_h) * ratio, y * ratio:(y + patch_w) * ratio, :]
                hrmsi_patch[count] = hrmsi[x * ratio:(x + patch_h) * ratio, y * ratio:(y + patch_w) * ratio, :]
                lrhsi_patch[count] = lrhsi[x:x + patch_h, y:y + patch_w, :]
                count += 1
        return lrhsi_patch, hrmsi_patch, label_patch

    def generateEval(self, patch_h, patch_w, ratio):
        label_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 191), dtype=np.float32)
        hrmsi_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 10), dtype=np.float32)
        lrhsi_patch = np.zeros((1, patch_h, patch_w, 191), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        # breakpoint()
        hrhsi = hrhsi[self.rows * ratio:, :patch_w*ratio, :]
        lrhsi = lrhsi[self.rows:, :patch_w, :]
        hrmsi = hrmsi[self.rows * ratio:, :patch_w*ratio, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        label_patch[count] = hrhsi
        hrmsi_patch[count] = hrmsi
        lrhsi_patch[count] = lrhsi

        return lrhsi_patch, hrmsi_patch, label_patch

    def generateTest(self, patch_h, patch_w, ratio):
        label_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 191), dtype=np.float32)
        hrmsi_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 10), dtype=np.float32)
        lrhsi_patch = np.zeros((1, patch_h, patch_w, 191), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[self.rows * ratio:, patch_w*ratio:patch_w*ratio*2, :]
        lrhsi = lrhsi[self.rows:, patch_w:patch_w*2, :]
        hrmsi = hrmsi[self.rows * ratio:, patch_w*ratio:patch_w*ratio*2, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        label_patch[count] = hrhsi
        hrmsi_patch[count] = hrmsi
        lrhsi_patch[count] = lrhsi

        return lrhsi_patch, hrmsi_patch, label_patch

    def __getitem__(self, index):
        hrhsi = np.transpose(self.label[index], (2,0,1))
        hrmsi = np.transpose(self.msi_data[index], (2,0,1))
        lrhsi = np.transpose(self.hsi_data[index], (2,0,1))
        sample = {'hrhsi': torch.tensor(hrhsi, dtype=torch.float32),
                  'hrmsi': torch.tensor(hrmsi, dtype=torch.float32),
                  'lrhsi': torch.tensor(lrhsi, dtype=torch.float32)
                  }
        return sample

    def __len__(self):
        return self.label.shape[0]


class PaviaDataset(Dataset):
    def __init__(self,mat_save_path,patch_h=16*1,patch_w=16*1,ratio=4*2,h_stride=5*1,w_stride=5*1,type="train"):
        super(PaviaDataset,self).__init__()
        self.mat_save_path=mat_save_path
        self.h_stride=h_stride
        self.w_stride=w_stride
        self.rows=121*1
        self.cols=89*1
        self.patch_h=patch_h
        self.patch_w=patch_w
        self.ratio=ratio
        self.type=type
        if self.type=='train':
           self.hsi_data, self.msi_data, self.label = self.generateTrain(self.patch_h, self.patch_w, self.ratio, s_h=22, s_w=15)
        if self.type=='eval':
            self.hsi_data, self.msi_data, self.label = self.generateEval(patch_h=16*1, patch_w=16*1 ,ratio=ratio)
        if self.type=='test':
            self.hsi_data, self.msi_data, self.label = self.generateTest(patch_h=16*1, patch_w=16*1, ratio=ratio)
    def getData(self,ratio):
        hrhsi=scio.loadmat(self.mat_save_path+'PC_HRHSI.mat')['pavia_snor']
        lrhsi=scio.loadmat(self.mat_save_path+'PC_LRHSI_{}.mat'.format(ratio))['HSI']
        hrmsi=scio.loadmat(self.mat_save_path+'PC_MSI_BAND4.mat')['HRMS']
        #Data normalization
        hrhsi=normalize(hrhsi)
        lrhsi=normalize(lrhsi)
        hrmsi=normalize(hrmsi)

        return hrhsi,lrhsi,hrmsi

    def generateTrain(self,patch_h,patch_w,ratio,s_h,s_w):
        label_patch = np.zeros((s_h * s_w, patch_h * ratio, patch_w * ratio, 102), dtype=np.float32)
        hrmsi_patch = np.zeros((s_h * s_w, patch_h * ratio, patch_w * ratio, 4), dtype=np.float32)
        lrhsi_patch = np.zeros((s_h * s_w, patch_h, patch_w, 102), dtype=np.float32)
        count = 0

        hrhsi,lrhsi,hrmsi=self.getData(ratio)
        hrhsi=hrhsi[:self.rows*ratio,:,:]
        lrhsi=lrhsi[:self.rows,:,:]
        hrmsi=hrmsi[:self.rows*ratio,:,:]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)
        for x in range(0, self.rows - patch_h + 1, self.h_stride):
            for y in range(0, self.cols - patch_w + 1, self.w_stride):
                label_patch[count] = hrhsi[x * ratio:(x + patch_h) * ratio, y * ratio:(y + patch_w) * ratio, :]
                hrmsi_patch[count] = hrmsi[x * ratio:(x + patch_h) * ratio, y * ratio:(y + patch_w) * ratio, :]
                lrhsi_patch[count] = lrhsi[x:x + patch_h, y:y + patch_w, :]
                count += 1
        return lrhsi_patch, hrmsi_patch, label_patch

    def generateEval(self, patch_h, patch_w, ratio):
        label_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 102), dtype=np.float32)
        hrmsi_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 4), dtype=np.float32)
        lrhsi_patch = np.zeros((1, patch_h, patch_w, 102), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[self.rows * ratio:, :patch_w*ratio, :]
        lrhsi = lrhsi[self.rows:, :patch_w, :]
        hrmsi = hrmsi[self.rows * ratio:, :patch_w*ratio, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        label_patch[count] = hrhsi
        hrmsi_patch[count] = hrmsi
        lrhsi_patch[count] = lrhsi

        return lrhsi_patch, hrmsi_patch, label_patch
    def generateTest(self, patch_h, patch_w, ratio):
        label_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 102), dtype=np.float32)
        hrmsi_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 4), dtype=np.float32)
        lrhsi_patch = np.zeros((1, patch_h, patch_w, 102), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[self.rows * ratio:, patch_w*ratio*3:patch_w*ratio*4, :]
        lrhsi = lrhsi[self.rows:, patch_w*3:patch_w*4, :]
        hrmsi = hrmsi[self.rows * ratio:, patch_w*ratio*3:patch_w*ratio*4, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        label_patch[count] = hrhsi
        hrmsi_patch[count] = hrmsi
        lrhsi_patch[count] = lrhsi

        return lrhsi_patch, hrmsi_patch, label_patch

    def __getitem__(self, index):
        hrhsi = np.transpose(self.label[index], (2,0,1))
        hrmsi = np.transpose(self.msi_data[index], (2,0,1))
        lrhsi = np.transpose(self.hsi_data[index], (2,0,1))
        sample = {'hrhsi': torch.tensor(hrhsi, dtype=torch.float32),
                  'hrmsi': torch.tensor(hrmsi, dtype=torch.float32),
                  'lrhsi': torch.tensor(lrhsi, dtype=torch.float32)
                  }
        return sample

    def __len__(self):
        return self.label.shape[0]

class ChikuseiDataset(Dataset):
    def __init__(self,mat_save_path,patch_h=16*1,patch_w=16*1,h_stride=8*1,w_stride=8*1,ratio=4*2,type='train'):
        super(ChikuseiDataset,self).__init__()
        self.mat_save_path = mat_save_path
        self.h_stride = h_stride
        self.w_stride = w_stride
        self.rows = 184*1
        self.cols = 184*1
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.ratio = ratio
        self.type = type
        if self.type=='train':
           self.hsi_data, self.msi_data, self.label = self.generateTrain(self.patch_h, self.patch_w, self.ratio, s_h=22, s_w=22)
        if self.type=='eval':
            self.hsi_data, self.msi_data, self.label = self.generateEval(patch_h=16*1, patch_w=16*1, ratio=ratio)
        if self.type=='test':
            self.hsi_data, self.msi_data, self.label = self.generateTest(patch_h=16*1, patch_w=16*1, ratio=ratio)

    def getData(self,ratio):
        hrhsi = scio.loadmat(self.mat_save_path + 'CHI_HRHSI.mat')['hrmsi']
        lrhsi = scio.loadmat(self.mat_save_path + 'CHI_LRHSI_ratio{}.mat'.format(ratio))['HSI']
        hrmsi = scio.loadmat(self.mat_save_path + 'CHI_MSI_Band5.mat')['hrmsi']
        # Data normalization and scaling[0, 1]
        hrhsi = normalize(hrhsi)
        lrhsi = normalize(lrhsi)
        hrmsi = normalize(hrmsi)

        return hrhsi, lrhsi, hrmsi
    def generateTrain(self, patch_h, patch_w, ratio, s_h, s_w):
        label_patch = np.zeros((s_h * s_w, patch_h * ratio, patch_w * ratio, 128), dtype=np.float32)
        hrmsi_patch = np.zeros((s_h * s_w, patch_h * ratio, patch_w * ratio, 5), dtype=np.float32)
        lrhsi_patch = np.zeros((s_h * s_w, patch_h, patch_w, 128), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[:self.rows*ratio, :, :]
        lrhsi = lrhsi[:self.rows, :, :]
        hrmsi = hrmsi[:self.rows*ratio, :, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        for x in range(0, self.rows - patch_h + 1, self.h_stride):
            for y in range(0, self.cols - patch_w + 1, self.w_stride):
                label_patch[count] = hrhsi[x * ratio:(x + patch_h) * ratio, y * ratio:(y + patch_w) * ratio, :]
                hrmsi_patch[count] = hrmsi[x * ratio:(x + patch_h) * ratio, y * ratio:(y + patch_w) * ratio, :]
                lrhsi_patch[count] = lrhsi[x:x + patch_h, y:y + patch_w, :]
                count += 1
        return lrhsi_patch, hrmsi_patch, label_patch

    def generateEval(self, patch_h, patch_w, ratio):
        label_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 128), dtype=np.float32)
        hrmsi_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 5), dtype=np.float32)
        lrhsi_patch = np.zeros((1, patch_h, patch_w, 128), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[self.rows * ratio:, :patch_w * ratio, :]
        lrhsi = lrhsi[self.rows:, :patch_w, :]
        hrmsi = hrmsi[self.rows * ratio:, :patch_w * ratio, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        label_patch[count] = hrhsi
        hrmsi_patch[count] = hrmsi
        lrhsi_patch[count] = lrhsi

        return lrhsi_patch, hrmsi_patch, label_patch

    def generateTest(self, patch_h, patch_w, ratio):
        label_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 128), dtype=np.float32)
        hrmsi_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 5), dtype=np.float32)
        lrhsi_patch = np.zeros((1, patch_h, patch_w, 128), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[self.rows * ratio:, patch_w * ratio*1:patch_w * ratio * 2, :]
        lrhsi = lrhsi[self.rows:, patch_w*1:patch_w * 2, :]
        hrmsi = hrmsi[self.rows * ratio:, patch_w * ratio*1:patch_w * ratio * 2, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        label_patch[count] = hrhsi
        hrmsi_patch[count] = hrmsi
        lrhsi_patch[count] = lrhsi

        return lrhsi_patch, hrmsi_patch, label_patch

    def __getitem__(self, index):
        hrhsi = np.transpose(self.label[index], (2, 0, 1))
        hrmsi = np.transpose(self.msi_data[index], (2, 0, 1))
        lrhsi = np.transpose(self.hsi_data[index], (2, 0, 1))
        sample = {'hrhsi': torch.tensor(hrhsi, dtype=torch.float32),
                  'hrmsi': torch.tensor(hrmsi, dtype=torch.float32),
                  'lrhsi': torch.tensor(lrhsi, dtype=torch.float32)
                  }
        return sample

    def __len__(self):
        return self.label.shape[0]

class GFDataset(Dataset):
    def __init__(self,mat_save_path,ratio=2,patch_w=64,patch_h=64,h_stride=20,w_stride=16,type='train'):
        super(GFDataset,self).__init__()
        self.mat_save_path = mat_save_path
        self.h_stride = h_stride
        self.w_stride = w_stride
        self.rows =422
        self.cols =444
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.ratio = ratio
        self.type = type
        # Generate samples and labels
        if self.type == 'train':
            self.hsi_data, self.msi_data, self.label = self.generateTrain(self.patch_h, self.patch_w, self.ratio,
                                                                          s_h=25, s_w=25)
        if self.type == 'eval':
            self.hsi_data, self.msi_data, self.label = self.generateEval(patch_h=64, patch_w=64, ratio=ratio)
        if self.type == 'test':
            self.hsi_data, self.msi_data, self.label = self.generateTest(patch_h=128, patch_w=128, ratio=ratio)
    def getData(self,ratio):
        hrhsi=scio.loadmat(self.mat_save_path+'GF_HRHSI.mat')['hsi']
        hrmsi=scio.loadmat(self.mat_save_path+'GF_HRMSI.mat')['HSI']
        lrhsi=scio.loadmat(self.mat_save_path+'GF_LRHSI.mat')['HSI']
        #Data normalization
        hrhsi=normalize(hrhsi)
        lrhsi=normalize(lrhsi)
        hrmsi=normalize(hrmsi)

        return hrhsi,lrhsi,hrmsi
    def generateTrain(self, patch_h, patch_w, ratio, s_h, s_w):
        label_patch = np.zeros((s_h * s_w, patch_h * ratio, patch_w * ratio, 150), dtype=np.float32)
        hrmsi_patch = np.zeros((s_h * s_w, patch_h * ratio, patch_w * ratio, 4), dtype=np.float32)
        lrhsi_patch = np.zeros((s_h * s_w, patch_h, patch_w, 150), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[:self.rows * ratio, :self.cols * ratio, :]
        lrhsi = lrhsi[:self.rows, :self.cols, :]
        hrmsi = hrmsi[:self.rows * ratio, :self.cols * ratio, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        for x in range(0, self.rows - patch_h + 1, self.h_stride):
            for y in range(0, self.cols - patch_w + 1, self.w_stride):
                label_patch[count] = hrhsi[x * ratio:(x + patch_h) * ratio, y * ratio:(y + patch_w) * ratio, :]
                hrmsi_patch[count] = hrmsi[x * ratio:(x + patch_h) * ratio, y * ratio:(y + patch_w) * ratio, :]
                lrhsi_patch[count] = lrhsi[x:x + patch_h, y:y + patch_w, :]
                count += 1
        return lrhsi_patch, hrmsi_patch, label_patch


    def generateEval(self, patch_h, patch_w, ratio):
        label_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 150), dtype=np.float32)
        hrmsi_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 4), dtype=np.float32)
        lrhsi_patch = np.zeros((1, patch_h, patch_w, 150), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[self.rows * ratio+128:,:patch_w * ratio , :]
        lrhsi = lrhsi[self.rows+64:, :patch_w , :]
        hrmsi = hrmsi[self.rows * ratio+128:,:patch_w * ratio , :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        label_patch[count] = hrhsi
        hrmsi_patch[count] = hrmsi
        lrhsi_patch[count] = lrhsi

        return lrhsi_patch, hrmsi_patch, label_patch

    def generateTest(self, patch_h, patch_w, ratio):
        label_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 150), dtype=np.float32)
        hrmsi_patch = np.zeros((1, patch_h * ratio, patch_w * ratio, 4), dtype=np.float32)
        lrhsi_patch = np.zeros((1, patch_h, patch_w, 150), dtype=np.float32)
        count = 0

        hrhsi, lrhsi, hrmsi = self.getData(ratio)
        hrhsi = hrhsi[self.rows * ratio:, patch_w * ratio:patch_w * ratio * 2, :]
        lrhsi = lrhsi[self.rows:, patch_w:patch_w * 2, :]
        hrmsi = hrmsi[self.rows * ratio:, patch_w * ratio:patch_w * ratio * 2, :]

        # Data type conversion
        if hrhsi.dtype != np.float32: hrhsi = hrhsi.astype(np.float32)
        if lrhsi.dtype != np.float32: lrhsi = lrhsi.astype(np.float32)
        if hrmsi.dtype != np.float32: hrmsi = hrmsi.astype(np.float32)

        label_patch[count] = hrhsi
        hrmsi_patch[count] = hrmsi
        lrhsi_patch[count] = lrhsi

        return lrhsi_patch, hrmsi_patch, label_patch

    def __getitem__(self, index):
        hrhsi = np.transpose(self.label[index], (2,0,1))
        hrmsi = np.transpose(self.msi_data[index], (2,0,1))
        lrhsi = np.transpose(self.hsi_data[index], (2,0,1))
        sample = {'hrhsi': torch.tensor(hrhsi, dtype=torch.float32),
                  'hrmsi': torch.tensor(hrmsi, dtype=torch.float32),
                  'lrhsi': torch.tensor(lrhsi, dtype=torch.float32)
                  }
        return sample

    def __len__(self):
        return self.label.shape[0]

