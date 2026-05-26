import torch
import torch.nn as nn

# class CNN_hsi(nn.Module):
#     def __init__(self,in_chanels,out_chanels,depth=6):
#         super().__init__()
#
#         self.extra_hsi1=nn.ModuleList()
#
#         for i in range(depth):
#
#             extra_hsi = nn.Sequential(
#                 nn.Conv2d(in_channels=in_chanels, out_channels=out_chanels * 2, kernel_size=(1, 1), stride=1),
#                 nn.ReLU(),
#                 nn.Conv2d(in_channels=out_chanels * 2, out_channels=out_chanels, kernel_size=(1, 1), stride=1),
#                 nn.BatchNorm2d(num_features=out_chanels),
#                 nn.ReLU(),
#                 nn.Conv2d(in_channels=out_chanels, out_channels=out_chanels, kernel_size=(1, 1), stride=1)
#             )
#             self.extra_hsi1.append(extra_hsi)
#
#     def forward(self,x):
#         for layer in self.extra_hsi1:
#             x=layer(x)
#         return x


class CNN_hsi(nn.Module):
    def __init__(self, in_channels, out_channels, depth=6):
        super().__init__()

        self.extra_hsi1 = nn.ModuleList()

        for i in range(depth):
            extra_hsi = nn.Sequential(
                nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=(1, 1), stride=1, groups=in_channels),
                nn.Conv2d(in_channels=in_channels, out_channels=out_channels * 2, kernel_size=(1, 1), stride=1),
                nn.ReLU(),
                nn.Conv2d(in_channels=out_channels * 2, out_channels=out_channels, kernel_size=(1, 1), stride=1),
                nn.BatchNorm2d(num_features=out_channels),
                nn.ReLU(),
                nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=(1, 1), stride=1, groups=out_channels),
                nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=(1, 1), stride=1)
            )
            self.extra_hsi1.append(extra_hsi)

    def forward(self, x):
        for layer in self.extra_hsi1:
            x = layer(x)
        return x




class CNN_msi(nn.Module):
    def __init__(self,in_chanels,out_channels,depth=6):
        super().__init__()
        self.extra_msi1=nn.ModuleList()
        for i in range(depth):
            extra_msi=nn.Sequential(
                nn.Conv2d(in_channels=in_chanels,out_channels=out_channels*2,padding=1,kernel_size=(3,3),stride=1),
                nn.ReLU(),
                nn.Conv2d(in_channels=out_channels*2,out_channels=out_channels,padding=1,kernel_size=(3,3),stride=1),
                nn.BatchNorm2d(num_features=out_channels),
                nn.ReLU(),
                nn.Conv2d(in_channels=out_channels,out_channels=out_channels,padding=1,kernel_size=(3,3),stride=1)
            )
            self.extra_msi1.append(extra_msi)
    def forward(self,x):
        for layer in self.extra_msi1:
            x=layer(x)
        return x




# import torch
# import torch.nn as nn
#
# class CNN_hsi(nn.Module):
#     def __init__(self,in_chanels,out_chanels,depth=6):
#         super().__init__()
#
#         self.extra_hsi1=nn.ModuleList()
#
#         for i in range(depth):
#
#             extra_hsi = nn.Sequential(
#                 nn.Conv2d(in_channels=in_chanels, out_channels=out_chanels * 2, kernel_size=(1, 1), stride=1),
#                 nn.ReLU(),
#                 nn.Conv2d(in_channels=out_chanels * 2, out_channels=out_chanels*4, kernel_size=(1, 1), stride=1),
#                 nn.BatchNorm2d(num_features=out_chanels),
#                 nn.ReLU(),
#                 nn.Conv2d(in_channels=out_chanels*4, out_channels=out_chanels, kernel_size=(1, 1), stride=1)
#             )
#             self.extra_hsi1.append(extra_hsi)
#
#     def forward(self,x):
#         for layer in self.extra_hsi1:
#             x=layer(x)
#         return x
#
#
#
# class CNN_msi(nn.Module):
#     def __init__(self,in_chanels,out_channels,depth=6):
#         super().__init__()
#         self.extra_msi1=nn.ModuleList()
#         for i in range(depth):
#             extra_msi=nn.Sequential(
#                 nn.Conv2d(in_channels=in_chanels,out_channels=out_channels*2,padding=1,kernel_size=(3,3),stride=1),
#                 nn.ReLU(),
#                 nn.Conv2d(in_channels=out_channels*2,out_channels=out_channels*4,padding=1,kernel_size=(5,5),stride=1),
#                 nn.BatchNorm2d(num_features=out_channels),
#                 nn.ReLU(),
#                 nn.Conv2d(in_channels=out_channels*4,out_channels=out_channels,padding=1,kernel_size=(3,3),stride=1)
#             )
#             self.extra_msi1.append(extra_msi)
#     def forward(self,x):
#         for layer in self.extra_msi1:
#             x=layer(x)
#         return x