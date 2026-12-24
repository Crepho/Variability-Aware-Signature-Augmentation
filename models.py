"""Shared networks extracted from the MSDS experiment."""

import torch
import torch.nn.functional as F


class CNNModel_1D_subnet(torch.nn.Module):
    def __init__(
        self,
        in_channel,
        hidden_num,
        class_out,
        forge_out=1,
        drop_prob=0.3,
        dropout_flag=True,
    ):
        super().__init__()
        self.dropout = torch.nn.Dropout(drop_prob)
        self.dropout_flag = dropout_flag
        self.maxpool = torch.nn.MaxPool1d(2, stride=2)
        self.bn1 = torch.nn.BatchNorm1d(64)
        self.bn2 = torch.nn.BatchNorm1d(64)
        self.bn3 = torch.nn.BatchNorm1d(128)
        self.bn4 = torch.nn.BatchNorm1d(256)
        self.bn_fc = torch.nn.BatchNorm1d(1024)
        self.bn_class_fc = torch.nn.BatchNorm1d(class_out)
        self.bn_forge_fc = torch.nn.BatchNorm1d(forge_out)
        # (input-kernel+padding*2)/stride+1
        self.conv1 = torch.nn.Conv1d(in_channel, 64, kernel_size=7, padding=1)
        self.conv2 = torch.nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.conv3 = torch.nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv4 = torch.nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.fc = torch.nn.Linear(hidden_num, 1024)
        self.class_fc = torch.nn.Linear(1024, class_out)
        self.forge_fc = torch.nn.Linear(1024, forge_out)

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        if self.dropout_flag:
            x = self.dropout(x)
        x = self.maxpool(F.relu(self.bn2(self.conv2(x))))
        if self.dropout_flag:
            x = self.dropout(x)
        x = self.maxpool(F.relu(self.bn3(self.conv3(x))))
        if self.dropout_flag:
            x = self.dropout(x)
        x = self.maxpool(F.relu(self.bn4(self.conv4(x))))
        if self.dropout_flag:
            x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = self.bn_fc(F.relu(self.fc(x)))
        x1 = self.bn_class_fc(self.class_fc(x))
        x2 = self.bn_forge_fc(self.forge_fc(x))
        return x1, x2, x


class Delta_Encoder(torch.nn.Module):
    def __init__(self, in_num=1024, noise_num=256):
        super().__init__()
        self.dropout = torch.nn.Dropout(0.5)

        self.post_fusion_layer_1 = torch.nn.Linear(in_num * 2, 1024)
        self.post_fusion_layer_2 = torch.nn.Linear(1024, noise_num)

        self.post_fusion_layer_3 = torch.nn.Linear(in_num + noise_num, 1024)
        self.post_fusion_layer_4 = torch.nn.Linear(1024, in_num)

        self.bn1 = torch.nn.BatchNorm1d(1024)
        self.bn2 = torch.nn.BatchNorm1d(noise_num)
        self.bn3 = torch.nn.BatchNorm1d(1024)
        self.bn4 = torch.nn.BatchNorm1d(in_num)

    def forward(self, X_S, Y_S, Y_S_):
        XY_S = torch.cat((X_S, Y_S), dim=1)
        x = F.relu(self.bn1(self.post_fusion_layer_1(XY_S)), inplace=True)
        Z = F.relu(self.bn2(self.post_fusion_layer_2(x)), inplace=True)
        ZY_S = torch.cat((Z, Y_S_), dim=1)
        x = F.relu(self.bn3(self.post_fusion_layer_3(ZY_S)), inplace=True)
        _X_S = self.bn4(self.post_fusion_layer_4(x))
        return _X_S
