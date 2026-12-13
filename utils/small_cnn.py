"""CNN of Oberdiek et al.: three 3x3 conv layers with 16 filters (stride 1),
leaky ReLU (slope 0.1) after the first two, 2x2 max pooling after the first two,
dropout 33% after the first and third conv, and a dense 10-way output."""
import torch.nn as nn


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1)
        self.act = nn.LeakyReLU(0.1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(0.33)
        self.fc = nn.Linear(16 * 7 * 7, num_classes)

    def features(self, x):
        """Input of the dense layer, flattened: [N, 784]."""
        x = self.drop(self.pool(self.act(self.conv1(x))))
        x = self.pool(self.act(self.conv2(x)))
        x = self.drop(self.act(self.conv3(x)))
        return x.flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))
