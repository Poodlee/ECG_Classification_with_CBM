import torch.nn as nn
import torch.nn.functional as F


class MyConv1dPadSame(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride      = stride
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride, groups=groups
        )

    def forward(self, x):
        in_dim  = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        pad     = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        return self.conv(
            F.pad(x, (pad // 2, pad - pad // 2), "constant", 0)
        )


class MyMaxPool1dPadSame(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride      = 1
        self.max_pool    = nn.MaxPool1d(kernel_size=kernel_size)

    def forward(self, x):
        in_dim  = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        pad     = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        return self.max_pool(
            F.pad(x, (pad // 2, pad - pad // 2), "constant", 0)
        )


class BasicBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        groups,
        downsample,
        use_bn,
        use_do,
        is_first_block=False,
    ):
        super().__init__()
        self.in_channels   = int(in_channels)
        self.out_channels  = int(out_channels)
        self.downsample    = bool(downsample)
        self.is_first_block = bool(is_first_block)
        self.use_bn        = bool(use_bn)
        self.use_do        = bool(use_do)
        self.stride        = stride if downsample else 1

        self.bn1   = nn.BatchNorm1d(in_channels)
        self.relu1 = nn.ReLU()
        self.do1   = nn.Dropout(0.5)
        self.conv1 = MyConv1dPadSame(
            in_channels, out_channels, kernel_size, self.stride, groups
        )

        self.bn2   = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.do2   = nn.Dropout(0.5)
        self.conv2 = MyConv1dPadSame(
            out_channels, out_channels, kernel_size, 1, groups
        )

        self.max_pool = MyMaxPool1dPadSame(kernel_size=self.stride)

    def forward(self, x):
        identity = x
        out      = x

        if not self.is_first_block:
            if self.use_bn:
                out = self.bn1(out)
            out = self.relu1(out)
            if self.use_do:
                out = self.do1(out)

        out = self.conv1(out)

        if self.use_bn:
            out = self.bn2(out)
        out = self.relu2(out)
        if self.use_do:
            out = self.do2(out)

        out = self.conv2(out)

        if self.downsample:
            identity = self.max_pool(identity)

        if self.out_channels != self.in_channels:
            identity = identity.transpose(-1, -2)
            ch1      = (self.out_channels - self.in_channels) // 2
            ch2      = self.out_channels - self.in_channels - ch1
            identity = F.pad(identity, (ch1, ch2), "constant", 0).transpose(-1, -2)

        return out + identity


class ResNet1D(nn.Module):
    def __init__(
        self,
        in_channels=1,
        base_filters=64,
        kernel_size=16,
        stride=2,
        groups=1,
        n_block=12,
        n_classes=3,
        downsample_gap=2,
        increasefilter_gap=4,
        use_bn=True,
        use_do=True,
    ):
        super().__init__()
        self.n_block           = n_block
        self.use_bn            = use_bn
        self.use_do            = use_do
        self.downsample_gap    = downsample_gap
        self.increasefilter_gap = increasefilter_gap

        self.first_block_conv  = MyConv1dPadSame(in_channels, base_filters, kernel_size, 1)
        self.first_block_bn    = nn.BatchNorm1d(base_filters)
        self.first_block_relu  = nn.ReLU()

        out_channels           = base_filters
        self.basicblock_list   = nn.ModuleList()

        for i_block in range(n_block):
            is_first = (i_block == 0)
            down     = (i_block % downsample_gap == 1)

            if is_first:
                in_ch  = base_filters
                out_ch = in_ch
            else:
                in_ch  = int(base_filters * 2 ** ((i_block - 1) // increasefilter_gap))
                out_ch = in_ch * 2 if (i_block % increasefilter_gap == 0) else in_ch

            self.basicblock_list.append(
                BasicBlock(
                    in_ch, out_ch, kernel_size, stride, groups,
                    down, use_bn, use_do, is_first
                )
            )
            out_channels = out_ch

        self.final_bn   = nn.BatchNorm1d(out_channels)
        self.final_relu = nn.ReLU(inplace=True)
        self.dense      = nn.Linear(out_channels, n_classes)

    def _forward_features(self, x):
        if   x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim != 3:
            raise ValueError(f"Expected (B,L) or (B,C,L), got {tuple(x.shape)}")

        out = self.first_block_conv(x)
        if self.use_bn:
            out = self.first_block_bn(out)
        out = self.first_block_relu(out)

        for blk in self.basicblock_list:
            out = blk(out)

        if self.use_bn:
            out = self.final_bn(out)

        return self.final_relu(out).mean(-1)

    def getEmbedding(self, x):
        return self._forward_features(x)

    def classify(self, x):
        return self.dense(self._forward_features(x))

    def forward(self, x):
        return self.classify(x)
