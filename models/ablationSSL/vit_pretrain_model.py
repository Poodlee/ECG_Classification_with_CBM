
import os
import ast
import h5py
import tqdm
import wfdb
import torch
import scipy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from scipy.signal import filtfilt, butter
from scipy.ndimage import median_filter

from utils.dfilters import IIRRemoveBL, normalize_linear

current_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

class Config:
    # --- 의도 유지 ---
    target_sample_rate = 500       # 500 Hz
    seconds_per_input = 10.0       # 10 s 입력 창
    seconds_per_patch = 0.5        # 0.5 s 패치

    # --- 파생값 ---
    input_signal_len = int(target_sample_rate * seconds_per_input)   # 5000
    vit_patch_length = int(target_sample_rate * seconds_per_patch)   # 250 (1-patch = 0.5s = 250 samples)
    assert input_signal_len % vit_patch_length == 0
    num_patches = input_signal_len // vit_patch_length               # 20

    # --- ViT / MAE 설정 (공정 비교 위해 원 설정 유지) ---
    vit_dim = 256
    vit_dim_head = 8
    vit_depth = 8
    vit_heads = 8
    vit_mlp_dim = 256

    mae_decoder_dim = 256
    mae_masking_ratio = 0.5
    mae_masking_method = 'random'  # random, mean, block
    mae_decoder_depth = 8
    mae_decoder_heads = 8
    mae_decoder_dim_head = 8

    # --- 학습 하이퍼파라미터 ---
    batch_size = 64
    lr = 1e-3
    min_lr = 1e-5
    max_epoch = 100

    # --- 경로 ---
    output_dir = os.path.join(current_dir, "checkpoints")

config = Config()

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))

    def forward(self, x):
        # x_list = []
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
            # x_list.append(x)
        return x

# ------------------------
# ViT Encoder
# ------------------------
class ViT1D(nn.Module):
    def __init__(self, *, signal_lenth=config.input_signal_len, patch_lenth=config.vit_patch_length, num_classes=1000,
                 dim=config.vit_dim, depth=config.vit_depth, heads=config.vit_heads, mlp_dim=config.vit_mlp_dim,
                 pool='cls', channels=1, dim_head=config.vit_dim_head, dropout=0., emb_dropout=0.):
        super().__init__()

        assert signal_lenth % patch_lenth == 0, 'signal length must be divisible by the patch length.'

        num_patches = signal_lenth // patch_lenth
        patch_dim = channels * patch_lenth
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b (sl pl) -> b sl pl', pl=patch_lenth),  # sl-原始信号长度 pl-patch长度
            nn.Linear(patch_dim, dim)
            # nn.Conv1d(in_channels=patch_dim,out_channels=dim,kernel_size=1)
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)

        x = self.transformer(x) # (B, 1+L, dim): +1 is cls token

        # x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]

        # x = self.to_latent(x)
        return x

# -----------------------------
# MAE with linear mask
# -----------------------------
class Linear_mask(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, patches, masked_indices):
        new_patches = patches
        batch = new_patches.shape[0]
        patch_length = new_patches.shape[2]
        for b in range(batch):
            masked_index = masked_indices[b]
            for index in masked_index:
                start = new_patches[b, index, 0]
                end = new_patches[b, index, -1]
                new_patch = torch.linspace(start, end, steps=patch_length, out=None)
                new_patches[b, index] = new_patch
        return new_patches


class MAE_linearmask(nn.Module):
    def __init__(
            self,
            *,
            decoder_dim=config.mae_decoder_dim,
            masking_ratio=config.mae_masking_ratio,
            masking_method=config.mae_masking_method,
            decoder_depth=config.mae_decoder_depth,
            decoder_heads=config.mae_decoder_heads,
            decoder_dim_head=config.mae_decoder_dim_head,
            pre_train='train',
            plot=False
    ):
        super().__init__()
        assert 0 <= masking_ratio < 1, 'masking ratio must be kept between 0 and 1'
        self.masking_ratio = masking_ratio
        self.masking_method = masking_method
        # extract some hyperparameters and functions from encoder (vision transformer to be trained)
        self.pre_train = pre_train

        # --- Encoder ---
        self.encoder = ViT1D()
        encoder = self.encoder
        total_tokens, encoder_dim = encoder.pos_embedding.shape[-2:]
        self.L = total_tokens - 1  # number of patches
    
        self.to_patch, self.patch_to_emb = encoder.to_patch_embedding[:2]  # to_patch-切片，patch_to_emb-切片嵌入
        pixel_values_per_patch = self.patch_to_emb.weight.shape[-1]  # ？

        # decoder parameters
        self.enc_to_dec = nn.Linear(encoder_dim, decoder_dim) if encoder_dim != decoder_dim else nn.Identity()
        self.mask_token = nn.Parameter(torch.randn(decoder_dim))
        self.cls_token = nn.Parameter(torch.randn(encoder_dim))
        
        self.decoder = Transformer(dim=decoder_dim, depth=decoder_depth, heads=decoder_heads, dim_head=decoder_dim_head,
                                   mlp_dim=decoder_dim * 4)
        self.decoder_pos_emb = nn.Embedding(total_tokens, decoder_dim)
        self.to_pixels = nn.Linear(decoder_dim, pixel_values_per_patch)
        # self.to_pixels = nn.Conv1d(decoder_dim,pixel_values_per_patch,kernel_size=1)
        # self.loss_funtion = nn.MSELoss(reduce=None, size_average=False)
        self.plot = plot

    def random_masking(self, x, mask_ratio):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))
        # print(len_keep)

        if torch.rand(1) > 0:
            noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
        else:
            sequence = torch.arange(L)
            noise = sequence.repeat(N, 1).to(x.device)
        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        # print(torch.sort(ids_shuffle, dim=1))
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        ids_mask = ids_shuffle[:, len_keep:]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore, ids_mask, ids_keep

    def loss_function(self,
                      pred,
                      input):

        # print(vq_loss)
        # print(self.calculate_cos_loss(recons, input))
        recons_loss = nn.MSELoss()(pred, input)
        return {'loss': recons_loss, }

    def calculate_cos_loss(self, rec, target):
        target = target / (target.norm(dim=-1, keepdim=True) + 1e-11)
        rec = rec / (rec.norm(dim=-1, keepdim=True) + 1e-11)
        rec_loss = (1 - (target * rec).sum(-1)).mean()

        return rec_loss


    def getEmbeding(self, signal):

        with torch.no_grad():
            patches = self.to_patch(signal)
            batch, num_patches, *_ = patches.shape

            # random mask
            tokens = self.patch_to_emb(patches)
            tokens = tokens + self.encoder.pos_embedding[:, 1:(num_patches + 1)]
            # x, mask, ids_restore, ids_mask, ids_keep = self.random_masking(tokens, self.masking_ratio)
            cls_token = self.cls_token + self.encoder.pos_embedding[:, :1, :]
            cls_tokens = cls_token.expand(tokens.shape[0], -1, -1)
            x = torch.cat((cls_tokens, tokens), dim=1)
            encoded_tokens = self.encoder.transformer(x)[:, 1:, :]
        return encoded_tokens

    def forward(self, signal, train=True):
        device = signal.device

        # 1) 패치 + 임베딩 (+pos)
        patches = self.to_patch(signal)                                 # (B, L, pl)
        batch, num_patches, _ = patches.shape
        assert num_patches == self.L, f"num_patches({num_patches}) != L({self.L})"   # NEW

        tokens = self.patch_to_emb(patches)                              # (B, L, dim)
        tokens = tokens + self.encoder.pos_embedding[:, 1:(self.L + 1)]  # (B, L, dim)

        # 2) 랜덤 마스킹
        x, mask, ids_restore, ids_mask, ids_keep = self.random_masking(tokens, self.masking_ratio)
        # x: (B, keep, dim), ids_restore: (B, L), ids_mask/keep: (B, masked/keep)

        # 3) CLS 추가 + Encoder
        cls_token = self.cls_token + self.encoder.pos_embedding[:, :1, :]    # (1,1,enc_dim)
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)                    # (B,1,enc_dim)
        x = torch.cat((cls_tokens, x), dim=1)                                # (B,1+keep,enc_dim)
        encoded_tokens = self.encoder.transformer(x)                          # (B,1+keep,enc_dim)

        # 4) Decoder 입력 준비
        x = self.enc_to_dec(encoded_tokens)                                   # (B,1+keep,dec_dim)

        # CHANGED: 정확한 마스크 개수 사용
        num_masked = ids_mask.shape[1]                                        # NEW
        # mask 토큰 만들기
        mask_tokens = self.mask_token.view(1, 1, -1).expand(batch, num_masked, x.shape[2])  # (B, masked, dec_dim)  # CHANGED

        # (B, L, dec_dim) 만들기: [unmasked(decoder) + mask_tokens]
        x_no_cls = x[:, 1:, :]                                                # (B, keep, dec_dim)
        dec_seq = torch.cat([x_no_cls, mask_tokens], dim=1)                    # (B, L, dec_dim)  # CHANGED

        # 원래 순서로 unshuffle (ids_restore: (B, L))
        dec_seq = torch.gather(dec_seq, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # (B,L,dec_dim)

        # 앞에 CLS 다시 붙이기
        x_full = torch.cat([x[:, :1, :], dec_seq], dim=1)                      # (B, 1+L, dec_dim)

        # 5) 위치 임베딩(Decoder) + Transformer(Decoder)
        total_tokens = self.L + 1                                              # NEW
        all_indices = torch.arange(total_tokens, device=device).unsqueeze(0).expand(batch, -1)  # (B,1+L)  # CHANGED
        decoder_tokens = x_full + self.decoder_pos_emb(all_indices)            # (B,1+L,dec_dim)

        decoded_tokens = self.decoder(decoder_tokens)                          # (B,1+L,dec_dim)
        decoded_tokens = decoded_tokens[:, 1:, :]                               # (B,L,dec_dim)

        # 6) 픽셀 복원 + loss
        pred_pixel_values = self.to_pixels(decoded_tokens)                      # (B,L,pl)

        # index gather
        batch_range = torch.arange(batch, device=device)[:, None]
        pred_masked = pred_pixel_values[batch_range, ids_mask]                  # (B,masked,pl)
        masked_patches = patches[batch_range, ids_mask]                         # (B,masked,pl)

        if self.plot:
            return patches, pred_pixel_values, ids_mask

        if self.pre_train == 'train':
            pred_unmasked = pred_pixel_values[batch_range, ids_keep]            # (B,keep,pl)
            unmasked_patches = patches[batch_range, ids_keep]                   # (B,keep,pl)
            return self.loss_function(pred_masked, masked_patches), \
                   self.loss_function(pred_unmasked, unmasked_patches)

def plot_maskECG(signal, patches,pred_pixel_values ,masked_indices,epoch = None):

    signal = signal.detach().cpu().numpy().reshape(-1)
    patches = patches.detach().cpu().numpy().reshape(config.input_signal_len // config.vit_patch_length, config.vit_patch_length)

    pred_pixel_values = pred_pixel_values.detach().cpu().numpy().reshape(-1, config.vit_patch_length)
    masked_indices = masked_indices.detach().cpu().numpy().reshape(-1)
    print(masked_indices)
    fig, axs = plt.subplots(3, 1, figsize=(6, 8))
    axs[0].plot(signal)
    axs[0].set_title('ecg')
    ecg2 = patches.reshape(-1)
    axs[1].plot(ecg2)
    for i in masked_indices:
        axs[1].plot(range(i * config.vit_patch_length, (i+1) * config.vit_patch_length), patches[i], "r")

    axs[1].set_title('ecg with mask')
    # for i,mask in enumerate(pred_pixel_values):
    #     patches[masked_indices[i]] = mask
    ecg3 = pred_pixel_values.reshape(-1)
    axs[2].plot(ecg3)
    axs[2].set_title('new ecg')

    plt.tight_layout()

    # plt.savefig(f"./maeResult/ModelPretrain/fig/fig_{epoch}.png")
    plt.show()
    # plt.close()

class maeDataset(torch.utils.data.Dataset):
    def __init__(self, ecgs):

        self.dataSet = torch.from_numpy(np.array(ecgs))
        self.n_data= len(ecgs)
        print("Num samples:", self.n_data)

    def __getitem__(self, item):
        return self.dataSet[item]

    def __len__(self):
        return self.n_data


def seed_torch(seed=1029):
    os.environ['PYTHONHASHSEED'] = str(seed)  
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def getPretrainData():
    target_len = config.input_signal_len

    path = os.path.join(current_dir, 'dataset', 'ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3')
    Y = pd.read_csv(os.path.join(path, 'ptbxl_database.csv'), index_col='ecg_id')
    Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))
    X = [os.path.join(path, row.filename_hr) for _, row in Y.iterrows()]  # 고해상도 파일 사용

    ecgs = []
    lead_list = [0, 1]

    for lead in lead_list:
        for file in X:
            ecgData = wfdb.rdsamp(file)[0]
            # for lead in [1]:
            ecgSig = ecgData[:, lead]
            ecgSig = IIRRemoveBL(ecgSig, 500, Fc=0.67)
            ecgSig = scipy.signal.resample(np.array(ecgSig).reshape(-1), target_len)
            # ecgSig = median_filter(ecgSig)
            ecgSig = normalize_linear(ecgSig.reshape(1, target_len)).reshape(target_len)
            ecgs.append(ecgSig)

        print("PTB-XL: ", end="  ")
        print(len(X))

        # Chapman
        with h5py.File(os.path.join(current_dir, "dataset", "Chapman", "Chapman.hdf5"), 'r') as f:
            ecgSig = np.array(f['data'])
            print("chapman: ", end="  ")
            print(len(ecgSig))
            for ecgData in ecgSig:
                ecgSig = ecgData[lead, :]
                ecgSig = IIRRemoveBL(ecgSig, 500, Fc=0.67)
                ecgSig = scipy.signal.resample(np.array(ecgSig).reshape(-1), target_len)
                # ecgSig = median_filter(ecgSig)
                ecgSig = normalize_linear(ecgSig.reshape(1, target_len)).reshape(target_len)
                ecgs.append(ecgSig)

        # Georgia        
        with h5py.File(os.path.join(current_dir, "dataset", "Georgia", "Georgia.hdf5"), 'r') as f:
            ecgSig = np.array(f['data'])
            print("Georgia: ", end="  ")
            print(len(ecgSig))
            for ecgData in ecgSig:
                ecgSig = ecgData[lead, :]
                ecgSig = IIRRemoveBL(ecgSig, 500, Fc=0.67)
                ecgSig = scipy.signal.resample(np.array(ecgSig).reshape(-1), target_len)
                # ecgSig = median_filter(ecgSig)
                ecgSig = normalize_linear(ecgSig.reshape(1, target_len)).reshape(target_len)
                ecgs.append(ecgSig)

    trainData, testData  = train_test_split(ecgs, test_size=0.1, random_state=111)
    # valData, testData = train_test_split(testData, test_size=0.5)
    return trainData, testData,

if __name__ == "__main__":
    seed_torch(111)

    DEVICE = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

    trainData, testData = getPretrainData()

    model = MAE_linearmask(pre_train="train").to(DEVICE)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params: {} M'.format(n_parameters / 1e6))

    dataloader = DataLoader(maeDataset(trainData), batch_size=128, shuffle=True)
    dataloader_test = DataLoader(maeDataset(testData), batch_size=32, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epoch, eta_min=config.min_lr)

    train_loss, val_loss = [], []
    best_performance = float('inf')

    for epoch in range(1, config.max_epoch + 1):
        model.train()
        loop = tqdm.tqdm(enumerate(dataloader), desc="Training")
        total_loss_train = 0.0

        for i, data_source in loop:
            optimizer.zero_grad()
            ecg = data_source.type(torch.FloatTensor)
            ecg = ecg.to(DEVICE)
            masked_loss, unmasked_loss = model(ecg)
            loss = 0.7 * masked_loss["loss"] + 0.3 * unmasked_loss["loss"]
            
            # === NaN/Inf 감지 ===
            if not torch.isfinite(loss):
                print("\n[ERROR] Non-finite loss detected!")
                print(f"Step: {i}")
                print(f"masked_loss: {masked_loss['loss'].item()}")
                print(f"unmasked_loss: {unmasked_loss['loss'].item()}")
                print(f"Combined loss: {loss.item()}")
                print(f"ECG tensor shape: {ecg.shape}")
                print(f"ECG finite? {torch.isfinite(ecg).all().item()}")
                bad_indices = torch.where(~torch.isfinite(ecg))
                if bad_indices[0].numel() > 0:
                    print(f"Non-finite ECG indices (up to 5 shown): {list(zip(*[b[:5].tolist() for b in bad_indices]))}")
                raise ValueError("Loss became NaN or Inf!")
            
            loss.backward()
            optimizer.step()
            total_loss_train += loss.item()
            loop.set_description(f'Epoch [{epoch}/{config.max_epoch}]')
            loop.set_postfix(masked_loss=masked_loss["loss"].item())

        scheduler.step()
        loss_train = total_loss_train / len(dataloader)
        print('Training set:')
        print('Epoch: ' + str(epoch) + ', Loss: ' + str(loss_train))
        train_loss.append(loss_train)

        # ---- eval ----
        model.eval()
        pred_loss = 0.0

        with torch.no_grad():
            for ecg in dataloader_test:
                ecg = ecg.type(torch.FloatTensor).to(DEVICE)
                loss, _ = model(ecg)
                pred_loss += loss["loss"].item()
        pred_loss = pred_loss / len(dataloader_test)
        val_loss.append(pred_loss)

        if pred_loss < best_performance:
            best_performance = pred_loss
            print('best_performance: {:.4f}'.format(best_performance))
            os.makedirs(config.output_dir, exist_ok=True)
            torch.save(model.state_dict(),
                        config.output_dir + f"/pretrain_result/mask_unmask_model_{epoch}.pth")
            # with torch.no_grad():
            #     model.plot = True
            #     for _, ecg in enumerate(dataloader_test):
            #         for i in range(1):
            #             sig = ecg[i].reshape(1, 1280).type(torch.FloatTensor).to(DEVICE)
            #             patches, pred_pixel_values, masked_indices = model(sig)
            #             plot_maskECG(ecg[i], patches, pred_pixel_values, masked_indices, epoch+1)
            #         break
            #     model.plot = False

    plt.figure(2)
    plt.plot(train_loss, "r")
    plt.plot(val_loss, "b")
    plt.show()