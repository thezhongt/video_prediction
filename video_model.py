import torch
import torch.nn as nn
from img2vec_pytorch import Img2Vec


class Img2Vec_override(Img2Vec):

    def __init__(self, device):
        super(Img2Vec_override, self).__init__(cuda=True)
        self.device = device
        self.temp_embedding = torch.zeros(1, self.layer_output_size, 1, 1) # (1, D, 1, 1)
        self.model = self.model.to(device)
        self.scaler = self.scaler.to(device)
        self.normalize = self.normalize.to(device)
        self.temp_embedding = self.temp_embedding.to(device)

    def get_vec(self, X):
        B,C,L,H,W = X.shape

        X2 = X.permute(0,2,1,3,4) # (B,L,C,H,W)
        X3 = X2.reshape(-1,C,H,W) # (B*L,C,H,W)

        X4 = self.normalize(X3)
        B_L = X4.shape[0]
        my_embedding = self.temp_embedding.repeat(B_L, 1, 1, 1) #(B*L,D,1,1)

        def copy_data(m, i, o):
            my_embedding.copy_(o.data)
            #print("copied!")

        # TODO: Can we check if the hook is actually called + influences X
        hook = self.extraction_layer.register_forward_hook(copy_data)
        with torch.no_grad():
            X5 = self.model(X4) # (B*L,D)
        hook.remove()
        X6 = X5.reshape(B,L,-1) # (B, L, D)
        return X6


class PositionalEmbedding(nn.Module):

    def __init__(self, L, D):
        """Positional embeddings

        Arguments:
        L -- Number of frames in video
        D -- Embedding dimension
        """

        super(PositionalEmbedding, self).__init__()
        self.pos_embd = nn.Embedding(L, D)
        self.layer_norm = nn.LayerNorm(D)

        positions = torch.arange(L, dtype=torch.long).reshape(1, -1) # (1, L)
        self.register_buffer("positions", positions)


    def forward(self, batch):

        # Get batch size
        B = batch.shape[0] # (B, L, D)

        # Repeat positions B times
        pos = self.positions.repeat(B, 1) # (B, L)

        # Embed token
        token_embd = self.pos_embd(pos) # (B, L, D)
        token_embd2 = self.layer_norm(token_embd) # (B, L, D)
        return batch + token_embd2


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.activation = nn.LeakyReLU()
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, X):
        X = self.conv1(X)
        X = self.bn1(X)
        X = self.activation(X)
        X = self.conv2(X)
        X = self.bn2(X)
        X = self.activation(X)
        return X


class EncoderBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.conv_block = ConvBlock(in_c, out_c)
        self.pool = nn.MaxPool2d((2, 2))

    def forward(self, X):
        X = self.conv_block(X)
        P = self.pool(X)
        return X, P


class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c

        #self.transConv = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=1)
        self.transConv = nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.activation = nn.LeakyReLU()
        self.conv1 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(out_c)
        self.res_conv = ConvBlock(2*out_c, out_c)

    def forward(self, X, P):
        X = self.transConv(X)
        X = self.bn1(X)
        X = self.activation(X)
        X = self.conv1(X)
        X = self.bn2(X)
        X = self.activation(X)
        X = self.conv2(X)
        X = self.bn3(X)
        X = self.activation(X)
        X = torch.cat([X, P], axis=1)
        X = self.res_conv(X)
        return X



class HalfVideoModel(nn.Module):

    def __init__(self, L, D, device):
        super().__init__()
        self.device = device
        self.D = D
        """
        self.Img2Vec = Img2Vec_override(device)
        self.posembed = PositionalEmbedding(L, D)
        self.layer = nn.TransformerEncoderLayer(d_model=D, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer=self.layer, num_layers=4)
        self.linearLayer = nn.Linear(self.D, 3600)
        self.activation1 = nn.LeakyReLU()
        """

        """
        self.conv1 = nn.ConvTranspose2d(1, 25, 4, stride=2, padding=1)
        self.activation2 = nn.LeakyReLU()
        self.conv2 = nn.ConvTranspose2d(25, 25, 4, stride=2, padding=1)
        self.activation3 = nn.LeakyReLU()
        self.conv3 = nn.ConvTranspose2d(25, 25, 4, stride=2, padding=1)
        self.activation4 = nn.LeakyReLU()
        self.conv4 = nn.Conv2d(25, 3, kernel_size=3, padding=1)
        self.activation5 = nn.Sigmoid()
        """
        self.encoder1 = EncoderBlock(3, 8)
        self.encoder2 = EncoderBlock(8, 16)
        self.encoder3 = EncoderBlock(16, 32)

        self.bottleneck = ConvBlock(32, 64)

        self.decoder1 = DecoderBlock(64, 32)
        self.decoder2 = DecoderBlock(32, 16)
        self.decoder3 = DecoderBlock(16, 8)


    #def forward(self, X, idxs): ##TODO: Fix the format of idxs to a 1d list of tuples (x,y)
    def forward(self, X):

        X = X.reshape(-1, 3, 360, 640) # ("B", W, H)

        """
        with torch.no_grad():
            X = self.Img2Vec.get_vec(X) # (B,L,D)
        """
        B = X.shape[0]
        L = X.shape[1]
        """
        with torch.no_grad():
            mask = torch.zeros((B,L), dtype=torch.bool)
            mask = mask.to(self.device) #TODO: start this on the gpu instead of move
            mask[idxs[0,:], idxs[1,:]] = True
            X[idxs[0,:], idxs[1,:], :] = 0.0 
        X = self.posembed(X)
        X = self.transformer(X, src_key_padding_mask=mask)
        X = X[idxs[0,:], idxs[1,:], :] # (?,?,D)
        X = X.reshape(-1, self.D) # (?,D)

        #ready to decode
        X = self.activation1(self.linearLayer(X)) #(?, 3600)
        X = X.reshape(-1, 45, 80) # (?, 45, 80)
        X = X.reshape(-1, 1, 45, 80) #(?, 1, 45, 80)
        """

        S1, P1 = self.encoder1(X) # (?, 8, 180, 320)
        #print("After encoder1", S1.shape, P1.shape)
        S2, P2 = self.encoder2(P1) # (?, 16, 90, 160)
        #print("After encoder2", S2.shape, P2.shape)
        S3, P3 = self.encoder3(P2) # (?, 32, 45, 80)
        X = self.bottleneck(P3) # (?, 64, 45, 80)
        #print("After bottleneck", X.shape)

        X = self.decoder1(X, S3) # (?, 32, 90, 160)
        X = self.decoder2(X, S2) # (?, 16, 180, 320)
        X = self.decoder3(X, S1) # (?, 8, 320, 640)

        """
        to_predict6 = self.activation2(self.conv1(to_predict5)) #(?, 5, 90, 160)
        to_predict7 = self.activation3(self.conv2(to_predict6)) #(?, 10, 180, 320)
        to_predict8 = self.activation4(self.conv3(to_predict7)) #(?, 3, 360, 640)
        to_predict9 = self.activation5(self.conv4(to_predict8))
        return(to_predict9)
        """

        return X


class VideoModel(nn.Module):

    def __init__(self, L, D, device):
        super().__init__()
        self.device = device
        self.D = D
        self.res_conv = ConvBlock(16, 8)
        self.output = nn.Conv2d(8, 3, kernel_size=1, padding=0)
        self.prev_video_model = HalfVideoModel(L, D, device)
        self.next_video_model = HalfVideoModel(L, D, device)


    def forward(self, X_prev, X_next):
        X_prev = self.prev_video_model(X_prev)
        X_next = self.next_video_model(X_next)
        X = torch.cat([X_prev, X_next], axis=1)
        X = self.res_conv(X)
        X = self.output(X)
        return X
