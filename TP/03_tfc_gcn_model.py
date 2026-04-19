"""
TFC-GCN: Temporal Feature Cross-Extraction Graph Convolutional Network
Implementación basada en Wang & Deng (Sensors 2023).

Adaptaciones al paper original:
- 33 joints MediaPipe (vs 25 del NTU RGB+D con Kinect)
- Entrada 2D+z estimado de MediaPipe (vs 3D real de Kinect)
- T=64 frames (vs T=300 del paper)

Referencia: Wang K, Deng H. TFC-GCN: Lightweight Temporal Feature
Cross-Extraction Graph Convolutional Network for Skeleton-Based
Action Recognition. Sensors 2023, 23, 5593.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

NUM_JOINTS = 33

# Aristas del esqueleto MediaPipe (conexiones bilaterales)
SKELETON_EDGES = [
    # Cara
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Hombros
    (11, 12),
    # Brazo izquierdo
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Brazo derecho
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Torso
    (11, 23), (12, 24), (23, 24),
    # Pierna izquierda
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Pierna derecha
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]


def build_adjacency(num_joints: int, edges: list) -> torch.Tensor:
    """
    Construye la matriz de adyacencia normalizada D^{-1/2} (A + I) D^{-1/2}.
    Eq.(1) del paper.
    """
    A = np.zeros((num_joints, num_joints), dtype=np.float32)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    np.fill_diagonal(A, 1.0)  # auto-conexiones

    degree = A.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(degree, 1e-8)))
    A_norm = d_inv_sqrt @ A @ d_inv_sqrt
    return torch.tensor(A_norm, dtype=torch.float32)


# ─────────────────────────────────────────────
# Bloques base
# ─────────────────────────────────────────────

class GCNLayer(nn.Module):
    """
    Convolución sobre el grafo del esqueleto.
    f_out = σ(Σ_k W (A_v f_in) ⊙ M_v)   [Eq. 2 del paper]
    """

    def __init__(self, in_ch: int, out_ch: int, A: torch.Tensor):
        super().__init__()
        self.register_buffer('A', A)
        self.W = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_ch)
        # Máscara de atención aprendible sobre el grafo (Eq. 2: M_v)
        self.M = nn.Parameter(torch.ones(A.shape))

        if in_ch != out_ch:
            self.residual = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1),
                                          nn.BatchNorm2d(out_ch))
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V)
        N, C, T, V = x.shape
        A_eff = self.A * self.M  # (V, V)

        # Multiplicación por la adyacencia en la dimensión de joints
        # (N,C,T,V) → (N*T, C, V) → agrega vecinos → (N,C,T,V)
        x_flat = x.permute(0, 2, 1, 3).reshape(N * T, C, V)
        x_agg = torch.einsum('ncv,vw->ncw', x_flat, A_eff)
        x_agg = x_agg.reshape(N, T, C, V).permute(0, 2, 1, 3)

        out = self.bn(self.W(x_agg))
        return F.relu(out + self.residual(x))


class GatedCNNUnit(nn.Module):
    """
    Unidad de CNN con compuerta (Dauphin et al. 2017, aplicado a skeletons).
    G = (H * W1 + b1) ⊗ sigmoid(channel_att(H * W2 + b2))
    Con atención de canal tipo SE para refinar la compuerta.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0))
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0))
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)

        # Atención de canal (Eq. 10 del paper: Channel(X))
        r = max(channels // 4, 1)
        self.ch_fc1 = nn.Linear(channels, r)
        self.ch_fc2 = nn.Linear(r, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Atención de canal sobre la compuerta
        ch = F.adaptive_avg_pool2d(x, 1).flatten(1)           # (N, C)
        ch = torch.sigmoid(self.ch_fc2(F.relu(self.ch_fc1(ch))))  # (N, C)
        ch = ch.unsqueeze(-1).unsqueeze(-1)                    # (N, C, 1, 1)

        G1 = self.bn1(self.conv1(x))
        G2 = self.bn2(self.conv2(x)) * ch
        return G1 * torch.sigmoid(G2)


class CrossExtractionConv(nn.Module):
    """
    Convolución de extracción cruzada (CE stream, Eq. 9 del paper).
    Apila FullConv y PointConv con activación Swish para extraer
    features temporales de alto nivel con retroalimentación de capas.
    """

    def __init__(self, in_ch: int, inner_ch: int):
        super().__init__()
        # Full convolutions (3x1 temporal)
        self.fc1 = nn.Sequential(nn.Conv2d(in_ch, inner_ch, (3, 1), padding=(1, 0)),
                                 nn.BatchNorm2d(inner_ch))
        self.fc2 = nn.Sequential(nn.Conv2d(inner_ch, inner_ch, (3, 1), padding=(1, 0)),
                                 nn.BatchNorm2d(inner_ch))
        # Point convolutions (1x1)
        self.pc1 = nn.Sequential(nn.Conv2d(inner_ch, inner_ch, 1), nn.BatchNorm2d(inner_ch))
        self.pc2 = nn.Sequential(nn.Conv2d(inner_ch, inner_ch, 1), nn.BatchNorm2d(inner_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H1 = F.silu(self.fc1[1](self.fc1[0](x)))     # Swish ≡ x·sigmoid(x) = SiLU
        H1_p = self.pc1[1](self.pc1[0](H1))
        H2 = F.silu(H1 + H1_p)
        H3 = F.silu(self.pc2[1](self.pc2[0](H2)))
        H3_p = F.silu(self.pc2[1](self.pc2[0](H1_p + H2)))
        return self.fc2[1](self.fc2[0](H3 + H3_p))


class TFCBlock(nn.Module):
    """
    Bloque de extracción de features temporales con cuatro streams (Fig. 4 & 6):
      1. PointConv (PC)
      2. PointConv con Pooling (PCP)
      3. Cross-Extraction Conv (CE)
      4. Gated CNN (Gate)
    Los cuatro se concatenan y fusionan con Conv2D+BN+ELU+residual.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        inner = max(out_ch // 4, 1)

        # Stream 1: Point Convolution
        self.s1 = nn.Sequential(nn.Conv2d(in_ch, inner, 1), nn.BatchNorm2d(inner), nn.ReLU())

        # Stream 2: Point Conv + Avg/Max Pooling
        self.s2_avg = nn.Sequential(
            nn.AvgPool2d((3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.Conv2d(in_ch, inner, 1), nn.BatchNorm2d(inner))
        self.s2_max = nn.Sequential(
            nn.MaxPool2d((3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.Conv2d(in_ch, inner, 1), nn.BatchNorm2d(inner))

        # Stream 3: Cross-Extraction
        self.s3 = CrossExtractionConv(in_ch, inner)

        # Stream 4: Gated CNN
        self.s4_gate = GatedCNNUnit(in_ch)
        self.s4_proj = nn.Sequential(nn.Conv2d(in_ch, inner, 1), nn.BatchNorm2d(inner))

        # Fusión de los 4 streams
        self.fuse = nn.Sequential(nn.Conv2d(inner * 4, out_ch, 1), nn.BatchNorm2d(out_ch))

        # Stride temporal para streams sin pooling built-in
        self.t_pool = nn.AvgPool2d((stride, 1)) if stride > 1 else nn.Identity()

        # Residual connection
        if in_ch != out_ch or stride > 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1),
                nn.BatchNorm2d(out_ch),
                nn.AvgPool2d((stride, 1)) if stride > 1 else nn.Identity(),
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.t_pool(self.s1(x))
        s2 = self.s2_avg(x) + self.s2_max(x)
        s3 = self.t_pool(self.s3(x))
        s4 = self.t_pool(self.s4_proj(self.s4_gate(x)))

        out = self.fuse(torch.cat([s1, s2, s3, s4], dim=1))
        return F.elu(out + self.residual(x))


class SSTAtt(nn.Module):
    """
    Stitching Spatial-Temporal Attention (Sección 3.4, Eq. 11).
    Combina la atención espacial y temporal simultáneamente:
      X_inner = FCN(AvgPool_T(X) ⊕ AvgPool_V(X))
      X_out = X ⊙ (W_T(X_inner) ⊗ W_V(X_inner))
    """

    def __init__(self, channels: int):
        super().__init__()
        half = max(channels // 2, 1)
        self.fcn = nn.Sequential(
            nn.Conv2d(channels * 2, half, 1),
            nn.BatchNorm2d(half),
            nn.Hardswish(),
        )
        self.W_T = nn.Conv2d(half, channels, 1)  # atención temporal
        self.W_V = nn.Conv2d(half, channels, 1)  # atención espacial

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, T, V = x.shape

        # Poolear en cada dimensión y expandir al tamaño original
        avg_T = x.mean(dim=2, keepdim=True).expand(-1, -1, T, -1)  # (N,C,T,V)
        avg_V = x.mean(dim=3, keepdim=True).expand(-1, -1, -1, V)  # (N,C,T,V)

        x_inner = self.fcn(torch.cat([avg_T, avg_V], dim=1))  # (N, half, T, V)

        att_T = torch.tanh(self.W_T(x_inner))  # (N, C, T, V)
        att_V = torch.tanh(self.W_V(x_inner))  # (N, C, T, V)

        # Softmax sobre la dim espacial como en el paper
        att = torch.softmax(att_T * att_V, dim=-1)
        return x * att


class GCNTFCLayer(nn.Module):
    """Bloque completo: GCN → TFC → SST-Att (un step del main stream)."""

    def __init__(self, in_ch: int, out_ch: int, A: torch.Tensor, stride: int = 1):
        super().__init__()
        self.gcn = GCNLayer(in_ch, out_ch, A)
        self.tfc = TFCBlock(out_ch, out_ch, stride=stride)
        self.att = SSTAtt(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.att(self.tfc(self.gcn(x)))


# ─────────────────────────────────────────────
# Modelo principal
# ─────────────────────────────────────────────

class TFCGCN(nn.Module):
    """
    TFC-GCN completo para clasificación de ejercicios.

    Entrada: tres tensores de shape (N, 3, T, V):
      x_J → posición relativa de joints (J)
      x_B → vector de huesos (B)
      x_C → desplazamiento relativo (C)

    La combinación JBC es la que mostró mejor accuracy en ablation (87.9%).

    Arquitectura (adaptada para MediaPipe 33 joints):
      Init J/B/C (3→64 cada uno) → Fusión (192→64) → 4× GCNTFCLayer → GAP → FC
    """

    def __init__(self, num_classes: int, num_joints: int = NUM_JOINTS,
                 in_channels: int = 3, t_frames: int = 32):
        super().__init__()

        A = build_adjacency(num_joints, SKELETON_EDGES)
        self.register_buffer('A', A)

        # Bloque de inicialización para cada stream (BN + proyección a 64ch)
        def make_init(c_in):
            return nn.Sequential(
                nn.BatchNorm2d(c_in),
                nn.Conv2d(c_in, 64, 1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
            )

        self.init_J = make_init(in_channels)
        self.init_B = make_init(in_channels)
        self.init_C = make_init(in_channels)

        # Fusión temprana de los 3 streams (192 → 64 channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(192, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        # Main stream: 4 capas GCN+TFC+SST-Att
        # Progresión de canales: 64→64→64→48(stride2)→48(stride2)
        self.layers = nn.ModuleList([
            GCNTFCLayer(64, 64, A, stride=1),
            GCNTFCLayer(64, 64, A, stride=1),
            GCNTFCLayer(64, 48, A, stride=2),
            GCNTFCLayer(48, 48, A, stride=2),
        ])

        # Cabeza de clasificación
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(48, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x_J: torch.Tensor, x_B: torch.Tensor,
                x_C: torch.Tensor) -> torch.Tensor:
        # Inicializar cada stream
        fJ = self.init_J(x_J)  # (N, 64, T, V)
        fB = self.init_B(x_B)  # (N, 64, T, V)
        fC = self.init_C(x_C)  # (N, 64, T, V)

        # Fusión temprana
        x = self.fuse(torch.cat([fJ, fB, fC], dim=1))  # (N, 64, T, V)

        # Main stream
        for layer in self.layers:
            x = layer(x)

        # Clasificación
        x = self.gap(x).flatten(1)  # (N, 48)
        x = self.drop(x)
        return self.fc(x)             # (N, num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Smoke test
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TFCGCN(num_classes=18).to(device)
    print(f"Parámetros totales: {count_parameters(model):,}")

    N, T, V = 2, 32, 33
    xJ = torch.randn(N, 3, T, V).to(device)
    xB = torch.randn(N, 3, T, V).to(device)
    xC = torch.randn(N, 3, T, V).to(device)

    out = model(xJ, xB, xC)
    print(f"Output shape: {out.shape}")  # (2, 18)
    print("✓ Forward pass OK")
