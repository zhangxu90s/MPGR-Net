import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List, Union



class CrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=3):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # 定义线性层，将 CLS token 投影为 Query
        self.cls_proj = nn.Linear(embed_dim, embed_dim)
        # 定义线性层，将 patch tokens 投影为 Key 和 Value（输出维度*2是为了后续 chunk）
        self.patch_proj = nn.Linear(embed_dim, embed_dim * 2)

        # 核心多头注意力层，用于计算 CLS 和 Patch 之间的交互
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            batch_first=True  # 确保输入维度为 [Batch, Seq, Channel]
        )

        # 响应投影层：用于生成通道门控信号（Gate）
        self.response_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()   # 使用 Sigmoid 将值映射到 0-1 之间，起到开关作用
        )

        # 标准化层
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, patch_tokens, cls_token):
        # 获取输入维度：B=批大小, N=序列长度, C=通道维度
        B, N, C = patch_tokens.shape

        # 1. 处理 Query: 将 CLS token 投影并增加一个维度变为 [B, 1, C]
        cls_q = self.cls_proj(cls_token).unsqueeze(1) 

        # 2. 处理 Key/Value: 投影后在最后一个维度切分为 K 和 V
        patch_kv = self.patch_proj(patch_tokens)
        patch_k, patch_v = patch_kv.chunk(2, dim=-1)

        # 3. 交叉注意力计算：以全局 CLS 为 Q，局部 Patch 为 K, V
        # 结果 response 的维度是 [B, 1, C]，代表全局信息对局部特征的聚合反馈
        response, _ = self.attn(
            query=cls_q,
            key=patch_k,
            value=patch_v
        ) 

        
        # 4. 生成门控权重：通过 Sigmoid 得到每个通道的增强系数
        gate = self.response_proj(response)  # [B, 1, C]

        # 5. 残差连接 + 门控：用全局反馈增强原始局部 patch 特征
        patch_tokens = patch_tokens + gate * patch_tokens
        # 6. 层标准化
        patch_tokens = self.norm(patch_tokens)

        return patch_tokens

    
# -----------------------------------------------------------
# Multi-scale Graph Convolution Block
# -----------------------------------------------------------
class MultiScaleGraphConvBlock(nn.Module):
    """
    Multi-scale Graph Convolution Block
    x_{l+1} = x_l + W_self * x_l + \sum_{i} (W_neigh_i * (A_i x_l))
    """

    def __init__(self, dim: int, num_scales: int, dropout: float = 0.1):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.self_proj = nn.Linear(dim, dim)
        
        # 为每个尺度的图结构创建一个独立的投影层
        self.neigh_projs = nn.ModuleList([
            nn.Linear(dim, dim) for _ in range(num_scales)
        ])
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adjs: List[torch.Tensor]) -> torch.Tensor:
        # Graph message passing
        h = self.norm1(x)
        
        # 本地特征自投影
        out = self.self_proj(h)
        
        # 多尺度邻居特征聚合
        for adj, neigh_proj in zip(adjs, self.neigh_projs):
            neigh = torch.matmul(adj, h)
            out = out + neigh_proj(neigh)

        x = x + self.dropout(out)
        return x


# -----------------------------------------------------------
# Multi-scale Patch Graph Reasoning Network
# -----------------------------------------------------------
class MultiScalePatchGraphReasoner(nn.Module):
    """
    Multi-layer Multi-scale Graph Reasoning over patch tokens
    """

    def __init__(
        self,
        dim: int,
        num_scales: int,
        depth: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.blocks = nn.ModuleList(
            [
                MultiScaleGraphConvBlock(
                    dim,
                    num_scales=num_scales,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, adjs: List[torch.Tensor]) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, adjs)

        return self.out_norm(x)
    

    
# -----------------------------------------------------------
# Segmenter (Multi-scale Version)
# -----------------------------------------------------------
class Segmenter(nn.Module):
    """
    ViT + Multi-scale Graph Reasoning + Decoder
    """

    def __init__(
        self,
        encoder,
        decoder,
        n_cls,
        embed_dim: int = 384,
        gnn_layers: int = 8,
        dropout: float = 0.1,
        graph_connectivities: Union[List[int], Tuple[int, ...]] = (4, 8, 12, 16), # 支持多个尺度
    ): 
        ########### LUAD 8, (4, 8, 12, 16)
        ########### BCSS 8, (4, 8, 12, 16, 20, 24)
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.n_cls = n_cls
        self.graph_connectivities = graph_connectivities

        # -----------------------------------
        # Patch size
        # -----------------------------------
        self.patch_size = encoder.patch_size
        if isinstance(self.patch_size, tuple):
            self.patch_h, self.patch_w = self.patch_size
        else:
            self.patch_h = self.patch_w = int(self.patch_size)

        # -----------------------------------
        # Feature dimensions
        # -----------------------------------
        encoder_dim = getattr(encoder, "embed_dim", embed_dim)

        self.encoder_dim = encoder_dim
        self.graph_dim = embed_dim

        self.cross_att = CrossAttention(embed_dim)


        # -----------------------------------
        # Graph reasoning module
        # -----------------------------------
        self.graph_reasoner = MultiScalePatchGraphReasoner(
            dim=embed_dim,
            num_scales=len(self.graph_connectivities),
            depth=gnn_layers,
            dropout=dropout,
        )

        # -----------------------------------
        # adjacency cache
        # -----------------------------------
        self._adj_cache: Dict[
            Tuple[int, int, str, int, str, int],
            torch.Tensor,
        ] = {}

    # -----------------------------------------------------------
    # Infer patch grid (保持不变)
    # -----------------------------------------------------------
    def _infer_grid_size(self, h: int, w: int, num_patches: int) -> Tuple[int, int]:
        patch_h = max(1, math.ceil(h / self.patch_h))
        patch_w = max(1, math.ceil(w / self.patch_w))

        if patch_h * patch_w == num_patches:
            return patch_h, patch_w

        target_ratio = h / max(w, 1)
        best_pair = None
        best_score = float("inf")

        for gh in range(1, int(math.sqrt(num_patches)) + 1):
            if num_patches % gh != 0:
                continue
            gw = num_patches // gh
            for cand_h, cand_w in ((gh, gw), (gw, gh)):
                score = abs((cand_h / max(cand_w, 1)) - target_ratio)
                if score < best_score:
                    best_score = score
                    best_pair = (cand_h, cand_w)

        if best_pair is None:
            raise ValueError(f"Cannot infer patch grid from num_patches={num_patches}")

        return best_pair

    # -----------------------------------------------------------
    # Build adjacency matrix (修改：接受 connectivity 参数)
    # -----------------------------------------------------------
    def _build_grid_adjacency(
        self,
        grid_h: int,
        grid_w: int,
        connectivity: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:

        device_index = -1 if device.index is None else device.index

        key = (grid_h, grid_w, device.type, device_index, str(dtype), connectivity)

        if key in self._adj_cache:
            return self._adj_cache[key]

        num_nodes = grid_h * grid_w
        adj = torch.zeros(num_nodes, num_nodes, device=device, dtype=dtype)

        # Connectivity mapping
        if connectivity == 4:
            neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))
        elif connectivity == 8:
            neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        elif connectivity == 12:
            neighbors = (
                (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
                (0, -2), (0, 2), (-2, 0), (2, 0),
            )
        elif connectivity == 16:
                    neighbors = (
                        # 1-8: 基础 8 连通 (3x3 内部)
                        (-1, -1), (-1, 0), (-1, 1), 
                        (0, -1),           (0, 1), 
                        (1, -1),  (1, 0),  (1, 1),

                        # 9-12: 扩展十字方向 (距离为 2)
                        (0, -2), (0, 2), (-2, 0), (2, 0),

                        # 13-16: 扩展四个顶角 (5x5 的四个角)
                        (-2, -2), (-2, 2), (2, -2), (2, 2)
                    )
        elif connectivity == 20:
                    neighbors = (
                        # 1-8: 基础 8 连通
                        (-1, -1), (-1, 0), (-1, 1),
                        (0, -1),           (0, 1),
                        (1, -1),  (1, 0),  (1, 1),

                        # 9-12: 轴向距离为 2 的点 (十字)
                        (-2, 0), (2, 0), (0, -2), (0, 2),

                        # 13-16: 四个远角顶点
                        (-2, -2), (-2, 2), (2, -2), (2, 2),

                        # 17-20: 骑士位 (L型走法，选 4 个对称点)
                        # 这里的组合可以根据对称性选择，通常选长轴方向
                        (-2, -1), (-2, 1), (2, -1), (2, 1)
                    )
        elif connectivity == 24:
                    neighbors = (
                        (-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),
                        (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
                        ( 0, -2), ( 0, -1),          ( 0, 1), ( 0, 2),
                        ( 1, -2), ( 1, -1), ( 1, 0), ( 1, 1), ( 1, 2),
                        ( 2, -2), ( 2, -1), ( 2, 0), ( 2, 1), ( 2, 2)
                    )
        elif connectivity == 28:
                    neighbors = (
                        # 1-24: 基础 24 连通 (5x5 区域，除去中心点)
                        (-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),
                        (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
                        ( 0, -2), ( 0, -1),           ( 0, 1), ( 0, 2),
                        ( 1, -2), ( 1, -1), ( 1, 0), ( 1, 1), ( 1, 2),
                        ( 2, -2), ( 2, -1), ( 2, 0), ( 2, 1), ( 2, 2),

                        # 25-28: 扩展十字方向 (距离为 3)
                        (0, -3), (0, 3), (-3, 0), (3, 0)
                    )
        else:
            raise ValueError(f"Unsupported connectivity: {connectivity}")

        for r in range(grid_h):
            for c in range(grid_w):
                src = r * grid_w + c
                adj[src, src] = 1.0

                for dr, dc in neighbors:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < grid_h and 0 <= nc < grid_w:
                        dst = nr * grid_w + nc
                        adj[src, dst] = 1.0

        degree = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        adj = adj / degree

        self._adj_cache[key] = adj
        return adj

    # -----------------------------------------------------------
    # Forward
    # -----------------------------------------------------------
    def forward(self, im: torch.Tensor):
        h, w = im.shape[2], im.shape[3]

        # -----------------------------------
        # Encoder
        # -----------------------------------
        x = self.encoder(im, return_features=True)

        cls_token = x[:, 0]
        num_extra_tokens = 1 + getattr(self.encoder, "distilled_num", 0)
        patch_token = x[:, num_extra_tokens:]
                

        '''
        patch_token = self.cross_att(patch_token,cls_token)
        
        '''

        B, N, _ = patch_token.shape
        grid_h, grid_w = self._infer_grid_size(h, w, N)

        # -----------------------------------
        # Multi-scale Graph reasoning
        # -----------------------------------
        
        # 构建多个尺度的邻接矩阵
        adjs = []
        for conn in self.graph_connectivities:
            adj = self._build_grid_adjacency(
                grid_h=grid_h,
                grid_w=grid_w,
                connectivity=conn,
                device=patch_token.device,
                dtype=patch_token.dtype,
            )
            adj = adj.unsqueeze(0).expand(B, -1, -1)
            adjs.append(adj)

        # 传入带有多个尺度邻接矩阵的推理器
        patch_token = self.graph_reasoner(patch_token, adjs)
        
        
        # -----------------------------------
        # Decoder
        # -----------------------------------
        fin_patch_masks, _, _ = self.decoder(
            patch_token,
            (h, w),
            distilled=False,
        )

        fin_pix_masks = F.interpolate(
            fin_patch_masks,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        return {
            "fin_patch_masks": fin_patch_masks,
            "fin_pix_masks": fin_pix_masks
        }