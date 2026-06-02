# server.py
# Hierarchical Optimal Transport for Residual Quantization (HOT-RQ)

import time
import torch
from model.GFT_encoder import Encoder, InnerProductDecoder
from model.GFT_ft_model import TaskModel
from model.GFT_pt_model import PretrainModel
from model.GFT_vq import VectorQuantize
from model.GFT_rq import ResidualQuantize
import torch.nn as nn
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from collections import defaultdict
import copy
from utils.basic_utils import construct_graph
from sentence_transformers import SentenceTransformer
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from torch.optim import Adam, AdamW
from scipy.stats import wasserstein_distance
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import mask_feature, dropout_adj


def l2norm(t):
    return F.normalize(t, p=2, dim=-1)


def get_quantizer(args, dim, codebook_size, codebook_dim, heads, separate_codebook_per_head,
                  decay, commitment_weight, use_cosine_sim, orthogonal_reg_weight,
                  orthogonal_reg_max_codes, orthogonal_reg_active_codes_only,
                  kmeans_init, ema_update, learnable_codebook=False):
    """
    Factory function to create quantizer based on args.quantize_type.
    """
    quantize_type = getattr(args, 'quantize_type', 'vq')
    
    if quantize_type == "rq":
        num_levels = getattr(args, 'num_rq_levels', 2)
        residual_scale = getattr(args, 'residual_scale', 1.0)
        return ResidualQuantize(
            dim=dim,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
            heads=heads,
            separate_codebook_per_head=separate_codebook_per_head,
            num_levels=num_levels,
            decay=decay,
            commitment_weight=commitment_weight,
            use_cosine_sim=use_cosine_sim,
            orthogonal_reg_weight=orthogonal_reg_weight,
            orthogonal_reg_max_codes=orthogonal_reg_max_codes,
            orthogonal_reg_active_codes_only=orthogonal_reg_active_codes_only,
            kmeans_init=kmeans_init,
            ema_update=ema_update,
            learnable_codebook=learnable_codebook,
            residual_scale=residual_scale
        )
    else:
        return VectorQuantize(
            dim=dim,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
            heads=heads,
            separate_codebook_per_head=separate_codebook_per_head,
            decay=decay,
            commitment_weight=commitment_weight,
            use_cosine_sim=use_cosine_sim,
            orthogonal_reg_weight=orthogonal_reg_weight,
            orthogonal_reg_max_codes=orthogonal_reg_max_codes,
            orthogonal_reg_active_codes_only=orthogonal_reg_active_codes_only,
            kmeans_init=kmeans_init,
            ema_update=ema_update,
            learnable_codebook=learnable_codebook
        )


class Server:
    
    def __init__(self, args, device, kmeans_init=False):
        self.per_global_message = None
        self.args = args
        self.device = device
        self.dim = 768
        
        self.encoder = Encoder(
            input_dim=self.dim,
            hidden_dim=self.dim,
            activation=nn.ReLU,
            num_layers=2,
            backbone="mysage",
            normalize="batch",
            dropout=0.15
        )

        self.vq = get_quantizer(
            args=args,
            dim=self.dim,
            codebook_size=128,
            codebook_dim=self.dim,
            heads=4,
            separate_codebook_per_head=True,
            decay=0.8,
            commitment_weight=10,
            use_cosine_sim=True,
            orthogonal_reg_weight=1,
            orthogonal_reg_max_codes=32,
            orthogonal_reg_active_codes_only=False,
            kmeans_init=kmeans_init,
            ema_update=False,
            learnable_codebook=False
        )

        self.feat_recon_decoder = nn.Linear(self.dim, self.dim)
        self.topo_recon_decoder = InnerProductDecoder(hidden_dim=self.dim, output_dim=self.dim)
        self.topo_sem_recon_decoder = nn.Linear(self.dim * 2, self.dim)

        self.global_model = PretrainModel(
            encoder=self.encoder, vq=self.vq,
            feat_recon_decoder=self.feat_recon_decoder,
            topo_recon_decoder=self.topo_recon_decoder,
            topo_sem_recon_decoder=self.topo_sem_recon_decoder,
        ).to(device)
        
        self.round_id = 0 
        
        # HOT-RQ hyperparameters
        self.ot_epsilon = 0.1
        self.ot_iterations = 30
        self.residual_coupling_strength = 0.5
        self.transport_quality_temperature = 2.0
        self.codebook_momentum = 0.8
        
        # Storage
        self.personalized_glb_model_list = []
        self.transport_plans_cache = {}
        
        # pretrain model params
        self.pretrain_epochs = 2
        self.pretrain_batch_size = 1024
        self.feat_p = 0.2
        self.edge_p = 0.2
        self.topo_recon_ratio = 0.1
        self.feat_lambda = 100
        self.topo_lambda = 0.01
        self.topo_sem_lambda = 100
        self.sem_lambda = 1
        self.sem_encoder_decay = 0.99
        self.pretrain_lr = 1e-4
        self.separate_codebook_per_head = True
        self.separate_decoder_for_each_head = True
        self.use_cosine_sim = True
        self.use_z_in_predict = True
        self.no_lin_clf = False
        self.no_proto_clf = False

    # ============================================================
    # Residual-Constrained Optimal Transport
    # ============================================================
    
    def compute_residual_constrained_ot(self, tokens1, freq1, tokens2, freq2, 
                                         parent_transport=None):
        """残差约束的 OT：下层传输受上层传输计划约束"""
        # 归一化频率
        p1 = (freq1 + 1e-6) / (freq1.sum() + 1e-6)
        p2 = (freq2 + 1e-6) / (freq2.sum() + 1e-6)
        
        # Cosine cost
        tokens1_norm = l2norm(tokens1)
        tokens2_norm = l2norm(tokens2)
        similarity = torch.matmul(tokens1_norm, tokens2_norm.T)
        cost = 1.0 - similarity
        
        # 如果有父层传输计划，用它来调整 cost
        if parent_transport is not None:
            parent_normalized = parent_transport / (parent_transport.sum() + 1e-10)
            parent_prior = -torch.log(parent_normalized + 1e-10)
            parent_prior = parent_prior / (parent_prior.max() + 1e-10)
            
            cost = (1 - self.residual_coupling_strength) * cost + \
                   self.residual_coupling_strength * parent_prior
        
        # Sinkhorn 迭代
        K = torch.exp(-cost / self.ot_epsilon)
        K = K.clamp(min=1e-10)
        
        u = torch.ones_like(p1)
        v = torch.ones_like(p2)
        
        for _ in range(self.ot_iterations):
            u = p1 / (K @ v + 1e-10)
            v = p2 / (K.T @ u + 1e-10)
        
        transport = u.unsqueeze(1) * K * v.unsqueeze(0)
        ot_cost = (transport * cost).sum()
        
        transport_entropy = -(transport * torch.log(transport + 1e-10)).sum()
        max_entropy = torch.log(torch.tensor(transport.numel(), dtype=torch.float, device=self.device))
        transport_quality = 1.0 - (transport_entropy / max_entropy)
        
        return transport, ot_cost, transport_quality

    # ============================================================
    # Hierarchical Transport Chain (适配原始 codebook 结构)
    # ============================================================
    
    def compute_hierarchical_transport(self, codebook1, codebook2):
        """
        计算两个 client 之间的层级传输链
        
        Args:
            codebook1, codebook2: ResidualCodebook 对象
            
        Returns:
            transport_chain: list of list[Tensor], [num_levels][num_heads]
            level_costs: list of float
            level_qualities: list of float
            aggregated_transport: list[Tensor], [num_heads]
        """
        # 通过 .levels 或 .codebooks 访问（兼容两种接口）
        if hasattr(codebook1, 'levels'):
            levels1 = codebook1.levels
            levels2 = codebook2.levels
        else:
            levels1 = codebook1.codebooks
            levels2 = codebook2.codebooks
            
        num_levels = len(levels1)
        num_heads = levels1[0].embed.data.shape[0]  # [num_heads, codebook_size, dim]
        
        transport_chain = []
        level_costs = []
        level_qualities = []
        
        for level in range(num_levels):
            level_transports = []
            level_cost = 0.0
            level_quality = 0.0
            
            for head in range(num_heads):
                # 获取 codebook embeddings 和 cluster sizes
                # 原始结构：embed.data 是 [num_heads, codebook_size, head_dim]
                tokens1 = levels1[level].embed.data[head]  # [codebook_size, head_dim]
                tokens2 = levels2[level].embed.data[head]
                freq1 = levels1[level].cluster_size[head]  # [codebook_size]
                freq2 = levels2[level].cluster_size[head]
                
                parent_transport = None
                if level > 0 and len(transport_chain) > 0:
                    parent_transport = transport_chain[level - 1][head]
                
                transport, cost, quality = self.compute_residual_constrained_ot(
                    tokens1, freq1, tokens2, freq2, parent_transport
                )
                
                level_transports.append(transport)
                level_cost += cost.item()
                level_quality += quality.item()
            
            transport_chain.append(level_transports)
            level_costs.append(level_cost / num_heads)
            level_qualities.append(level_quality / num_heads)
        
        level_weights = self._get_level_weights(num_levels)
        
        aggregated_transport = []
        for head in range(num_heads):
            agg = sum(level_weights[l] * transport_chain[l][head] 
                     for l in range(num_levels))
            aggregated_transport.append(agg)
        
        return transport_chain, level_costs, level_qualities, aggregated_transport

    # ============================================================
    # Transport-Guided Token Update (适配原始 codebook 结构)
    # ============================================================
    
    def transport_guided_token_update(self, local_codebooks, num_clients):
        """
        基于传输计划的 token 更新
        
        Args:
            local_codebooks: list of ResidualCodebook objects
            num_clients: int
        """
        if hasattr(local_codebooks[0], 'levels'):
            levels_attr = 'levels'
        else:
            levels_attr = 'codebooks'
            
        num_levels = getattr(local_codebooks[0], 'num_levels')
        
        # 从第一个 level 的 embed 获取结构信息
        first_level = getattr(local_codebooks[0], levels_attr)[0]
        num_heads = first_level.embed.data.shape[0]
        tokens_per_client = first_level.embed.data.shape[1]
        head_dim = first_level.embed.data.shape[2]
        
        all_transports = {}
        all_qualities = {}
        
        # Compute pairwise transports
        for i in range(num_clients):
            for j in range(i + 1, num_clients):
                transport_chain, costs, qualities, agg_transport = \
                    self.compute_hierarchical_transport(
                        local_codebooks[i], local_codebooks[j]
                    )
                
                avg_quality = sum(qualities) / len(qualities)
                
                all_transports[(i, j)] = agg_transport
                all_transports[(j, i)] = [t.T for t in agg_transport]
                all_qualities[(i, j)] = avg_quality
                all_qualities[(j, i)] = avg_quality
        
        # Self-transport (identity)
        for i in range(num_clients):
            identity = [torch.eye(tokens_per_client, device=self.device) 
                       for _ in range(num_heads)]
            all_transports[(i, i)] = identity
            all_qualities[(i, i)] = 1.0
        
        # Update codebooks level by level
        for level in range(num_levels):
            for head in range(num_heads):
                for target_client in range(num_clients):
                    weighted_tokens = torch.zeros(
                        tokens_per_client, head_dim, device=self.device
                    )
                    total_weight = 0.0
                    
                    for source_client in range(num_clients):
                        transport = all_transports[(source_client, target_client)][head]
                        quality = all_qualities[(source_client, target_client)]
                        
                        # 获取源 codebook tokens
                        source_levels = getattr(local_codebooks[source_client], levels_attr)
                        source_tokens = source_levels[level].embed.data[head]
                        
                        transported = torch.matmul(transport.T, source_tokens)
                        
                        weight = quality ** self.transport_quality_temperature
                        weighted_tokens += weight * transported
                        total_weight += weight
                    
                    updated_tokens = weighted_tokens / (total_weight + 1e-10)
                    
                    # 获取目标 codebook
                    target_levels = getattr(local_codebooks[target_client], levels_attr)
                    old_tokens = target_levels[level].embed.data[head]
                    
                    final_tokens = self.codebook_momentum * old_tokens + \
                                   (1 - self.codebook_momentum) * updated_tokens
                    
                    # Update codebook (直接修改 data)
                    target_levels[level].embed.data[head] = final_tokens
        
        return all_qualities

    # ============================================================
    # Transport Quality-Based Model Aggregation
    # ============================================================
    
    def compute_client_affinity_from_transport(self, all_qualities, num_clients):
        """从传输质量计算 client 亲和度矩阵"""
        affinity = torch.zeros(num_clients, num_clients, device=self.device)
        
        for i in range(num_clients):
            for j in range(num_clients):
                affinity[i, j] = all_qualities.get((i, j), 0.0)
        
        return affinity

    def execute(self, local_message_dict, local_codebooks, get_gfm=False):
        """
        执行 HOT-RQ 聚合
        
        Args:
            local_message_dict: dict, 客户端模型参数
            local_codebooks: list, 客户端 codebook 对象 (ResidualCodebook 或 CosineSimCodebook)
            get_gfm: bool, 是否聚合全局 GFM
        """
        # 检测是否使用 RQ
        is_rq = hasattr(local_codebooks[0], 'num_levels')
        
        if not is_rq:
            # 如果是 VQ，回退到原始聚合方法
            print("[Server] Using VQ mode, falling back to original aggregation")
            self._execute_vq_aggregation(local_message_dict, local_codebooks, get_gfm)
            return
        
        num_clients = len(local_codebooks)
        
        # 获取 RQ 结构信息
        if hasattr(local_codebooks[0], 'levels'):
            num_levels = len(local_codebooks[0].levels)
            num_heads = local_codebooks[0].levels[0].embed.data.shape[0]
            tokens_per_client = local_codebooks[0].levels[0].embed.data.shape[1]
        else:
            num_levels = len(local_codebooks[0].codebooks)
            num_heads = local_codebooks[0].codebooks[0].embed.data.shape[0]
            tokens_per_client = local_codebooks[0].codebooks[0].embed.data.shape[1]
        
        print(f"[HOT-RQ] Round {self.round_id}: {num_clients} clients, "
              f"{num_heads} heads, {tokens_per_client} tokens, {num_levels} levels")

        # Phase 1: Hierarchical Transport-Guided Token Update
        print("[HOT-RQ] Phase 1: Computing hierarchical transport chains...")
        
        all_qualities = self.transport_guided_token_update(local_codebooks, num_clients)
        
        print("[HOT-RQ] Transport quality matrix:")
        for i in range(min(num_clients, 5)):
            row = [f"{all_qualities.get((i, j), 0.0):.3f}" for j in range(min(num_clients, 5))]
            print(f"  Client {i}: [{', '.join(row)}]")
        if num_clients > 5:
            print(f"  ... ({num_clients - 5} more clients)")

        # Phase 2: Transport Quality-Based Model Aggregation
        print("[HOT-RQ] Phase 2: Aggregating personalized models...")
        
        affinity = self.compute_client_affinity_from_transport(all_qualities, num_clients)
        
        self.personalized_glb_model_list = []
        
        for target_client in range(num_clients):
            agg_weights = F.softmax(
                affinity[target_client] * self.transport_quality_temperature, 
                dim=0
            )
            
            with torch.no_grad():
                first_update = True
                for it, client_id in enumerate(local_message_dict):
                    weight = agg_weights[it]
                    local_named_weights = dict(local_message_dict[client_id]['weight'])
                    
                    for name, global_param in self.global_model.named_parameters():
                        if self._is_codebook_param(name):
                            continue
                        
                        local_param = local_named_weights[name]
                        if first_update:
                            global_param.data.copy_(weight * local_param.data)
                        else:
                            global_param.data += weight * local_param.data
                    
                    first_update = False
                
                self.personalized_glb_model_list.append(
                    copy.deepcopy(self.get_global_message())
                )
        
        print(f"[HOT-RQ] Generated {num_clients} personalized models")

        # Phase 3: Global GFM (可选)
        if get_gfm:
            self._aggregate_global_gfm(local_message_dict, affinity, num_clients)
        
        self.round_id += 1

    def _execute_vq_aggregation(self, local_message_dict, local_codebooks, get_gfm):
        """VQ 模式的聚合（回退方案）"""
        # 这里可以实现原始的 VQ 聚合逻辑
        # 或者简单地进行 FedAvg
        num_clients = len(local_codebooks)
        
        print("[Server] Using simple FedAvg for VQ mode")
        
        # Simple FedAvg
        self.personalized_glb_model_list = []
        
        for target_client in range(num_clients):
            with torch.no_grad():
                for it, client_id in enumerate(local_message_dict):
                    weight = 1.0 / num_clients
                    local_named_weights = dict(local_message_dict[client_id]['weight'])
                    
                    for name, global_param in self.global_model.named_parameters():
                        if self._is_codebook_param(name):
                            continue
                        
                        local_param = local_named_weights[name]
                        if it == 0:
                            global_param.data.copy_(weight * local_param.data)
                        else:
                            global_param.data += weight * local_param.data
                
                self.personalized_glb_model_list.append(
                    copy.deepcopy(self.get_global_message())
                )

    def _aggregate_global_gfm(self, local_message_dict, affinity, num_clients):
        """聚合全局 GFM"""
        diversity = torch.zeros(num_clients, device=self.device)
        
        for i in range(num_clients):
            qualities = affinity[i].clone()
            qualities[i] = 0
            diversity[i] = qualities.var()
        
        avg_affinity = affinity.mean(dim=1)
        combined_score = avg_affinity + 0.5 * diversity
        
        global_weights = F.softmax(combined_score * self.transport_quality_temperature, dim=0)
        
        print(f"[HOT-RQ] Global GFM weights: {global_weights.cpu().numpy()[:5]}...")
        
        with torch.no_grad():
            first_update = True
            for it, client_id in enumerate(local_message_dict):
                weight = global_weights[it]
                local_named_weights = dict(local_message_dict[client_id]['weight'])
                
                for name, global_param in self.global_model.named_parameters():
                    local_param = local_named_weights[name]
                    if first_update:
                        global_param.data.copy_(weight * local_param.data)
                    else:
                        global_param.data += weight * local_param.data
                
                first_update = False

    # ============================================================
    # 辅助函数
    # ============================================================
    
    def _get_level_weights(self, num_levels):
        """层级权重：早期层权重更高"""
        decay = 0.5
        raw_weights = [decay ** i for i in range(num_levels)]
        total = sum(raw_weights)
        return [w / total for w in raw_weights]

    def _is_codebook_param(self, name):
        """判断是否是 codebook 参数"""
        codebook_patterns = [
            'vq._codebook.embed',
            'vq._codebook.codebooks',
            'vq._codebook.cluster_size',
            'vq._codebook.embed_avg',
        ]
        return any(pattern in name for pattern in codebook_patterns)

    def get_global_message(self):
        global_message = list(self.global_model.named_parameters())
        return global_message