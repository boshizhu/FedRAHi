# partition_utils.py

import copy
import torch
import numpy as np
from torch_geometric.utils import to_scipy_sparse_matrix, to_networkx
from torch_geometric.data import Data
import sys
from sklearn.cluster import KMeans
import pymetis as metis
import torch_geometric.utils
from tqdm import tqdm
import torch_geometric
import os


def extract_floats(s):
    """
    Extracts and converts three floats separated by hyphens from a string and ensures their sum is 1.
    """
    from decimal import Decimal
    parts = s.split('-')
    train = float(parts[0])
    val = float(parts[1])
    test = float(parts[2])
    assert Decimal(parts[0]) + Decimal(parts[1]) + Decimal(parts[2]) == Decimal(1)
    return train, val, test


def idx_to_mask_tensor(idx_list, length):
    """
    Converts a list of indices to a tensor mask of a specified length.
    """
    mask = torch.zeros(length)
    mask[idx_list] = 1
    return mask


def mask_tensor_to_idx(tensor):
    """
    Converts a tensor mask to a list of indices where the tensor is non-zero.
    """
    result = tensor.nonzero().squeeze().tolist()
    if type(result) is not list:
        result = [result]
    return result
    
    
def local_subgraph_train_val_test_split_node(local_subgraph, split, num_classes, shuffle=True):
    num_nodes = local_subgraph.x.shape[0]
    
    train_, val_, test_ = extract_floats(split)
    
    train_mask = idx_to_mask_tensor([], num_nodes)
    val_mask = idx_to_mask_tensor([], num_nodes)
    test_mask = idx_to_mask_tensor([], num_nodes)
    
    for class_i in range(num_classes):
        class_i_node_mask = local_subgraph.y == class_i
        num_class_i_nodes = class_i_node_mask.sum()
        
        class_i_node_list = mask_tensor_to_idx(class_i_node_mask)
        if shuffle:
            np.random.shuffle(class_i_node_list)
        train_mask += idx_to_mask_tensor(class_i_node_list[:int(train_ * num_class_i_nodes)], num_nodes)
        val_mask += idx_to_mask_tensor(class_i_node_list[int(train_ * num_class_i_nodes) : int((train_+val_) * num_class_i_nodes)], num_nodes)
        test_mask += idx_to_mask_tensor(class_i_node_list[int((train_+val_) * num_class_i_nodes): min(num_class_i_nodes, int((train_+val_+test_) * num_class_i_nodes))], num_nodes)
    
    train_mask = train_mask.bool()
    val_mask = val_mask.bool()
    test_mask = test_mask.bool()
    return train_mask, val_mask, test_mask


def local_subgraph_train_val_test_split_link(local_subgraph, split, num_classes, shuffle=True):
    num_edges = local_subgraph.edge_index.shape[1]
    
    train_, val_, test_ = extract_floats(split)
    
    train_mask = idx_to_mask_tensor([], num_edges)
    val_mask = idx_to_mask_tensor([], num_edges)
    test_mask = idx_to_mask_tensor([], num_edges)
    
    for class_i in range(num_classes):
        class_i_edge_mask = local_subgraph.y == class_i
        num_class_i_edges = class_i_edge_mask.sum()
        
        class_i_node_list = mask_tensor_to_idx(class_i_edge_mask)
        if shuffle:
            np.random.shuffle(class_i_node_list)
        train_mask += idx_to_mask_tensor(class_i_node_list[:int(train_ * num_class_i_edges)], num_edges)
        val_mask += idx_to_mask_tensor(class_i_node_list[int(train_ * num_class_i_edges) : int((train_+val_) * num_class_i_edges)], num_edges)
        test_mask += idx_to_mask_tensor(class_i_node_list[int((train_+val_) * num_class_i_edges): min(num_class_i_edges, int((train_+val_+test_) * num_class_i_edges))], num_edges)
    
    train_mask = train_mask.bool()
    val_mask = val_mask.bool()
    test_mask = test_mask.bool()
    return train_mask, val_mask, test_mask


def get_subgraph_pyg_data_node(global_dataset, node_list):
    """
    e.g., Cora: Data(x=[2708], edge_index=[2, 10556], node_text_feat=[2708, 768], edge_text_feat=[1, 768], xe=[10556])
    """
    num_classes = torch.unique(global_dataset.y).shape[0]
    global_edge_index = global_dataset.edge_index
    node_id_set = set(node_list)
    global_id_to_local_id = {}
    local_id_to_global_id = {}
    local_edge_list = []
    global_edge_map = []
    
    for local_id, global_id in enumerate(node_list):
        global_id_to_local_id[global_id] = local_id
        local_id_to_global_id[local_id] = global_id
        
    for edge_id in tqdm(range(global_edge_index.shape[1]), desc="Processing Edge Mapping"):
        src = global_edge_index[0, edge_id].item()
        tgt = global_edge_index[1, edge_id].item()
        if src in node_id_set and tgt in node_id_set:
            local_id_src = global_id_to_local_id[src]
            local_id_tgt = global_id_to_local_id[tgt]
            local_edge_list.append((local_id_src, local_id_tgt))
            global_edge_map.append(edge_id)
            
    local_edge_index = torch.tensor(local_edge_list).T
    
    local_subgraph = Data(x=global_dataset.x[node_list], edge_index=local_edge_index, y=global_dataset.y[node_list])
    
    local_subgraph.global_map = local_id_to_global_id
    local_subgraph.xe = torch.vstack([global_dataset.data.xe[i] for i in global_edge_map]).squeeze()
        
    local_subgraph.node_text_feat = global_dataset.data.node_text_feat
    local_subgraph.node_text = global_dataset.node_text
    local_subgraph.edge_text_feat = global_dataset.data.edge_text_feat
    local_subgraph.edge_text = global_dataset.edge_text
    
    local_subgraph.name = global_dataset.name
    local_subgraph.weight = global_dataset.weight

    local_subgraph.num_global_classes = num_classes
    local_subgraph.task = global_dataset.task
    local_subgraph.num_tasks = global_dataset.num_tasks
    
    if local_subgraph.name.lower() in ["cora"]:
        local_subgraph.train_mask, local_subgraph.val_mask, local_subgraph.test_mask = local_subgraph_train_val_test_split_node(local_subgraph, "0.2-0.4-0.4", num_classes=num_classes)
    elif local_subgraph.name.lower() in ["pubmed"]:
        local_subgraph.train_mask, local_subgraph.val_mask, local_subgraph.test_mask = local_subgraph_train_val_test_split_node(local_subgraph, "0.6-0.2-0.2", num_classes=num_classes)
    elif local_subgraph.name.lower() in ["wikics"]:
        local_subgraph.train_mask, local_subgraph.val_mask, local_subgraph.test_mask = local_subgraph_train_val_test_split_node(local_subgraph, "0.8-0.1-0.1", num_classes=num_classes)
    elif local_subgraph.name.lower() in ["arxiv"]:
        local_subgraph.train_mask, local_subgraph.val_mask, local_subgraph.test_mask = local_subgraph_train_val_test_split_node(local_subgraph, "0.8-0.1-0.1", num_classes=num_classes)

    return local_subgraph


def get_subgraph_pyg_data_link(global_dataset, node_list):
    """
    e.g., WN18RR
    Data(x=[40943], edge_index=[2, 93003], node_text_feat=[40943, 768], edge_text_feat=[1, 768], xe=[93003])
    """
    num_classes = torch.unique(global_dataset.y).shape[0]
    global_edge_index = global_dataset.edge_index
    node_id_set = set(node_list)
    global_id_to_local_id = {}
    local_id_to_global_id = {}
    local_edge_list = []
    global_edge_map = []
    
    for local_id, global_id in enumerate(node_list):
        global_id_to_local_id[global_id] = local_id
        local_id_to_global_id[local_id] = global_id
        
    for edge_id in tqdm(range(global_edge_index.shape[1]), desc="Processing Edge Mapping"):
        src = global_edge_index[0, edge_id].item()
        tgt = global_edge_index[1, edge_id].item()
        if src in node_id_set and tgt in node_id_set:
            local_id_src = global_id_to_local_id[src]
            local_id_tgt = global_id_to_local_id[tgt]
            local_edge_list.append((local_id_src, local_id_tgt))
            global_edge_map.append(edge_id)
            
    local_edge_index = torch.tensor(local_edge_list).T
    
    local_subgraph = Data(x=global_dataset.x[node_list], edge_index=local_edge_index, y=torch.vstack([global_dataset.y[edge_id] for edge_id in global_edge_map]).squeeze())
    local_subgraph.global_map = local_id_to_global_id
    local_subgraph.xe = torch.vstack([global_dataset.data.xe[i] for i in global_edge_map]).squeeze()
    
    local_subgraph.node_text_feat = global_dataset.data.node_text_feat
    local_subgraph.node_text = global_dataset.node_text
    local_subgraph.edge_text_feat = global_dataset.data.edge_text_feat
    local_subgraph.edge_text = global_dataset.edge_text
    
    local_subgraph.name = global_dataset.name
    local_subgraph.weight = global_dataset.weight
    local_subgraph.num_global_classes = num_classes
    local_subgraph.task = global_dataset.task
    local_subgraph.num_tasks = global_dataset.num_tasks
    
    if local_subgraph.name.lower() in ["wn18rr", "fb15k237"]:
        local_subgraph.train_mask, local_subgraph.val_mask, local_subgraph.test_mask = local_subgraph_train_val_test_split_link(local_subgraph, "0.8-0.1-0.1", num_classes=num_classes)

    return local_subgraph


def single_graph_partition(data_tag, num_partitions, task="node_cls", root=None):
    dataset_dir = os.path.join(root, f"{data_tag.name.lower()}", f"tot_clients_{num_partitions}")
    os.makedirs(dataset_dir, exist_ok=True)
    filename_list = [os.path.join(dataset_dir, f"client_{i}.pt") for i in range(num_partitions)]
    
    all_partition_found = True
    for filename in filename_list:
        if not os.path.exists(filename):
            all_partition_found = False
            break
        
    local_data = []
    
    if not all_partition_found:
        print("Conducting subgraph-fl metis simulation...")
        graph_nx = to_networkx(data_tag[0], to_undirected=True)
        n_cuts, membership = metis.part_graph(num_partitions, graph_nx)
        
        client_indices = [None] * num_partitions
        for client_id in range(num_partitions):
            client_indices[client_id] = np.where(np.array(membership) == client_id)[0].tolist()
            
        for client_id, filename in enumerate(filename_list):
            if task == "node_cls":
                local_subgraph = get_subgraph_pyg_data_node(data_tag, client_indices[client_id])
            elif task == "link_pre":
                local_subgraph = get_subgraph_pyg_data_link(data_tag, client_indices[client_id])

            torch.save(local_subgraph, filename)
        
    # use cache    
    for filename in filename_list:
        local_data.append(torch.load(filename))
        
    return local_data


def merge_raw(raw):
    merge_x = torch.hstack([i.x for i in raw])
    merge_y = torch.hstack([i.y for i in raw])
    merge_xe = torch.hstack([i.xe for i in raw])
    node_graph_id_map = []
    edge_graph_id_map = []
    
    ptr = 0
    edge_index_list = []
    pretrain_edge_index_list = []
    
    for id, i in enumerate(raw):
        edge_index_list.append(i.edge_index + ptr)
        pretrain_edge_index_list.append(i.pretrain_edge_index + ptr)
        ptr += i.x.shape[0]
        node_graph_id_map += [id] * i.x.shape[0]
        edge_graph_id_map += [id] * i.edge_index.shape[1]
        
    merge_edge_index = torch.hstack(edge_index_list)
    merge_pretrain_edge_index = torch.hstack(pretrain_edge_index_list)
    
    data = Data(x=merge_x, y=merge_y, edge_index=merge_edge_index)
    data.name = raw.name
    data.num_tasks = raw.num_tasks
    data.xe = merge_xe
    data.pretrain_edge_index = merge_pretrain_edge_index
    data.node_graph_id_map = torch.tensor(node_graph_id_map)
    data.edge_graph_id_map = torch.tensor(edge_graph_id_map)
    data.node_text_feat = raw.data.node_embs
    data.edge_text_feat = raw.data.edge_embs
    
    return data


def uniform_sample_indices(total_size, sample_ratio, seed=None):
    """
    对数据集进行均匀采样，返回采样后的索引列表
    
    Args:
        total_size: 数据集总大小
        sample_ratio: 采样比例 (0, 1]
        seed: 随机种子，保证可复现性
    
    Returns:
        sampled_indices: 采样后的索引列表（已排序，保证均匀分布）
    """
    if seed is not None:
        np.random.seed(seed)
    
    num_samples = max(1, int(total_size * sample_ratio))
    
    # 均匀采样：使用等间隔采样 + 随机偏移，确保均匀覆盖整个数据集
    # 方法1：等间隔采样（完全均匀）
    step = total_size / num_samples
    sampled_indices = [int(i * step) for i in range(num_samples)]
    
    # 方法2（可选）：随机均匀采样
    # sampled_indices = sorted(np.random.choice(total_size, num_samples, replace=False).tolist())
    
    return sampled_indices


def graph_set_partition(data_tag, num_partitions, root=None, mode="pretrain", sample_ratio=None, seed=None):
    """
    对图数据集进行分区，支持均匀采样
    
    Args:
        data_tag: 数据集对象
        num_partitions: 分区数量（客户端数量）
        root: 保存路径
        mode: "pretrain" 或 "finetune"
        sample_ratio: 采样比例，None 或 1.0 表示不采样，0.1 表示采样 1/10
        seed: 随机种子
    """
    # 根据是否采样来确定缓存文件名
    sample_suffix = f"_sampled_{sample_ratio}" if sample_ratio is not None and sample_ratio < 1.0 else ""
    dataset_dir = os.path.join(root, f"{data_tag.name.lower()}{sample_suffix}", f"tot_clients_{num_partitions}")
    os.makedirs(dataset_dir, exist_ok=True)
    
    pt_filename_list = [os.path.join(dataset_dir, f"client_{i}_pt.pt") for i in range(num_partitions)]
    ft_filename_list = [os.path.join(dataset_dir, f"client_{i}_ft.pt") for i in range(num_partitions)]
    
    all_partition_found = True
    for filename in pt_filename_list:
        if not os.path.exists(filename):
            all_partition_found = False
            break
        
    for filename in ft_filename_list:
        if not os.path.exists(filename) and data_tag.name.lower() not in ["chemblpre"]:
            all_partition_found = False
            break
        
    local_data = []
    
    if not all_partition_found:
        num_tot_graphs = len(data_tag)
        
        # ==================== 均匀采样逻辑 ====================
        if sample_ratio is not None and sample_ratio < 1.0:
            print(f"[Uniform Sampling] Original dataset size: {num_tot_graphs}")
            sampled_indices = uniform_sample_indices(num_tot_graphs, sample_ratio, seed=seed)
            num_sampled = len(sampled_indices)
            print(f"[Uniform Sampling] Sampled dataset size: {num_sampled} (ratio: {sample_ratio})")
            
            # 使用采样后的索引
            use_indices = sampled_indices
            num_tot_graphs = num_sampled
        else:
            use_indices = list(range(num_tot_graphs))
        # ======================================================
        
        num_graphs_per_partition = int(num_tot_graphs / num_partitions)
        
        if data_tag.name.lower() in ["chemhiv", "chempcba"]:
            split = "0.8-0.1-0.1"
        elif data_tag.name.lower() in ["chemblpre"]:
            split = "1.0-0-0"
        
        train_, val_, test_ = extract_floats(split)
        
        for partition_i, pt_filename in enumerate(pt_filename_list):
            print(f"Processing {data_tag.name.lower()} client {partition_i}...")
            
            # 计算当前分区的索引范围
            start_idx = partition_i * num_graphs_per_partition
            end_idx = (partition_i + 1) * num_graphs_per_partition if partition_i != num_partitions - 1 else num_tot_graphs
            
            # 获取当前分区对应的原始数据索引
            partition_indices = use_indices[start_idx:end_idx]
            
            # 使用索引获取数据子集
            data = data_tag[partition_indices]
            
            # split
            num_graphs = len(partition_indices)
            graph_list = list(range(num_graphs))

            if seed is not None:
                np.random.seed(seed + partition_i)  # 每个分区使用不同的随机种子
            np.random.shuffle(graph_list)
            
            train_mask = idx_to_mask_tensor(graph_list[:int(train_ * num_graphs)], num_graphs).bool()
            val_mask = idx_to_mask_tensor(graph_list[int(train_ * num_graphs) : int((train_+val_) * num_graphs)], num_graphs).bool()
            test_mask = idx_to_mask_tensor(graph_list[int((train_+val_) * num_graphs): min(num_graphs, int((train_+val_+test_) * num_graphs))], num_graphs).bool()
            
            # save finetune file
            if data_tag.name.lower() not in ["chemblpre"]:
                data.name = data_tag.name.lower()
                data.weight = data_tag.weight
                data.node_embs = data_tag.node_embs
                data.node_text_feat = data_tag.node_embs
                data.edge_text_feat = data_tag.edge_embs
                data.class_node_text_feat = data_tag.class_node_text_feat
                data.train_mask = train_mask
                data.val_mask = val_mask
                data.test_mask = test_mask                
                data.node_text = data.texts[0]
                data.edge_text = data.texts[1]
                
                torch.save(data, ft_filename_list[partition_i])
            
            # save pretrain file
            pt_data = merge_raw(data)
            pt_data.train_mask = train_mask
            pt_data.val_mask = val_mask
            pt_data.test_mask = test_mask
            pt_data.node_text = data.texts[0]
            pt_data.edge_text = data.texts[1]
            torch.save(pt_data, pt_filename)

        print(f"[Partition Complete] Saved {num_partitions} partitions for {data_tag.name.lower()}")
        if sample_ratio is not None and sample_ratio < 1.0:
            print(f"[Sampling Info] Each partition contains ~{num_graphs_per_partition} graphs (sampled from original)")
        
    # use cache
    if mode == "pretrain":
        for filename in pt_filename_list:
            local_data.append(torch.load(filename))
    else:
        for filename in ft_filename_list:
            local_data.append(torch.load(filename))
            
    return local_data