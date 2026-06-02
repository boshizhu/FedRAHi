# finetune_fedbook.py
# Fine-tuning with Multi-run Support and Real-time Saving
# 支持 VQ/RQ 切换、多轮实验、实时保存

import torch
import torch.nn as nn
import torch.nn.functional as F
import os.path as osp
import argparse
from utils.basic_utils import *
from flcore.ours.server import Server
from flcore.ours.client import Client
import yaml
from utils.partition_utils import graph_set_partition, single_graph_partition
import copy
import sys
import numpy as np
import time
from datetime import datetime
from collections import defaultdict

AUTO_SAVE_CONFIG = {
    "summary_file": "logs/results_summary_rq.log"
}

os.makedirs(osp.dirname(AUTO_SAVE_CONFIG["summary_file"]), exist_ok=True)


def save_intermediate_result(summary_file, dataset_name, results_list, args, start_time_str):
    """保存中间结果到文件"""
    mean_val = np.mean(results_list)
    std_val = np.std(results_list)
    
    with open(summary_file, 'a') as f:
        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ")
        f.write(f"{dataset_name}: {mean_val:.2f}±{std_val:.2f} ")
        f.write(f"(轮次: {len(results_list)}, 详情: {[f'{r:.2f}' for r in results_list]})\n")
    
    print(f"[已保存] {dataset_name}: {mean_val:.2f}±{std_val:.2f}")


def run_single_experiment(args, device, seed, run_idx, all_runs_results, summary_file, start_time_str, num_runs):
    """运行单次实验,每个数据集完成后立即保存结果"""
    seed_everything(seed)
    
    # ==================== Load Datasets ====================
    num_clients_each_dataset, dataset_list = load_pretrain_mydataset_ofa(args, mode="finetune")

    local_data_list = []
    
    for it, glb_data in enumerate(dataset_list):
        dataset_name = glb_data.name.lower()
        print(f"  Loading partition for {dataset_name}...")
        
        if dataset_name in ["cora", "pubmed", "wikics", "arxiv"]:
            local_data_list += single_graph_partition(
                glb_data, 
                num_partitions=num_clients_each_dataset[it], 
                task="node_cls", 
                root=args.partition_root
            )
        elif dataset_name in ["fb15k237", "wn18rr"]:
            local_data_list += single_graph_partition(
                glb_data, 
                num_partitions=num_clients_each_dataset[it], 
                task="link_pre", 
                root=args.partition_root
            )
        elif dataset_name in ["chemhiv", "chempcba", "chemblpre"]:
            # 判断是否需要对该数据集进行采样
            if args.sample_ratio < 1.0 and dataset_name in [s.lower() for s in args.sample_datasets]:
                print(f"    ⚠ Applying uniform sampling with ratio {args.sample_ratio}")
                local_data_list += graph_set_partition(
                    glb_data, 
                    num_partitions=num_clients_each_dataset[it], 
                    root=args.partition_root, 
                    mode="finetune",
                    sample_ratio=args.sample_ratio,
                    seed=seed
                )
            else:
                local_data_list += graph_set_partition(
                    glb_data, 
                    num_partitions=num_clients_each_dataset[it], 
                    root=args.partition_root, 
                    mode="finetune"
                )
    
    # free memory for global datasets
    del dataset_list

    # ==================== Load Finetuning Params ====================
    with open('/home/zhuxiangkai/FedBook_yuan/archive/config/finetune.yaml', 'r') as file:
        params = yaml.safe_load(file)
    
    params_list = []    
    for idx, data_tag in enumerate(local_data_list):
        if data_tag.name in ["Cora", "Pubmed", "arxiv", "wikics"]:
            client_params = params["node"][data_tag.name.lower()]
        elif data_tag.name in ["FB15K237", "WN18RR"]:
            client_params = params["link"][data_tag.name.upper()]
        else:
            client_params = params["graph"][data_tag.name]
        params_list.append(client_params)
                
    # ==================== Initialize Clients ====================
    num_clients = sum(num_clients_each_dataset)
    clients = []
    for client_id in range(num_clients):
        client = Client(
            args, 
            client_id, 
            local_data_list[client_id], 
            device, 
            params_list[client_id], 
            mode="finetune"
        )
        clients.append(client)
    
    server = Server(args, device)
    
    # ==================== Load Pretrained Model ====================
   # finetune_fedbook.py
# 找到第 169-182 行左右，修改为：

    with open(args.data_config, 'r', encoding='utf-8') as file:
        dataset_config_pretrain = json.load(file)
        num_clients_each_dataset_pretrain = dataset_config_pretrain["pretrain_num_clients"]
        dataset_name_list_pretrain = dataset_config_pretrain["datasets"]
        
        # 如果使用了采样,在模型加载路径中添加采样标识
        sample_suffix = f"_sampled_{args.sample_ratio}" if args.sample_ratio < 1.0 else ""
        # ⚠️ 删除量化类型标识，因为 pretrain 保存时没有添加
        # quantize_suffix = f"_{args.quantize_type}"
        # if args.quantize_type == "rq":
        #     quantize_suffix += f"_L{args.num_rq_levels}"
        
        model_path = osp.join(
            osp.dirname(__file__), 
            'ckpts', 
            'your path', 
            "_".join([f"{dataset.lower()}_{num_clients_each_dataset_pretrain[i]}" 
                    for i, dataset in enumerate(dataset_name_list_pretrain)]) + sample_suffix  # 只保留 sample_suffix
        )
    
    # 根据 quantize_type 确定量化器名称
    quantizer_name = "RQ" if args.quantize_type == "rq" else "VQ"
    
    if run_idx == 0:  # 只在第一轮显示详细加载信息
        print(f"\n{'=' * 60}")
        print(f"Loading pretrained model from: {model_path}")
        print(f"Quantization type: {quantizer_name}")
        if args.quantize_type == "rq":
            print(f"  - RQ Levels: {args.num_rq_levels}")
            print(f"  - Residual Scale: {args.residual_scale}")
        print(f"{'=' * 60}\n")
    
    for client_id in range(num_clients):
        encoder_path = os.path.join(model_path, f'server/encoder.pt')
        vq_path = os.path.join(model_path, f'server/vq.pt')
        
        clients[client_id].encoder.load_state_dict(torch.load(encoder_path, map_location=device))
        clients[client_id].vq.load_state_dict(torch.load(vq_path, map_location=device))
    
    if run_idx == 0:
        print(f"✓ All {num_clients} clients loaded successfully!\n")
    
    # ==================== Fine-tuning ====================
    result = {}
    
    for client_id in range(num_clients):
        # Apply k-shot sampling if needed
        clients[client_id].data_tag = get_k_shot(clients[client_id].data_tag, k=args.k_shot)
        
        name = clients[client_id].data_tag.name.lower()
        
        print(f"  [Seed {seed}] Fine-tuning Client {client_id} ({name})...", end=" ")
        client_start = time.time()
        
        clients[client_id].finetune()
        
        client_time = time.time() - client_start
        print(f"✓ ({client_time:.2f}s)")

        if name not in result:
            result[name] = {}
        for standard_id in range(1):
            if standard_id not in result[name]:
                result[name][standard_id] = []
            
            single_best = clients[client_id].logger.best[standard_id]
            num_samples = clients[client_id].data_tag.test_mask.nonzero().shape[0]
        
            result[name][standard_id].append((single_best, num_samples))
        
        # 每个 client 完成后,计算并保存当前数据集的中间结果
        if (client_id + 1) % 3 == 0:
            standard_dict = result[name]
            standard_result = []

            for values in standard_dict.values():
                result_test = sum([pair[0]['test'] * pair[1] for pair in values]) / sum([pair[1] for pair in values])
                standard_result.append(result_test)

            _line = f"  [Seed {seed}] {name}: {np.mean(standard_result):.2f}±{np.std(standard_result):.2f}"
            print(_line)
            
            # 计算当前数据集的结果并立即保存
            result_test = sum([pair[0]['test'] * pair[1] for pair in standard_dict[0]]) / sum([pair[1] for pair in standard_dict[0]])
            all_runs_results[name].append(result_test)
            
            # 保存中间结果
            save_intermediate_result(summary_file, name, all_runs_results[name], args, start_time_str)
    
    # 计算每个数据集的加权平均结果
    dataset_results = {}
    for name, standard_dict in result.items():
        for values in standard_dict.values():
            if len(values) > 0:
                result_test = sum([pair[0]['test'] * pair[1] for pair in values]) / sum([pair[1] for pair in values])
                dataset_results[name] = result_test
    
    return dataset_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--data_config", type=str, 
                        default='/home/zhuxiangkai/FedOT/archive/config/pretrain_config.json')
    parser.add_argument("--partition_root", type=str, default="your root")
    parser.add_argument("--k_shot", type=int, default=-1)
    parser.add_argument("--num_runs", type=int, default=3, help="Number of experiment runs")
    
    # ==================== Sampling ====================
    parser.add_argument("--sample_ratio", type=float, default=0.1,
                        help="Sampling ratio for large graph datasets (e.g., 0.1 for 1/10). Set to 1.0 for no sampling.")
    parser.add_argument("--sample_datasets", type=str, nargs='+', default=[],
                        help="List of dataset names to apply sampling (e.g., chempcba chemblpre)")
    # ==================================================
    
    # ==================== VQ/RQ Switch (与 pretrain 保持一致) ====================
    parser.add_argument("--quantize_type", type=str, default="rq", choices=["vq", "rq"],
                        help="Quantization type: 'vq' for VectorQuantize, 'rq' for ResidualQuantize")
    parser.add_argument("--num_rq_levels", type=int, default=4, 
                        help="Number of levels for Residual Quantization (only used when quantize_type='rq')")
    parser.add_argument("--residual_scale", type=float, default=1.0,
                        help="Scale factor for residual in RQ (only used when quantize_type='rq')")
    parser.add_argument("--codebook_size", type=int, default=128,
                        help="Codebook size for each quantization level")
    parser.add_argument("--num_heads", type=int, default=4,
                        help="Number of heads for multi-head quantization")
    # ============================================================================

    args = parser.parse_args()
    
    device = torch.device(f"cuda:{args.gpu_id}")
    torch.cuda.set_device(args.gpu_id)

    summary_file = AUTO_SAVE_CONFIG["summary_file"]
    
    # 记录开始时间
    start_time = datetime.now()
    start_time_str = start_time.strftime("%Y-%m-%d %H:%M:%S")
    
    print(f"\n{'=' * 70}")
    print(f"微调实验开始时间: {start_time_str}")
    print(f"{'=' * 70}")
    print(f"配置信息:")
    print(f"  - 运行轮数: {args.num_runs}")
    print(f"  - 初始种子: {args.seed} (范围: {args.seed} ~ {args.seed + args.num_runs - 1})")
    print(f"  - K-shot: {args.k_shot}")
    print(f"  - Quantize Type: {args.quantize_type.upper()}")
    if args.quantize_type == "rq":
        print(f"  - RQ Levels: {args.num_rq_levels}")
        print(f"  - Residual Scale: {args.residual_scale}")
        print(f"  - Codebook Size: {args.codebook_size}")
        print(f"  - Num Heads: {args.num_heads}")
    print(f"  - 采样比例: {args.sample_ratio}")
    print(f"  - 采样数据集: {args.sample_datasets}")
    print(f"{'=' * 70}\n")

    # 写入实验开始信息到文件
    with open(summary_file, 'a') as f:
        f.write(f"\n{'=' * 70}\n")
        f.write(f"实验开始时间: {start_time_str}\n")
        f.write(f"配置信息:\n")
        f.write(f"  - 运行轮数: {args.num_runs}\n")
        f.write(f"  - 种子范围: {args.seed} ~ {args.seed + args.num_runs - 1}\n")
        f.write(f"  - K-shot: {args.k_shot}\n")
        f.write(f"  - Quantize Type: {args.quantize_type.upper()}\n")
        if args.quantize_type == "rq":
            f.write(f"  - RQ Levels: {args.num_rq_levels}\n")
            f.write(f"  - Residual Scale: {args.residual_scale}\n")
            f.write(f"  - Codebook Size: {args.codebook_size}\n")
            f.write(f"  - Num Heads: {args.num_heads}\n")
        f.write(f"  - 采样比例: {args.sample_ratio}\n")
        f.write(f"  - 采样数据集: {args.sample_datasets}\n")
        f.write(f"{'=' * 70}\n")
        f.write(f"实时保存结果:\n")
        f.write(f"{'-' * 50}\n")

    # 存储所有轮次的结果
    all_runs_results = defaultdict(list)  # {dataset_name: [run1_result, run2_result, ...]}
    
    # 跑多轮实验
    for run_idx in range(args.num_runs):
        current_seed = args.seed + run_idx
        print(f"\n{'#' * 70}")
        print(f"# Run {run_idx + 1}/{args.num_runs}, Seed: {current_seed}")
        print(f"{'#' * 70}\n")
        
        # 运行单次实验(结果会在函数内部实时保存)
        run_results = run_single_experiment(
            args, device, current_seed, run_idx, 
            all_runs_results, summary_file, start_time_str, args.num_runs
        )
        
        print(f"\n[Run {run_idx + 1}] 完成,种子: {current_seed}")

    # 记录结束时间
    end_time = datetime.now()
    end_time_str = end_time.strftime("%Y-%m-%d %H:%M:%S")
    duration = end_time - start_time
    duration_str = str(duration).split('.')[0]  # 去掉微秒

    # 计算最终汇总结果
    print(f"\n{'=' * 70}")
    print(f"所有轮次完成！汇总结果:")
    print(f"{'=' * 70}")
    
    final_results = {}
    for dataset_name, results_list in all_runs_results.items():
        mean_val = np.mean(results_list)
        std_val = np.std(results_list)
        final_results[dataset_name] = (mean_val, std_val, results_list)
        print(f"{dataset_name}: {mean_val:.2f}±{std_val:.2f}  (各轮: {[f'{r:.2f}' for r in results_list]})")

    print(f"\n实验结束时间: {end_time_str}")
    print(f"总耗时: {duration_str}")
    print(f"{'=' * 70}")

    # 保存最终汇总结果到文件
    with open(summary_file, 'a') as f:
        f.write(f"{'-' * 50}\n")
        f.write(f"{'=' * 70}\n")
        f.write(f"实验结束时间: {end_time_str}\n")
        f.write(f"总耗时: {duration_str}\n")
        f.write(f"{'=' * 70}\n")
        f.write(f"最终汇总结果 (均值±标准差):\n")
        f.write(f"{'-' * 50}\n")
        
        for dataset_name, (mean_val, std_val, results_list) in final_results.items():
            f.write(f"{dataset_name}: {mean_val:.2f}±{std_val:.2f}\n")
            f.write(f"    各轮详情: {[f'{r:.2f}' for r in results_list]}\n")
        
        f.write(f"{'-' * 50}\n")
        f.write(f"{'=' * 70}\n\n")

    print(f"\n✓ 最终结果已保存到: {summary_file}")