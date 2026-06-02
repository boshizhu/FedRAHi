# pretrain_fedbook.py
# Residual Quantization with Multi-level OT Aggregation

import torch
import os.path as osp
import argparse
from flcore.ours.server import Server
from flcore.ours.client import Client
from utils.basic_utils import *
from utils.basic_utils import check_path, index_to_mask
from utils.partition_utils import graph_set_partition, single_graph_partition
import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--data_config", type=str, default='/home/zhuxiangkai/FedOT/archive/config/pretrain_config.json')
    parser.add_argument("--partition_root", type=str, default="your root")
    
    # ==================== Sampling ====================
    parser.add_argument("--sample_ratio", type=float, default=0.1,
                        help="Sampling ratio for large graph datasets (e.g., 0.1 for 1/10). Set to 1.0 for no sampling.")
    parser.add_argument("--sample_datasets", type=str, nargs='+', default=["chempcba"],
                        help="List of dataset names to apply sampling (e.g., chempcba chemblpre)")
    # ==================================================
    
    # ==================== VQ/RQ Switch ====================
    parser.add_argument("--quantize_type", type=str, default="rq", choices=["vq", "rq"],
                        help="Quantization type: 'vq' for VectorQuantize, 'rq' for ResidualQuantize")
    parser.add_argument("--num_rq_levels", type=int, default=4,
                        help="Number of levels for Residual Quantization (only used when quantize_type='rq')")
    parser.add_argument("--residual_scale", type=float, default=1.0,
                        help="Scale factor for residual in RQ (only used when quantize_type='rq')")
    # ======================================================
    
    R1 = 20
    R2 = 20

    args = parser.parse_args()
    
    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}")
    torch.cuda.set_device(args.gpu_id)
    
    # load global dataset
    num_clients_each_dataset, dataset_list = load_pretrain_mydataset_ofa(args)
    
    local_data_list = []
    
    for it, glb_data in enumerate(dataset_list):
        print(f"loading partition for {glb_data.name.lower()}...")
        if glb_data.name.lower() in ["cora","pubmed","wikics","arxiv"]:
            local_data_list += single_graph_partition(glb_data, num_partitions=num_clients_each_dataset[it], task="node_cls", root=args.partition_root)
        elif glb_data.name.lower() in ["wn18rr", "fb15k237"]:
            local_data_list += single_graph_partition(glb_data, num_partitions=num_clients_each_dataset[it], task="link_pre", root=args.partition_root)
        elif glb_data.name.lower() in ["chemhiv","chempcba", "chemblpre"]:
            # 判断是否需要对该数据集进行采样
            if args.sample_ratio < 1.0 and glb_data.name.lower() in [s.lower() for s in args.sample_datasets]:
                print(f"Applying uniform sampling with ratio {args.sample_ratio} to {glb_data.name.lower()}")
                local_data_list += graph_set_partition(
                    glb_data, 
                    num_partitions=num_clients_each_dataset[it], 
                    root=args.partition_root, 
                    mode="pretrain",
                    sample_ratio=args.sample_ratio,
                    seed=args.seed
                )
            else:
                local_data_list += graph_set_partition(glb_data, num_partitions=num_clients_each_dataset[it], root=args.partition_root, mode="pretrain")
         
    # free memory for global datasets
    dataset_name_list = [i.name.lower() for i in dataset_list]
    del dataset_list
    
    num_clients = sum(num_clients_each_dataset)
    clients = []
    for client_id in range(num_clients):
        client = Client(args, client_id, local_data_list[client_id], device)
        clients.append(client)
        
    server = Server(args, device)
    
    # pre-training
    local_messages = {}

    for round_id in range(R1+R2):
        # Collect codebooks from all clients
        # For RQ: collect the full ResidualCodebook (contains all levels)
        # For VQ: collect the single CosineSimCodebook
        local_codebooks = []

        for client in clients:

            if round_id == 0:
                client.set_pretrain_model(server.get_global_message())
            else:
                client.set_pretrain_model(server.personalized_glb_model_list[client.client_id])

            # Get full codebook (supports multi-level for RQ)
            local_codebooks.append(client.vq._codebook)

        for client_id in range(num_clients):
            print(f"Round {round_id}, Client {client_id}")
            clients[client_id].pretrain()
            local_messages[f"client_{client_id}"] = clients[client_id].get_pretrain_model()

        # server execute with quantize_type info
        if round_id <= R1:
            server.execute(local_messages, local_codebooks, get_gfm=True)
        else:
            server.execute(local_messages, local_codebooks, get_gfm=False)
    
    # save models
    # 如果使用了采样,在模型保存路径中标注
    sample_suffix = f"_sampled_{args.sample_ratio}" if args.sample_ratio < 1.0 else ""
    model_path = osp.join(osp.dirname(__file__), 'ckpts', 'your path', "_".join([f"{dataset_name}_{num_clients_each_dataset[i]}" for i, dataset_name in enumerate(dataset_name_list)]) + sample_suffix)
    
    for client_id in range(num_clients):
        client_save_path = osp.join(model_path, f"client_{client_id}")
        check_path(client_save_path)
        clients[client_id].pretrain_model.save_encoder(osp.join(client_save_path, f"encoder.pt"))
        clients[client_id].pretrain_model.save_vq(osp.join(client_save_path, f"vq.pt"))
        print("Client Save the model")
        
    server_save_path = osp.join(model_path, "server")
    check_path(server_save_path)
    server.global_model.save_encoder(osp.join(server_save_path, f"encoder.pt"))
    server.global_model.save_vq(osp.join(server_save_path, f"vq.pt"))
    print("Server Save the model")