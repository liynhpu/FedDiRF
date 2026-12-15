#!/usr/bin/env python3
import sys

import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import numpy as np
from data.pacs_dataset import *
from torchvision import transforms
import torch


def test_vlcs_preprocess():
    # 测试参数
    task_name = "T4-S1-0"  # 使用一个示例任务名称
    dataroot = "/path/to/FedDiRF/dataset/VLCS_Data"

    # 检查数据路径是否存在
    task_path = os.path.join(dataroot, task_name)
    if not os.path.exists(task_path):
        print(f"错误：任务路径 {task_path} 不存在！")
        print("请先运行VLCS预处理代码生成数据。")
        return False

    # 检查各个客户端的数据文件是否存在
    for client_id in range(4):  # 0, 1, 2, 3 (3个源客户端+1个目标客户端)
        client_path = os.path.join(task_path, str(client_id))
        if not os.path.exists(client_path):
            print(f"错误：客户端路径 {client_path} 不存在！")
            return False

        # 检查必要的文件
        required_files = [
            "data_features_train.npy",
            "data_labels_train.npy",
            "data_domains_train.npy",
        ]

        for file_name in required_files:
            file_path = os.path.join(client_path, file_name)
            if not os.path.exists(file_path):
                print(f"错误：文件 {file_path} 不存在！")
                return False

    # 测试数据加载
    try:
        print("测试VLCS数据加载...")

        # 测试源客户端数据加载
        for client_id in range(3):  # 0, 1, 2 (源客户端)
            client_path = os.path.join(task_path, str(client_id))
            dataloader = get_raw_target(client_path, batch_size=16)
            print(f"客户端 {client_id} 数据加载成功，数据批次数量: {len(dataloader)}")

            # 获取一个批次的数据
            for batch_idx, (images, labels, domains) in enumerate(dataloader):
                print(
                    f"  批次 {batch_idx}: 图像形状 {images.shape}, 标签形状 {labels.shape}, 域标签形状 {domains.shape}"
                )
                print(f"  标签范围: {labels.min().item()} - {labels.max().item()}")
                print(f"  域标签: {domains.unique().tolist()}")
                break  # 只检查第一个批次

        # 测试目标客户端数据加载
        target_client_path = os.path.join(task_path, "3")
        target_dataloader = get_raw_target(target_client_path, batch_size=16)
        print(f"目标客户端数据加载成功，数据批次数量: {len(target_dataloader)}")

        # 获取一个批次的目标数据
        for batch_idx, (images, labels, domains) in enumerate(target_dataloader):
            print(
                f"  批次 {batch_idx}: 图像形状 {images.shape}, 标签形状 {labels.shape}, 域标签形状 {domains.shape}"
            )
            print(f"  标签范围: {labels.min().item()} - {labels.max().item()}")
            print(f"  域标签: {domains.unique().tolist()}")
            break  # 只检查第一个批次

        print("VLCS数据加载测试成功！")
        return True

    except Exception as e:
        print(f"错误：数据加载失败 - {str(e)}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("开始测试VLCS预处理代码...")
    success = test_vlcs_preprocess()
    if success:
        print("\n测试成功！VLCS预处理代码运行正常。")
    else:
        print("\n测试失败！请检查VLCS预处理代码。")
