#!/bin/bash

# VLCS数据集的FedAM运行脚本
# 域映射：0(Caltech101), 1(LabelMe), 2(SUN09), 3(VOC2007)
# T1: 0(Caltech101)目标域，源域1,2,3
# T2: 1(LabelMe)目标域，源域0,2,3
# T3: 2(SUN09)目标域，源域0,1,3
# T4: 3(VOC2007)目标域，源域0,1,2

for t in 1
do
    for i in 1 2 3 4
    do
        for j in 1 
        do
            task_name="T${t}-S${i}-${j}"
            echo "运行任务: $task_name"
            python ../algorithm_VLCS/FedAM-SA-VLCS.py --comm 20 --task $task_name --gpu 0 --batch_size 64 --num_classes 5 --dataroot /path/to/FedDiRF/dataset/VLCS --root_dir /path/to/FedDiRF/log/logFedAM-VLCS --lr 1e-3 --weight_decay 0.0 --nonlinear_classifier True
        done
    done
done

echo "VLCS FedAM 测试结束。"