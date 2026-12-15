#!/bin/bash

# VLCS数据集的FADMix运行脚本
# 域映射：0(Caltech101), 1(LabelMe), 2(SUN09), 3(VOC2007)
# T1: 0(Caltech101)作目标域，源域为1,2,3(LabelMe,SUN09,VOC2007)
# T2: 1(LabelMe)作目标域，源域为0,2,3(Caltech101,SUN09,VOC2007)
# T3: 2(SUN09)作目标域，源域为0,1,3(Caltech101,LabelMe,VOC2007)
# T4: 3(VOC2007)作目标域，源域为0,1,2(Caltech101,LabelMe,SUN09)


# nohup bash xxx.sh > output.log 2>&1 &
# 与FedIIR保持一致的参数
for t in 1 
do
    # 中层循环：i 从 1 到 4
    for i in 4 
    do
        # 内层循环：j 从 0 到 3
        for j in  1 2 
        do
            task_name="T${t}-S${i}-${j}"
            echo "运行任务: $task_name"
            # 与FedIIR保持一致的参数：使用SGD优化器，非线性分类器
            python ../algorithm_VLCS/FADMix-2A-VLCS.py --comm 20 --task $task_name --gpu 0 --batch_size 64 --num_classes 5 --dataroot /path/to/FedDiRF/dataset/VLCS --root_dir /path/to/FedDiRF/log/logFADMix2A-VLCS --lr 1e-3 --weight_decay 0.0 --nonlinear_classifier True 
        done
    done
done
echo "VLCS测试结束啦"

# 与FedIIR保持一致的测试命令
# python ../algorithm_VLCS/FADMix-2A-VLCS.py --comm 20 --task T1-S2-1 --gpu 0 --batch_size 64 --num_classes 5 --dataroot /path/to/FedDiRF/dataset/VLCS --root_dir /path/to/FedDiRF/log/logFADMix2A-VLCS --lr 1e-3 --weight_decay 0.0 --nonlinear_classifier True 
# python ../algorithm_VLCS/FADMix-2A-VLCS.py --comm 20 --task T1-S3-1 --gpu 0 --batch_size 64 --num_classes 5 --dataroot /path/to/FedDiRF/dataset/VLCS --root_dir /path/to/FedDiRF/log/logFADMix2A-VLCS --lr 1e-3 --weight_decay 0.0 --nonlinear_classifier True 
# python ../algorithm_VLCS/FADMix-2A-VLCS.py --comm 20 --task T1-S1-1 --gpu 0 --batch_size 64 --num_classes 5 --dataroot /path/to/FedDiRF/dataset/VLCS --root_dir /path/to/FedDiRF/log/logFADMix2A-VLCS --lr 1e-3 --weight_decay 0.0 --nonlinear_classifier True 