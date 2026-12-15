#!/bin/bash

# VLCS数据集的FADGN运行脚本
# 域映射：0(Caltech101), 1(LabelMe), 2(SUN09), 3(VOC2007)
# T1: 0(Caltech101)作目标域，源域为1,2,3(LabelMe,SUN09,VOC2007)
# T2: 1(LabelMe)作目标域，源域为0,2,3(Caltech101,SUN09,VOC2007)
# T3: 2(SUN09)作目标域，源域为0,1,3(Caltech101,LabelMe,VOC2007)
# T4: 3(VOC2007)作目标域，源域为0,1,2(Caltech101,LabelMe,SUN09)


# nohup bash xxx.sh > output.log 2>&1 &
for t in 1
do
    for i in 2 3 4
    do
        for j in 0 1 2 3
        do
            task_name="T${t}-S${i}-${j}"
            echo "运行任务: $task_name"
            python ../algorithm_VLCS/FADGN-SA-VLCS.py \
                --comm 20 \
                --task "$task_name" \
                --gpu 0 \
                --batch_size 64 \
                --num_classes 5 \
                --dataroot /path/to/FedDiRF/dataset/VLCS \
                --root_dir /path/to/FedDiRF/log/logFADGN-VLCS \
                --lr 1e-3 \
                --weight_decay 0.0 \
                --gen_input_size 512 \
                --alpha 0.85
        done
    done
done

echo "VLCS FADGN测试结束"