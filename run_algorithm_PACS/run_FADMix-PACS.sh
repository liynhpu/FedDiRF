# python ../algorithm_KAT/FedDGGA-KAT.py --task C1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
# python ../algorithm_KAT/FedDGGA-KAT.py --task C2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
# python ../algorithm_KAT/FedDGGA-KAT.py --task C3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
# python ../algorithm_KAT/FedDGGA-KAT.py --task C4 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT

# FedDG-KAT改好了还没运行
# for loop in 1 2 3 4 5 6 7 8 9 10
# do
    for t in 1 2 3 4
    do
        # 中层循环：i 从 1 到 4
        for i in 1 2 3 4
        do
            # 内层循环：j 从 0 到 3
            for j in 0 1 2 3
            do
                task_name="T${t}-S${i}-${j}"
                python ../algorithm_PACS/FADMix-2A-PACS.py --task $task_name --gpu 0 --num_classes 7 --dataroot /path/to/FedDiRF/dataset/PACS --root_dir /path/to/FedDiRF/log/logFADMix-PACS
            done
        done
    done
# done
echo "结束啦"

#python ../algorithm_PACS/FADMix-2A-PACS.py --task T1-S1-0 --gpu 0 --num_classes 7 --dataroot /path/to/FedDiRF/dataset/PACS --root_dir /path/to/FedDiRF/log/logFADMix-PACS