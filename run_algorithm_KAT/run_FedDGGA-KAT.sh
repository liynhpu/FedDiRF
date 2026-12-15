# python ../algorithm_KAT/FedDGGA-KAT.py --task C1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
# python ../algorithm_KAT/FedDGGA-KAT.py --task C2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
# python ../algorithm_KAT/FedDGGA-KAT.py --task C3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
# python ../algorithm_KAT/FedDGGA-KAT.py --task C4 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT

# FedDG-KAT改好了还没运行
for loop in 1 2 3 4 5 6 7 8 9 10
do
echo "测试"
python ../algorithm_KAT/FedDGGA-KAT.py --task S1-0 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S1-1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S1-2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S1-3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S2-0 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S2-1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S2-2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S2-3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S3-0 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S3-1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S3-2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S3-3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S4-0 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S4-1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S4-2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedDGGA-KAT.py --task S4-3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedDGGA-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S1-0 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S1-1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S1-2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S1-3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S2-0 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S2-1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S2-2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S2-3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S3-0 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S3-1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S3-2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S3-3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S4-0 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S4-1 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S4-2 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT
python ../algorithm_KAT/FedAvg-SA-KAT.py --task S4-3 --gpu 0 --num_classes 8 --dataroot /path/to/FedDiRF/dataset/KAT --root_dir /path/to/FedDiRF/log/logFedAVG-KAT 
done
echo "结束啦"

python ../algorithm_PACS/FedDGGA-PACS.py --task S4-3 --gpu 0 --num_classes 7 --dataroot /path/to/FedDiRF/dataset/PACS --root_dir /path/to/FedDiRF/log/logFedDGGA-PACS