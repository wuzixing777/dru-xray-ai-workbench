export CUDA_VISIBLE_DEVICES=2

python visual_error.py --trainval-data-path /root/DRU/code/densenet/data/json_2_2/trainval_radius_seed0_all_data.json \
                       --bone-type radius \
                       --resume-pth /root/DRU/code/densenet/result/2_21/radius_epochs30/2023-02-21-16-9/model_epoch_best.pkl \
                       --output-dir /root/DRU/code/densenet/result/visual