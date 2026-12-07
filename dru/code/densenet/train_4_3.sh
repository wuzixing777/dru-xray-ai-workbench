# python train.py --bone-type radius \
#                 --model-type densenet_R_test \

export CUDA_VISIBLE_DEVICES=3

# python train_4_3.py  --trainval-data-path /root/DRU/code/densenet/data/json_2_2_od/trainval_radius_seed0_all_data.json \
#                      --bone-type radius \
#                      --model-type swin_b \
#                      --output-dir result/2_21/radius_od_swin_b \
#                      --epochs 30 \
#                      --batch-size 16




# python train_4_3.py  --trainval-data-path data_139/json_2_2/trainval_radius_seed0_all_data.json \
#                      --bone-type radius \
#                      --model-type swin_b \
#                      --output-dir result/5_12/radius_swin_b_fusion_origin_img \
#                      --lr 0.0001 \
#                      --epochs 30 \
#                      --batch-size 16




python train_4_3.py  --trainval-data-path data_139/json_2_2/trainval_ulna_seed0_all_data.json \
                     --bone-type ulna \
                     --model-type swin_b \
                     --output-dir result/5_12/ulna_swin_b_fusion_origin_img \
                     --lr 0.0001 \
                     --epochs 30 \
                     --batch-size 16