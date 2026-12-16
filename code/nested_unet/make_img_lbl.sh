export CUDA_VISIBLE_DEVICES=1
python make_img_lbl.py --data-path /root/DRU/data/faster_rcnn_data/JPEGImages \
                       --json-path /root/DRU/data/original_data/Unet_label_json \
                       --img-path /root/DRU/data/new_exper_2_20/unet_data/images \
                       --mask-path /root/DRU/data/new_exper_2_20/unet_data/masks \
                       --mask-color-path /root/DRU/data/new_exper_2_20/unet_data/mask_color