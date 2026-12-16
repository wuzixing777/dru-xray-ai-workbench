DATA=./data/test_img/origin_img

python ./faster_rcnn/demo.py \
    --model-path ./faster_rcnn/model_epoch_49.pkl \
    --data-test-path $DATA \
    --save-path $DATA/../faster_rcnn_data/label_lbl \
    --json-path $DATA/../faster_rcnn_data/label_crop

echo "1. Detection has done!"

python ./nested_unet/inference_crop.py \
    -m ./nested_unet/checkpoints/epoch_188.pth \
    -i $DATA/../faster_rcnn_data/label_crop \
    -o $DATA/../unet_data/label_crop

echo "2. Segmentation has done!"

python ./densenet/inference.py \
    --data-path $DATA/../unet_data/label_crop \
    --origin-img-path $DATA \
    --bone-type radius \
    --resume-pth ./densenet/result/5_11/radius_swin_b/2023-05-11-10-12/model_epoch_best.pkl \
    --output-dir $DATA/../densenet

echo "3.1 Classification of radius has done!"

python ./densenet/inference.py \
    --data-path $DATA/../unet_data/label_crop \
    --origin-img-path $DATA \
    --bone-type ulna \
    --resume-pth ./densenet/result/5_11/ulna_swin_b/2023-05-11-11-11/model_epoch_best.pkl \
    --output-dir $DATA/../densenet

echo "3.2 Classification of ulna has done!"

python ./densenet/contact_result.py \
    --output-dir $DATA/../densenet

echo "4. The prediction results have been generated!"