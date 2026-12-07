import os
import cv2
import numpy as np
import json

category_types = ["Background", "Ulna", "Radius"]

# 加载待处理的图像
def load_data(data_path):
    images_name =  list(sorted(os.listdir(data_path)))
    return images_name



def main(args):
    images_name = load_data(args.data_path)
    for img_name in images_name:
        img = cv2.imread(os.path.join(args.data_path, img_name))
        json_name = img_name.split(".")[0] + ".json"
        with open(os.path.join(args.json_path, json_name)) as f:
            img_json = json.load(f)
        shapes = img_json["shapes"]
        select_points = np.array(shapes[0]["points"], np.int32)
        xmin = min(select_points[:, 0])
        xmax = max(select_points[:, 0])
        ymin = min(select_points[:, 1])
        ymax = max(select_points[:, 1])
        img_region = img[ymin:ymax, xmin:xmax]

        # 存储剪切后的图片
        if args.img_path != "":
            if not os.path.exists(args.img_path):
                os.makedirs(args.img_path)
            cv2.imwrite(os.path.join(args.img_path, img_name), img_region)
        
        # 生成裁切部分图片的mask
        if args.mask_path != "":
            if not os.path.exists(args.mask_path):
                os.makedirs(args.mask_path)
            h, w = img_region.shape[:2]
            mask = np.zeros([h, w, 1], np.uint8)
            for shape in shapes[1:]:
                category = int(shape["label"]) - 1
                points = shape["points"]
                # 填充
                points_array = np.array(points, dtype=np.int32)
                points_array = np.dstack((points_array[:, 0]-xmin, points_array[:, 1]-ymin))[0]

                mask = cv2.fillPoly(mask, [points_array], category)
            cv2.imwrite(os.path.join(args.mask_path, img_name.split(".")[0] + ".png"), mask)

        # 生成带有颜色的裁切部分图片的mask
        if args.mask_color_path != "":
            if not os.path.exists(args.mask_color_path):
                os.makedirs(args.mask_color_path)
            h, w, c = img_region.shape
            mask = np.zeros([h, w, c], np.uint8)
            for shape in shapes[1:]:
                category = int(shape["label"]) - 1
                if category == 1:
                    category = (255, 0, 0)
                elif category == 2:
                    category = (0, 255, 0)
                points = shape["points"]
                # 填充
                points_array = np.array(points, dtype=np.int32)
                points_array = np.dstack((points_array[:, 0]-xmin, points_array[:, 1]-ymin))[0]

                mask = cv2.fillPoly(mask, [points_array], category)
            cv2.imwrite(os.path.join(args.mask_color_path, img_name), mask)



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)

    # data-path
    parser.add_argument("--data-path", default="", help="data path to be processed")
    # json-path
    parser.add_argument("--json-path", default="", help="json path")
    # the path of processed image
    parser.add_argument("--img-path", default="", help="image path after processing")
    # the path of processed mask
    parser.add_argument("--mask-path", default="", help="mask path after processing")
    # the path of processed mask with color
    parser.add_argument("--mask-color-path", default="", help="mask-color path after processing")
    args = parser.parse_args()
    main(args)
