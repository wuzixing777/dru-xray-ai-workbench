import os
import pandas as pd
import json


def main(args):
    with open(os.path.join(args.output_dir, 'radius.json'), 'r') as f:  
        radius_data = json.load(f)  

    with open(os.path.join(args.output_dir, 'ulna.json'), 'r') as f:  
        ulna_data = json.load(f)  

    name = []
    radius_label = []
    ulna_label = []


    for k in (set(radius_data.keys()) | set(ulna_data.keys())):
        name.append(k)
        if k in radius_data:
            radius_label.append(radius_data[k])
        else:
            radius_label.append(-1)

        if k in ulna_data:
            ulna_label.append(ulna_data[k])
        else:
            ulna_label.append(-1)

    df = pd.DataFrame({'name': name, 'radius': radius_label, 'ulna': ulna_label}) 

    df.to_csv(os.path.join(args.output_dir, 'predict.csv') , index=False)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    
    # 文件保存地址
    parser.add_argument('--output-dir', default='radius_train_result', help='path where to save')

    args = parser.parse_args()

    main(args)
