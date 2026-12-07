import argparse
import json
import os
import random


def split_and_save(
    radius_path: str,
    ulna_path: str,
    trainval_radius_path: str,
    trainval_ulna_path: str,
    val_ratio: float = 0.25,
    seed: int = 888,
) -> None:
    with open(radius_path, "r", encoding="utf-8") as load_r:
        r_load_dict = json.load(load_r)
    with open(ulna_path, "r", encoding="utf-8") as load_u:
        u_load_dict = json.load(load_u)

    radius_groups = [
        r_load_dict["3"] + r_load_dict["4"] + r_load_dict["5"],  # R1
        list(r_load_dict["6"]),  # R2
        list(r_load_dict["8"]),  # R3
        list(r_load_dict["10"]),  # R4
    ]
    ulna_groups = [
        u_load_dict["3"] + u_load_dict["4"],  # U1
        list(u_load_dict["6"]),  # U2
        list(u_load_dict["8"]),  # U3
    ]

    radius_num = sum(len(g) for g in radius_groups)
    ulna_num = sum(len(g) for g in ulna_groups)
    r_per_num = round(radius_num * val_ratio) // len(radius_groups)
    u_per_num = round(ulna_num * val_ratio) // len(ulna_groups)

    random.seed(seed)
    data_val_r, data_train_r = [], []
    for group in radius_groups:
        items = list(group)
        random.shuffle(items)
        data_val_r.extend(items[:r_per_num])
        data_train_r.extend(items[r_per_num:])

    data_val_u, data_train_u = [], []
    for group in ulna_groups:
        items = list(group)
        random.shuffle(items)
        data_val_u.extend(items[:u_per_num])
        data_train_u.extend(items[u_per_num:])

    for out_path, train_items, val_items in (
        (trainval_radius_path, data_train_r, data_val_r),
        (trainval_ulna_path, data_train_u, data_val_u),
    ):
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"train": train_items, "val": val_items}, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split DRU radius/ulna datasets into train/val JSON files.")
    parser.add_argument("--radius-json", required=True, help="Input radius label JSON path")
    parser.add_argument("--ulna-json", required=True, help="Input ulna label JSON path")
    parser.add_argument("--out-radius-json", required=True, help="Output trainval radius JSON path")
    parser.add_argument("--out-ulna-json", required=True, help="Output trainval ulna JSON path")
    parser.add_argument("--val-ratio", type=float, default=0.25, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=888, help="Random seed")
    args = parser.parse_args()

    split_and_save(
        radius_path=args.radius_json,
        ulna_path=args.ulna_json,
        trainval_radius_path=args.out_radius_json,
        trainval_ulna_path=args.out_ulna_json,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
