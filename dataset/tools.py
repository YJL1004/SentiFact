import json
import os.path

import pandas as pd


def read_index(file_path, dtype=str):
    if os.path.splitext(file_path)[-1] == ".csv":
        index_file = pd.read_csv(file_path)
        index = index_file.values[:, 0].astype(dtype).tolist()
    elif os.path.splitext(file_path)[-1] == ".tsv":
        index_file = pd.read_csv(file_path, sep='\t')
        if isinstance(index_file.values[0][0], int):
            index = index_file.values[:, 0].astype(dtype).tolist()
        else:
            index = index_file.index.astype(dtype).tolist()
    elif os.path.splitext(file_path)[-1] == ".json":
        with open(file_path, "r") as f:
            index = json.load(f)
    else:
        RuntimeError("数据格式错误！")
    return index
