import argparse
import pandas as pd
import numpy as np
import os
from typing import Tuple, Dict, Optional, List, Literal, Union

from dbinfer_bench import DBBRDBDataset, DBBTaskMeta, DBBTableSchema, DBBColumnDType, DBBRDBTask, DBBColumnSchema, TIMESTAMP_FEATURE_NAME, DBBTableDataFormat

np.random.seed(0)

ADD_PRIMARY_KEY_NAME = 'added_id_'

def shuffle(search_res, search_res_score):
    new_search_res = []
    for i, line in enumerate(search_res):
        if line[0] == -1:
            new_search_res.append([-1])
        else:
            score = np.array(search_res_score[i])
            line = np.array(line)
            indices = np.where(score == score[0])[0]
            tmp = line[indices].copy()
            np.random.shuffle(tmp)
            line[indices] = tmp
            new_search_res.append(line.tolist())
    return new_search_res

def create_dummy(pk: np.ndarray, search_res, K):
    max_val = len(pk)
    dummy_df = {}
    id_col, sim_id_col = [], []
    for i, line in enumerate(search_res):
        if i >= max_val:
            break
        if line[0] == -1:
            continue
        else:
            line = np.array(line)
            new_line = line[line < max_val][:K]
            for idx in new_line:
                id_col.append(pk[i])
                sim_id_col.append(pk[idx])
    dummy_df['id'] = id_col
    dummy_df['sim_id'] = sim_id_col

    return dummy_df


def extract_table_names(path: str) -> List[str]:
    files = os.listdir(path)
    files = [f for f in files if f.startswith('search_res_') and f.endswith('.txt')]
    files = [f for f in files if not f.endswith('_score.txt')]
    files = [f for f in files if not f.endswith('_wotime.txt')]
    table_names = [f.split('_')[-1].split('.')[0] for f in files]
    infos = {table_names[i]: path for i in range(len(files))}
    return infos

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str)
    parser.add_argument('--retrieval-path', type=str)
    parser.add_argument('--K', type=int, default=5, help='Number of neighbors to search')
    parser.add_argument('--out-path', type=str)

    args = parser.parse_args()
    print(args)

    data_path = args.data_path
    retrieval_path = args.retrieval_path
    K = args.K
    out_path = args.out_path
    
    dataset = DBBRDBDataset(data_path)
    print("data loaded.")
    infos = extract_table_names(retrieval_path)
    for table_name, path in infos.items():
        print("Processing table", table_name)
        with open (os.path.join(path, f'search_res_{table_name}.txt'), 'r') as f:
            search_res_table = [list(map(int, line.split(','))) for line in f]
        with open (os.path.join(path, f'search_res_{table_name}_score.txt'), 'r') as f:
            search_res_table_score = [list(map(float, line.split(','))) for line in f]

        search_res_table = shuffle(search_res_table, search_res_table_score)
        table = dataset.tables[table_name]
        table_schema_idx = [i for i, schema in enumerate(dataset.metadata.tables) if schema.name == table_name][0]
        table_schema = dataset.metadata.tables[table_schema_idx]
        pk_name = None
        capacity = None
        for col_schema in table_schema.columns:
            if col_schema.dtype == DBBColumnDType.primary_key:
                pk_name = col_schema.name
                capacity = col_schema.capacity
                break
        if pk_name is None:
            length = len(list(dataset.tables[table_name].values())[0])
            assert ADD_PRIMARY_KEY_NAME not in dataset.tables[table_name]
            pk_name = ADD_PRIMARY_KEY_NAME
            dataset.tables[table_name][pk_name] = np.arange(length)
            capacity = length
            table_schema.columns.append(DBBColumnSchema(name=pk_name, dtype=DBBColumnDType.primary_key, capacity=capacity))
        dummy_table = create_dummy(dataset.tables[table_name][pk_name], search_res_table, K)
        dummy_table_schema = DBBTableSchema(
            name=f'{table_name}_dummy',
            source='xxx',
            format=DBBTableDataFormat.NUMPY,
            columns = [
                DBBColumnSchema(name='id', dtype=DBBColumnDType.foreign_key, link_to=f'{table_name}.{pk_name}', capacity=capacity),
                DBBColumnSchema(name='sim_id', dtype=DBBColumnDType.foreign_key, link_to=f'{table_name}.{pk_name}', capacity=capacity)
            ]
        )
        dataset.tables[f'{table_name}_dummy'] = dummy_table
        dataset.metadata.tables.append(dummy_table_schema)
    print("Saving dataset to", out_path)
    dataset.save(out_path)

