import argparse
import os
import time
import numpy as np
import pandas as pd
from elasticsearch import Elasticsearch, helpers
from pathlib import Path
import pydantic
from typing import Tuple, Dict, Optional, List, Literal, Union
import logging

from dbinfer_bench import DBBRDBDataset, DBBColumnDType, DBBRDBTask, DBBColumnSchema, TIMESTAMP_FEATURE_NAME
from . import yaml_utils

logger = logging.getLogger(__name__)
logger.setLevel('INFO')

class SingleConfig(pydantic.BaseModel):
    class Config:
        extra = pydantic.Extra.allow
        use_enum_values = True
    index: str
    columns: Optional[Union[List[str], Dict[str, Union[str, List[str]]]]] = 'all'


class RetriecalConfig(pydantic.BaseModel):
    configs: List[SingleConfig]


def to_str(list):
    return [str(i) for i in list]

def get_feat_names(table_schema: Dict[str, DBBColumnSchema], columns_config) -> List[str]:
    cols = None
    if isinstance(columns_config, list):
        if len(columns_config) == 0:
            raise ValueError('Columns must be specified if mode is specify')
        cols = columns_config
    elif isinstance(columns_config, str):
        key_cols, category_cols, float_cols, freq_cols = [], [], [], []
        for name, schema in table_schema.items():
            if schema.dtype == DBBColumnDType.category_t:
                category_cols.append(name)
                if schema.num_categories > 100:
                    freq_cols.append(name)
            elif schema.dtype == DBBColumnDType.float_t and schema.in_size == 1:
                float_cols.append(name)
            elif schema.dtype == DBBColumnDType.primary_key or schema.dtype == DBBColumnDType.foreign_key:
                key_cols.append(name)
                if schema.capacity > 100:
                    freq_cols.append(name)
        if columns_config == 'key':
            cols = key_cols
        elif columns_config == 'category':
            cols = key_cols + category_cols
        elif columns_config == 'all':
            cols = key_cols + category_cols + float_cols
        elif columns_config == 'freq':
            cols = freq_cols
        else:
            raise ValueError('Invalid columns config')
    else:
        raise ValueError('Columns must be a list or a string')
    # cols = [col for col in cols if 'TIMESTAMP' not in col]
    print("Original selected columns:", len(cols), cols)
    return cols



def discretize(data: Dict[str, np.ndarray], table_schema: Dict[str, DBBColumnSchema], cols: list, num_bins: int):
    removed_cols = []
    for name in cols:
        schema = table_schema[name]
        if schema.dtype == DBBColumnDType.float_t and schema.in_size == 1:
            num_unique = len(np.unique(data[name]))
            if num_unique < 2:
                removed_cols.append(name)
                continue
            num_bins = min(num_bins, num_unique)
            from sklearn.preprocessing import KBinsDiscretizer
            est = KBinsDiscretizer(n_bins=num_bins, encode='ordinal', strategy='quantile', subsample=None, random_state=0)
            est.fit(data[name].reshape(-1, 1))
            data[name] = est.transform(data[name].reshape(-1, 1)).astype(int)
    cols = [col for col in cols if col not in removed_cols]
    return data, cols

def map_cats(data: Dict[str, np.ndarray], table_schema: Dict[str, DBBColumnSchema], cols: list):
    removed_cols = []
    for name in cols:
        col_schema = table_schema[name]
        if col_schema.dtype == DBBColumnDType.category_t or col_schema.dtype == DBBColumnDType.foreign_key or col_schema.dtype == DBBColumnDType.primary_key:
            if col_schema.dtype == DBBColumnDType.category_t:
                size = col_schema.num_categories
                if size <= 2:
                    removed_cols.append(name)
            else:
                size = col_schema.capacity
            nan_pos = (data[name]==(size-1)) | (data[name]==-1)
            data[name] = data[name].astype(str)
            data[name][nan_pos] = ' '
    cols = [col for col in cols if col not in removed_cols]
    return data, cols

def process_data(data: Dict[str, np.ndarray], table_schema: Dict[str, DBBColumnSchema], feat_names: List[str], num_bins: int):
    map_name = {'_index': 'rename_feat1', 'id': 'rename_feat2'}
    data, feat_names = discretize(data, table_schema, feat_names, num_bins)
    data, feat_names = map_cats(data, table_schema, feat_names)
    print("Selected columns:", len(feat_names), feat_names)
    data = {map_name.get(name, name): data[name] for name in feat_names}
    return data

def handle_es(index, data):
    size = len(list(data.values())[0])
    for i in range(size):
        if i % 100000==0:
            print("save_to_es, finish::",i)
        yield {'_index': index, 'id': i, **{k: str(v[i]) for k, v in data.items()}}

def save_to_es(index_name: str, data: Dict[str, np.ndarray]):
    es = Elasticsearch(hosts=['http://localhost:9200/']).options(
        request_timeout=60,
        max_retries=10,
        retry_on_timeout=True,
        ignore_status=[400, 404]
    )
    index = index_name
    es.indices.delete(index=index)
    es.indices.create(index=index)
    t=time.time()
    print("Begin Insert!")
    try:
        helpers.bulk(client=es, actions=handle_es(index, data))
    except helpers.BulkIndexError as e:
        print("ERROR when insert data!")
        print(e.errors)
        exit()
    print("Finish Insert!")
    print("insert time:", time.time()-t)
    es.close()

def search(index_name: str, target_data: Dict[str, np.ndarray], K: int, split_num: int):
    print("Start search.")
    es = Elasticsearch(hosts=['http://localhost:9200/']).options(
        request_timeout=20000,
        retry_on_timeout=True,
        ignore_status=[400, 404]
    )
    result = es.search(index=index_name)
    # print(result)

    t=time.time()
    target_data = {k: np.array_split(v, split_num) for k, v in target_data.items()}
    target_data = [{k:v[i] for k, v in target_data.items()} for i in range(split_num)]
    indexes, scores = [], []
    i=0
    num = 0
    for sub_data in target_data:
        i+=1
        queries = []
        for l in range(len(list(sub_data.values())[0])):
            q = {k: v[l] for k, v in sub_data.items()}
            query = [{'index': index_name},
                        {'size': K+1, 'query': {
                            'bool': {'should':[
                                {'match': {k: str(v)}} for k, v in q.items()
                            ]}
                            }}]
            queries.extend(query)
        result = es.msearch(index=index_name, searches=queries)
        result=result['responses']
        for rs in result:
            if 'hits' not in rs or 'hits' not in rs['hits']:
                index , score=[-1], [0]
            else:
                rs = rs['hits']['hits']
                rs = list(map(lambda x: (x['_source']['id'], x['_score']), rs))
                if not rs:
                    index , score=[-1], [0]
                else:
                    index, score = zip(*rs)
                    index = list(index)
                    score = list(score)
            indexes.append(index)
            scores.append(score)
            num += 1
        if i %10 == 0:
            print(f"finish search:: {i} / {split_num}, ",time.time()-t)
    print(len(indexes))
    return indexes, scores

def filter_self(indexes, scores):
    print("Start filter_self.")
    new_indexes, new_scores = [], []
    for i, line in enumerate(indexes):
        if line[0]==-1:
            new_indexes.append([-1])
            new_scores.append([0])
        else:
            new_index = [j for j in line if j != i]
            if(len(new_index)==0):
                new_indexes.append([-1])
                new_scores.append([0])
            else:
                new_indexes.append(new_index)
                new_scores.append([scores[i][j] for j in range(len(line)) if line[j] != i])
    print("Finish filter_self.")
    return new_indexes, new_scores

def filter_time(indexes, scores, insert_time: np.ndarray, target_time: np.ndarray):
    new_indexes, new_scores = [], []
    for i, line in enumerate(indexes):
        if line[0]==-1:
            new_indexes.append([-1])
            new_scores.append([0])
        else:
            saved_pos = insert_time[line] < target_time[i]
            new_index = np.array(line)[saved_pos]
            if(len(new_index)==0):
                new_indexes.append([-1])
                new_scores.append([0])
            else:
                new_indexes.append(new_index.tolist())
                new_scores.append(np.array(scores[i])[saved_pos].tolist())
    return new_indexes, new_scores

def save(data_path, indexes, scores, mode):
    data_path = Path(data_path)
    data_path.mkdir(parents=True, exist_ok=True)
    print("Start save", mode)
    indexes = [','.join(to_str(index))+'\n' for index in indexes]
    with open(data_path / f'search_res_{mode}.txt', 'w') as f:
        f.writelines(indexes)

    scores = [','.join(to_str(score))+'\n' for score in scores]
    with open(data_path / f'search_res_{mode}_score.txt', 'w') as f:
        f.writelines(scores)
    print("Finish save", mode)




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=str)
    parser.add_argument('-c', type=str, default='retrieval.yaml')
    parser.add_argument('--insert', type=int, default=0, choices=[0,1])
    parser.add_argument('--sleep', type=int, default=60, help='Sleep time after inserting data into Elasticsearch')
    parser.add_argument('--K', type=int, default=30, help='Number of neighbors to search')
    parser.add_argument('--split', type=int, default=100)
    parser.add_argument('--bin', type=int, default=32)
    parser.add_argument('--data-path', type=str)
    parser.add_argument('--out-path', type=str)


    args = parser.parse_args()
    print(args)

    target_config = None
    configs = yaml_utils.load_pyd(RetriecalConfig, Path(args.c))
    for config in configs.configs:
        if config.index == args.index:
            target_config = config
            break
    if target_config is None:
        raise ValueError(f'No config found for index {args.index}')
    print(target_config)

    dataset = DBBRDBDataset(args.data_path)
    table_schemas = {}
    for schema in dataset.metadata.tables:
        table_schemas[schema.name] = schema
    if isinstance(target_config.columns, list):
        raise ValueError('Columns must be specified as a dictionary')
    for table, columns in target_config.columns.items():
        if table == 'task':
            logger.warning('Task table is not supported.')
            continue
        print(f'Retrieving table {table}...')
        
        feat_names = get_feat_names(table_schemas[table].column_dict, columns)
        data = process_data(dataset.tables[table], table_schemas[table].column_dict, feat_names, args.bin)

        es_index = f'{args.index}-{table}'.lower()

        if args.insert:
            save_to_es(es_index, data)
            print("start sleep")
            time.sleep(args.sleep)
            print("finish sleep")
        
            indexes, scores = search(es_index, data, args.K, split_num=args.split)
            indexes, scores = filter_self(indexes, scores)
            if table_schemas[table].time_column is None or table_schemas[table].time_column == TIMESTAMP_FEATURE_NAME:
                print(f"WARNING: time column of table `{table}` is __timestamp__!")
                save(args.out_path, indexes, scores, table)
            else:
                save(args.out_path, indexes, scores, f'{table}_wotime')
                time_data = dataset.tables[table][table_schemas[table].time_column]
                indexes, scores = filter_time(indexes, scores, time_data, time_data)
                save(args.out_path, indexes, scores, table)

