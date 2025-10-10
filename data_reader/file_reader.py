import os
import pandas as pd
from pandas import DataFrame

PRINT_LOG = False

def _load_csv(file_path:str, separator: str='\t', col_names: list[str]=None, use_cols=range(0), encoding:str="ISO-8859-1") -> DataFrame:
    return pd.read_csv(file_path, sep=separator, names=col_names, usecols=use_cols, encoding=encoding)

def _build_path(path: str) -> str:
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    CSV_PATH = os.path.join(ROOT_DIR, path)

    return CSV_PATH

def read_user_ratings_data() -> DataFrame:
    CSV_PATH = _build_path('../data/ml-100k/u.data')
    r_cols = ['user_id', 'movie_id', 'rating']
    df = _load_csv(CSV_PATH, separator='\t', col_names=r_cols, use_cols=range(3))

    if PRINT_LOG:
        print('data pre-mapping')
        print(df.head())

    return df

def read_movie_item_data() -> DataFrame:
    m_cols = ['movie_id', 'title']
    CSV_PATH = _build_path('../data/ml-100k/u.item')
    df = _load_csv(CSV_PATH, separator='|', col_names=m_cols, use_cols=range(2))
    # m_cols = ['movie_id', 'title']
    # df = pd.read_csv(CSV_PATH, sep='|', names=m_cols, usecols=range(2), encoding="ISO-8859-1")

    if PRINT_LOG:
        print('data pre-mapping')
        print(df.head())

    return df
