import os
from io import StringIO

import matplotlib.pyplot as plt
import pandas as pd
import pydotplus
from IPython.core.display import Image
from pandas import DataFrame
from sklearn import tree
import matplotlib.image as mpimg

from model.hiring_decision import HiringDecision

PRINT_LOG = False

def load_csv(file_path:str) -> DataFrame:
    df = pd.read_csv(file_path, header=0)

    return df


def build_data():
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    CSV_PATH = os.path.join(ROOT_DIR, '../data/hiring/PastHires.csv')
    df = load_csv(CSV_PATH)

    if PRINT_LOG:
        print('data pre-mapping')
        print(df.head())

    #map the data from Y/N to 0/1 and also BS, MS, PHD to 0,1,2.
    #Decision Trees accept only 0 and 1. Hence, the conversion.

    d = {'Y':1, 'N': 0}
    df['Hired'] = df['Hired'].map(d)
    df['Employed?'] = df['Employed?'].map(d)
    df['Top-tier school'] = df['Top-tier school'].map(d)
    df['Interned'] = df['Interned'].map(d)

    d = {'BS':0, 'MS': 1, 'PhD': 2}
    df['Level of Education'] = df['Level of Education'].map(d)

    if PRINT_LOG:
        print('data post mapping')
        print(df.head())

    return df

def show_tree(classifier, features):
    dot_data = StringIO()
    tree.export_graphviz(classifier, out_file=dot_data, feature_names=features)
    graph = pydotplus.graph_from_dot_data(dot_data.getvalue())
#    Image(graph.create_png())
    graph.write_png("abc.png")
    img = mpimg.imread("abc.png")
    plt.imshow(img)
    plt.show()


def predict_hire(feature_to_predict= None, show_tree_chart = False):
    df = build_data()

    features = list(df.columns[:6])

    if PRINT_LOG:
        print("Features considered for decision tree", features)

    x = df[features]
    y = df['Hired'] # target

    classifier = HiringDecision(features=x, target=y).get_decision_tree_classifier()

    if show_tree_chart:
        show_tree(classifier, features)

    return classifier.predict([feature_to_predict])


def can_hire(feature, show_tree_chart = False):
    print(predict_hire(feature_to_predict = feature, show_tree_chart=show_tree_chart))


