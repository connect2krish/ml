import os
import io
import pandas as pd
from pandas import DataFrame

from model.spam_classifier import SpamClassification


def read_files(path: str)->(str, str):
    for root, dirnames, filenames in os.walk(path):
        for filename in filenames:
            path = os.path.join(root, filename)

            inBody = False # to skip the first line and then reads the rest of the file.
            lines = []
            f = io.open(path, 'r', encoding='latin-1')
            for line in f:
                if inBody:
                    lines.append(line)
                elif line == '\n':  # skips the first line
                    inBody = True
            f.close()
            message = '\n'.join(lines)
            # print("message", message)
            yield path, message


def data_frame_from_directory(path: str, classification: str) -> DataFrame:

    rows = []
    index = []

    for filename, message in read_files(path):
        rows.append({'message': message, 'classification': classification})
        index.append(filename)

    return DataFrame(rows, index)


def get_data() -> DataFrame:
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    SPAM_PATH = os.path.join(ROOT_DIR, '../data/email/spam')
    HAM_PATH = os.path.join(ROOT_DIR, '../data/email/ham')

    dataframe = DataFrame({'message': [], 'classification': []})
    dataframe = pd.concat([dataframe, data_frame_from_directory(SPAM_PATH, "spam")])
    dataframe = pd.concat([dataframe, data_frame_from_directory(HAM_PATH, "ham")])

    # dataframe = pd.concat([dataframe, data_frame_from_directory("/Users/venkatshrikrishna/krish/ai_projects/data/email/spam", "spam")])
    # dataframe = pd.concat([dataframe, data_frame_from_directory("/Users/venkatshrikrishna/krish/ai_projects/data/email/ham", "ham")])

    return dataframe


def spam_check(email_messages):
    dataframe = get_data()
    predictions = SpamClassification().predict(dataframe, email_messages)

    print(predictions)

