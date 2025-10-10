from pandas import DataFrame
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# read file

#assign and classify file table

# run NB on the file

# run test data on the classified model

class SpamClassification:
    """
    concept of Multinomial/polynomial Naive Bayesian classification
    """
    def __init__(self):
        self.vectorizer = CountVectorizer()

    def classify(self, data: DataFrame) -> MultinomialNB :

        #count vector to get count of word occurrences
        counts = self.vectorizer.fit_transform(data['message'].values)
        classifier = MultinomialNB()
        targets = data['classification'].values
        classifier.fit(counts, targets)

        return classifier

    def predict(self, dataframe: DataFrame, messages: list[str]):
        classifier = self.classify(dataframe)
        counts = self.vectorizer.transform(messages)
        predictions = classifier.predict(counts)

        return predictions
