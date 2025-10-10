from sklearn import tree
from sklearn.ensemble import RandomForestClassifier

class HiringDecision:

    def __init__(self, with_random_forest_classifier= False,forest_classifier_estimators=10,features=None, target=None):
        self.with_random_forest_classifier = with_random_forest_classifier
        self.forest_classifier_estimators = forest_classifier_estimators
        self.features = features
        self.target = target

    def get_decision_tree_classifier(self):
        clf = tree.DecisionTreeClassifier()
        if self.with_random_forest_classifier:
            clf = RandomForestClassifier(self.forest_classifier_estimators)

        if self.features is None:
            raise Exception("Model needs feature list to process")
        if self.target is None:
            raise Exception("Target not found.")

        clf.fit(self.features, self.target)

        return clf
