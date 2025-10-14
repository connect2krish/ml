from hiring_classification.hiring import can_hire
from model.movie_recommendation import MovieRecommendation
from spam_classification.spam_check import spam_check
import warnings

def run_spam_check():
    """
    pass the list of messages in the array and pass the array to the spam_check method.
    The response will print if the message is a spam or ham.
    """
    print("<---- start SPAM check test ---->")
    messages = ['Free viagra now!!!', "Hi Bob, how about a game of golf tomorrow?"]
    spam_check(messages)
    print("<---- end SPAM check test ---->")

def run_hiring_decisions():
    """
     feature headers ->
        ['Years Experience',
         'Employed?',
         'Previous employers',
         'Level of Education',
         'Top-tier school',
         'Interned']
    """
    print ("<---- start Hiring decision ---->")
    feature1 = [10, 1, 4, 0, 0, 0]
    feature2 = [10, 0, 4, 0, 0, 0]

    can_hire(feature1, False)
    can_hire(feature2, False)
    print ("<---- end Hiring decision ---->")

def run_movie_recommendations():
    """
    :return: -> List of recommended movies
    """
    print ("<---- start Movie Recommendation ---->")
    MovieRecommendation().get_recommended_movies()
    print ("<---- end Movie Recommendation ---->")

def run_predict_movie_rating():
    print ("<---- start Movie Rating Prediction ---->")
    MovieRecommendation().predict_rating(1, 5)
    print ("<---- end Movie Rating Prediction ---->")

warnings.filterwarnings("ignore")

run_spam_check()
run_hiring_decisions()
run_movie_recommendations()
run_predict_movie_rating()