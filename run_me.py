from hiring_classification.hiring import can_hire
from model.movie_recommendation import MovieRecommendation
from spam_classification.spam_check import spam_check

def run_spam_check():
    """
    pass the list of messages in the array and pass the array to the spam_check method.
    The response will print if the message is a spam or ham.
    """
    messages = ['Free viagra now!!!', "Hi Bob, how about a game of golf tomorrow?"]
    spam_check(messages)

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

    feature1 = [10, 1, 4, 0, 0, 0]
    feature2 = [10, 0, 4, 0, 0, 0]

    can_hire(feature1, False)
    can_hire(feature2, False)

def run_movie_recommendations():
    """
    :return: -> List of recommended movies
    """
    MovieRecommendation().get_recommended_movies()


# run_spam_check()
# run_hiring_decisions()
run_movie_recommendations()