import pandas as pd

from data_reader.file_reader import read_user_ratings_data, read_movie_item_data

PRINT_LOG = False

class MovieRecommendation:

    def get_recommended_movies(self, my_ratings=None):
        ratings = read_user_ratings_data()
        movies = read_movie_item_data()

        ratings = pd.merge(movies, ratings)
        if PRINT_LOG:
            print(ratings.head)

        user_ratings = ratings.pivot_table(index=['user_id'],columns=['title'],values='rating')
        if PRINT_LOG:
            print(user_ratings.head)

        corr_matrix = user_ratings.corr()
        corr_matrix.head()

        corr_matrix = user_ratings.corr(method='pearson', min_periods=100)
        corr_matrix.head()

        if my_ratings is None:
            my_ratings = user_ratings.loc[0].dropna()

        sim_candidates = pd.Series()
        for i in range(0, len(my_ratings.index)):
            print ("Adding sims for " + my_ratings.index[i] + "...")
            # Retrieve similar movies to this one that I rated
            sims = corr_matrix[my_ratings.index[i]].dropna()
            # Now scale its similarity by how well I rated this movie
            sims = sims.map(lambda x: x * my_ratings[i])
            # Add the score to the list of similarity candidates
            sim_candidates = pd.concat([sim_candidates, sims])

        #Glance at our results so far:
        #print ("\nsorting...\n")
        sim_candidates.sort_values(inplace = True, ascending = False)
        #print (sim_candidates.head(10))

        sim_candidates = sim_candidates.groupby(sim_candidates.index).sum()
        sim_candidates.sort_values(inplace = True, ascending = False)
        #print(sim_candidates.head(10))

        filtered_sims = sim_candidates.drop(my_ratings.index)

        print("\n\n Recommended Movies: \n", filtered_sims.head(10))

