import operator
import os

import pandas as pd
import numpy as np
from scipy import spatial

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


    def _compute_distance(self, a, b):
        genres_a = a[1]
        genres_b = b[1]
        genre_distance = spatial.distance.cosine(genres_a, genres_b)
        popularity_a = a[2]
        popularity_b = b[2]
        popularity_distance = abs(popularity_a - popularity_b)

        return genre_distance + popularity_distance


    def _get_neighbors(self, movie_dict, movie_id, K):
        distances = []
        for movie in movie_dict:
            if (movie != movie_id):
                dist = self._compute_distance(movie_dict[movie_id], movie_dict[movie])
                distances.append((movie, dist))
        distances.sort(key = operator.itemgetter(1))
        neighbors = []
        for x in range(K):
            neighbors.append(distances[x][0])

        return neighbors


    def predict_rating(self, movie_to_rate=1, k=10):
        ratings = read_user_ratings_data()
        if PRINT_LOG:
            print(ratings.head)

        #This step groups the movies by movie ID and Rating (Rating = total votes received for a movie and the average rating received for that movie
        """
        eg:
                            rating          
                       size      mean
            movie_id                 
            1           452  3.878319
        """
        movie_properties = ratings.groupby('movie_id').agg({'rating':[np.size, np.mean]})
        if PRINT_LOG:
            print(movie_properties.head())

        movie_num_ratings = pd.DataFrame(movie_properties['rating']['size'])
        movie_normalized_num_ratings = movie_num_ratings.apply(lambda x: (x - np.min(x)) / (np.max(x) - np.min(x)))
        if PRINT_LOG:
            print(movie_normalized_num_ratings.head())

        movie_dict = {}
        ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
        CSV_PATH = os.path.join(ROOT_DIR, '../data/ml-100k/u.item')

        with open(CSV_PATH, encoding="ISO-8859-1") as f:
            for line in f:
                fields = line.rstrip('\n').split('|')
                movie_id = int(fields[0])
                name = fields[1]
                genres = fields[5:25]
                genres = map(int, genres)
                movie_dict[movie_id] = (name, np.array(list(genres)), movie_normalized_num_ratings.loc[movie_id].get('size'), movie_properties.loc[movie_id].rating.get('mean'))

        if PRINT_LOG:
            print(movie_dict[movie_to_rate])

        avg_rating = 0
        neighbors = self._get_neighbors(movie_dict, movie_to_rate, k)
        for neighbor in neighbors:
            avg_rating += movie_dict[neighbor][3]

            if PRINT_LOG:
                print(movie_dict[neighbor][0] + " ------- " + str(movie_dict[neighbor][3]))

        avg_rating /= k

        print(f'AVG rating for movie_id - {movie_to_rate} is {avg_rating}. Original rating = {movie_dict[movie_to_rate]}')


        return avg_rating