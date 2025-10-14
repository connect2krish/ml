
This is an extract of experiments from Udemy ML/AI course.

 - install all the libraries needed to run all modules.

    `pip install -r requirements.txt` 

 - execute all files.

    `python run_me.py` OR `python3 run_me.py`

Folders/packages:

- data - literally the data that would be used to train the models.
- model - These are data models + logic that consumes the data to train the model.

1. **Spam classification (Naive Bayesian Classification)** - This method demonstrates usage of Naive Bayesian theorem. Given an email message is it a spam or non-spam (ham).
It takes in the spam data set and non-spam data set from the data folder and passed through the Naive Bayesian classifier to evaluate the spam and non-spam content.
Test messages are then send from run_me.py to evaluate the model.

2. **Hiring Decision (Decision Trees)** - Data given is a csv file with few employee set who were hired and not hired. The configuration feature set includes few parameters that were taken into considerations.
The headers are well classified as Features Vs target. In this case - "Hired" header is a target, we want to know given a new interview candidate will this person be hired based on the decision tree. The other fields are called Features.
The DecisionTree can take only numbers. Hence, Y/N and BS,MS and PhD must be converted to numeric representation.

3. **Movie recommendations** - Data given are two csv files. A list of movies and ratings given by users for each movie. Based on the given ratings, what movie could be suggested to the user.
These are Item based collaborative filtering.
4. **Movie Rating Prediction (KNN)** -  We will predict the rating of a movie bu looking at 10 movies that are closest to it in terms of genres and popularity.
5. 