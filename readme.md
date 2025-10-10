
This is an extract of experiments from Udemy ML/AI course.
#install all the libraries needed to run all modules.
pip install -r requirements.txt 

#execute all files.
Run: python3 run_me.py

Folders/packages:
data - literally the data that would be used to train the models.
model - These are data models + logic that consumes the data to train the model.

1. spam classification (Naive Bayesian Classification) - This method demonstrates usage of Naive Bayesian theorem. Given an email message is it a spam or non-spam (ham).
It takes in the spam data set and non-spam data set from the data folder and passed through the Naive Bayesian classifier to evaluate the spam and non-spam content.
Test messages are then send from run_me.py to evaluate the model.

2. Hiring Decision (Decision Trees) - Data given is a csv file with few employee set who were hired and not hired. The configuration feature set includes few parameters that were taken into considerations.
The headers are well classified as Features Vs target. In this case - "Hired" header is a target, we want to know given a new interview candidate will this person be hired based on the decision tree. The other fields are called Features.
The DecisionTree can take only numbers. Hence, Y/N and BS,MS and PhD must be converted to numeric representation.