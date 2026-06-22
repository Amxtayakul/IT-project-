import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score

#Read Dataset
dataset = pd.read_excel("C:/Users/user/Downloads/Dataset.xlsx")

dataset = dataset[["vendorProject", "vulnerabilityType", "incubationPeriod"]]

print(dataset)

#Encode vulnerabilityType (String to integer)
number = LabelEncoder()
dataset['vulnerabilityType'] = number.fit_transform(dataset['vulnerabilityType'])
print(dataset['vulnerabilityType'])

print(dataset)

#Define feature and target
features = ["vulnerabilityType"]
target   = "incubationPeriod"

print(features)
print(target)

#Train / test split (80% train, 20% test)
features_train, features_test, target_train, target_test = train_test_split(dataset[features], dataset[target], test_size=0.20, random_state=42)

print('\tTraining Features\n', features_train)
print('\tTesting Features\n',  features_test)
print('\tTraining Target\n',   target_train)
print('\tTesting Target\n',    target_test)

#Train Gaussian Naive Bayes model
model = GaussianNB()
model.fit(features_train, target_train)

print('\tmodel.fit', model.fit)

#Posterior probabilities
posterior = model.predict_proba(features_test)
posterior_df = pd.DataFrame(
    posterior,
    columns=[f"P(period={c})" for c in model.classes_],
    index=features_test.index
)

# Attach the original vulnerability type name for readability
posterior_df.insert(0, "vulnerabilityType",
                    number.inverse_transform(features_test["vulnerabilityType"]))

print('\n\tPosterior Probabilities\n', posterior_df.to_string())

#Predictions & Model Accuracy
pred = model.predict(features_test)
print('\nPredictions:\n', pred)
accuracy = accuracy_score(target_test, pred)
print('\nModel Accuracy = ', accuracy*100, "%")

#Mean Absolute Error 
mae = mean_absolute_error(target_test, pred)
print('\nMean Absolute Error (MAE) =', mae)

#Sample prediction
answer = model.predict(pd.DataFrame([[25]], columns=["vulnerabilityType"]))
print("\nPredicted Incubation Period =", answer[0], "day(s)")
