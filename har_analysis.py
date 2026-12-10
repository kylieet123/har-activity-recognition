# CISC 5800 Final Project - Kylie Etwaroo
# What does your phone know about you?
# Recognizing everyday activities from smartphone sensor data (UCI HAR dataset)
#
# This script runs all the experiments for the project:
#   1. Compare 5 models using all 561 features
#   2. Look at which activities are the hardest (Logistic Regression)
#   3. Use fewer features (5, 10, 20, 50, 100, 200, all 561)
#   4. Use only one sensor (accelerometer only, gyroscope only)
# All results are saved in the results folder as CSV files and charts.

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

data_folder = os.path.join("data", "UCI HAR Dataset")
results_folder = "results"
random_seed = 42

os.makedirs(results_folder, exist_ok=True)

# so pandas prints full tables instead of cutting out columns
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# Load the data

def load_text_file(file_path):
    # the dataset files are numbers separated by spaces with no header row
    return pd.read_csv(file_path, sep=r"\s+", header=None)


print("Loading the data...")

training_features = load_text_file(os.path.join(data_folder, "train", "X_train.txt"))
test_features = load_text_file(os.path.join(data_folder, "test", "X_test.txt"))

training_labels = load_text_file(os.path.join(data_folder, "train", "y_train.txt"))[0]
test_labels = load_text_file(os.path.join(data_folder, "test", "y_test.txt"))[0]

training_subjects = load_text_file(os.path.join(data_folder, "train", "subject_train.txt"))[0]
test_subjects = load_text_file(os.path.join(data_folder, "test", "subject_test.txt"))[0]

# features.txt has the name of each of the 561 features
feature_names = load_text_file(os.path.join(data_folder, "features.txt"))[1].tolist()

# activity_labels.txt matches each number (1-6) to an activity name
activity_table = load_text_file(os.path.join(data_folder, "activity_labels.txt"))
activity_names = dict(zip(activity_table[0], activity_table[1]))

training_labels = training_labels.map(activity_names)
test_labels = test_labels.map(activity_names)

activity_order = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
                  "SITTING", "STANDING", "LAYING"]

print("Training windows:", training_features.shape[0])
print("Test windows:", test_features.shape[0])
print("Number of features:", training_features.shape[1])
print("Training people:", training_subjects.nunique())
print("Test people:", test_subjects.nunique())

# check that no person is in both the training set and the test set
people_in_both = set(training_subjects) & set(test_subjects)
print("People in both training and test:", len(people_in_both))

print("Missing values:", training_features.isnull().sum().sum() + test_features.isnull().sum().sum())

print("\nTest windows per activity:")
print(test_labels.value_counts().reindex(activity_order))

# Models

def make_model(model_name):
    # the same settings are used in every experiment
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, random_state=random_seed)
    if model_name == "SVM":
        return SVC(kernel="rbf", C=10, random_state=random_seed)
    if model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=random_seed, n_jobs=-1)
    if model_name == "k-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=5)
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(random_state=random_seed)


def train_and_test(model_name, train_x, train_y, test_x, test_y, number_of_features=None):
    # the scaler and feature selection are inside the pipeline, so they only learn from the training data and never see the test set
    steps = [("scaler", StandardScaler())]
    if number_of_features is not None:
        steps.append(("feature_selection", SelectKBest(f_classif, k=number_of_features)))
    steps.append(("model", make_model(model_name)))

    pipeline = Pipeline(steps)
    pipeline.fit(train_x, train_y)
    predictions = pipeline.predict(test_x)
    accuracy = accuracy_score(test_y, predictions)
    return pipeline, predictions, accuracy

# Experiment 1: compare 5 models with all 561 features

print("\n--- Experiment 1: comparing 5 models (all 561 features) ---")

model_names = ["Logistic Regression", "SVM", "Random Forest",
               "k-Nearest Neighbors", "Decision Tree"]

model_results = []
for model_name in model_names:
    pipeline, predictions, accuracy = train_and_test(
        model_name, training_features, training_labels, test_features, test_labels)
    print(model_name, "accuracy:", round(accuracy * 100, 2), "%")
    model_results.append({"model": model_name, "accuracy": round(accuracy * 100, 2)})

    # keep the Logistic Regression predictions for experiment 2
    if model_name == "Logistic Regression":
        logistic_predictions = predictions

model_results = pd.DataFrame(model_results)
model_results.to_csv(os.path.join(results_folder, "model_accuracy.csv"), index=False)

plt.figure(figsize=(8, 5))
plt.bar(model_results["model"], model_results["accuracy"])
plt.ylabel("Test accuracy (%)")
plt.title("Accuracy of each model (all 561 features)")
plt.ylim(0, 100)
plt.xticks(rotation=20)
for i, accuracy in enumerate(model_results["accuracy"]):
    plt.text(i, accuracy + 1, str(accuracy) + "%", ha="center")
plt.tight_layout()
plt.savefig(os.path.join(results_folder, "model_accuracy.png"))
plt.close()

# Experiment 2: which activities are the hardest? (Logistic Regression)

print("\n--- Experiment 2: hardest activities (Logistic Regression) ---")

report = classification_report(test_labels, logistic_predictions, labels=activity_order, digits=4)
print(report)
with open(os.path.join(results_folder, "classification_report_logistic_regression.txt"), "w") as report_file:
    report_file.write(report)

# rows = actual activity, columns = predicted activity
matrix = confusion_matrix(test_labels, logistic_predictions, labels=activity_order)
matrix_table = pd.DataFrame(matrix, index=activity_order, columns=activity_order)
matrix_table.to_csv(os.path.join(results_folder, "confusion_matrix_logistic_regression.csv"))
print("Confusion matrix (rows = actual, columns = predicted):")
print(matrix_table)

# accuracy for each activity = correct windows / all windows of that activity
activity_results = []
for i, activity in enumerate(activity_order):
    correct = matrix[i, i]
    total = matrix[i].sum()
    activity_results.append({"activity": activity,
                             "correct": correct,
                             "total": total,
                             "accuracy": round(correct / total * 100, 2)})
activity_results = pd.DataFrame(activity_results)
activity_results.to_csv(os.path.join(results_folder, "activity_accuracy.csv"), index=False)
print("\nAccuracy for each activity:")
print(activity_results)

figure, axis = plt.subplots(figsize=(9, 8))
display = ConfusionMatrixDisplay(matrix, display_labels=activity_order)
display.plot(ax=axis, cmap="Blues", xticks_rotation="vertical")
plt.title("Confusion matrix - Logistic Regression")
plt.tight_layout()
plt.savefig(os.path.join(results_folder, "confusion_matrix_logistic_regression.png"))
plt.close()

# Experiment 3: using fewer features (Logistic Regression)

print("\n--- Experiment 3: fewer features (Logistic Regression) ---")

feature_counts = [5, 10, 20, 50, 100, 200, 561]

feature_count_results = []
for number_of_features in feature_counts:
    pipeline, predictions, accuracy = train_and_test(
        "Logistic Regression", training_features, training_labels,
        test_features, test_labels, number_of_features=number_of_features)
    print(number_of_features, "features accuracy:", round(accuracy * 100, 2), "%")
    feature_count_results.append({"number_of_features": number_of_features,
                                  "accuracy": round(accuracy * 100, 2)})

feature_count_results = pd.DataFrame(feature_count_results)
feature_count_results.to_csv(os.path.join(results_folder, "feature_count_accuracy.csv"), index=False)

plt.figure(figsize=(8, 5))
plt.plot(feature_count_results["number_of_features"], feature_count_results["accuracy"], marker="o")
plt.xscale("log")
plt.xticks(feature_counts, feature_counts)
plt.xlabel("Number of features kept")
plt.ylabel("Test accuracy (%)")
plt.title("Accuracy with fewer features (Logistic Regression)")
plt.ylim(0, 100)
plt.axhline(100 / 6, color="gray", linestyle="--", label="Random guessing (about 17%)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(results_folder, "feature_count_accuracy.png"))
plt.close()

# which features did SelectKBest rank the highest? (fitted on training data only)
scaled_training_features = StandardScaler().fit_transform(training_features)
selector = SelectKBest(f_classif, k=10).fit(scaled_training_features, training_labels)
top_features = pd.DataFrame({"feature": feature_names, "f_score": selector.scores_})
top_features = top_features.sort_values("f_score", ascending=False).head(10)
top_features.to_csv(os.path.join(results_folder, "top_10_features.csv"), index=False)
print("\nTop 10 features:")
print(top_features)

# Experiment 4: one sensor at a time (Logistic Regression)


print("\n--- Experiment 4: one sensor at a time (Logistic Regression) ---")

# split the features by their names
# "Acc" or "gravity" = accelerometer, "Gyro" = gyroscope
accelerometer_columns = []
gyroscope_columns = []
for column_number, name in enumerate(feature_names):
    uses_accelerometer = "Acc" in name or "gravity" in name
    uses_gyroscope = "Gyro" in name
    if uses_accelerometer and not uses_gyroscope:
        accelerometer_columns.append(column_number)
    elif uses_gyroscope and not uses_accelerometer:
        gyroscope_columns.append(column_number)

print("Accelerometer features:", len(accelerometer_columns))
print("Gyroscope features:", len(gyroscope_columns))
print("Left out (mix both):", len(feature_names) - len(accelerometer_columns) - len(gyroscope_columns))

sensor_groups = {
    "Accelerometer only": accelerometer_columns,
    "Gyroscope only": gyroscope_columns,
    "Both sensors": list(range(len(feature_names))),
}

sensor_results = []
for sensor_name, columns in sensor_groups.items():
    pipeline, predictions, accuracy = train_and_test(
        "Logistic Regression",
        training_features.iloc[:, columns], training_labels,
        test_features.iloc[:, columns], test_labels)
    print(sensor_name, "(" + str(len(columns)) + " features) accuracy:", round(accuracy * 100, 2), "%")
    sensor_results.append({"sensor": sensor_name,
                           "number_of_features": len(columns),
                           "accuracy": round(accuracy * 100, 2)})

sensor_results = pd.DataFrame(sensor_results)
sensor_results.to_csv(os.path.join(results_folder, "sensor_accuracy.csv"), index=False)

plt.figure(figsize=(7, 5))
plt.bar(sensor_results["sensor"], sensor_results["accuracy"])
plt.ylabel("Test accuracy (%)")
plt.title("Accuracy by sensor (Logistic Regression)")
plt.ylim(0, 100)
for i, accuracy in enumerate(sensor_results["accuracy"]):
    plt.text(i, accuracy + 1, str(accuracy) + "%", ha="center")
plt.tight_layout()
plt.savefig(os.path.join(results_folder, "sensor_accuracy.png"))
plt.close()

print("\nComplete!.")