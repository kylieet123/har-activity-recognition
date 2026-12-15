# What does your phone know about you?

CISC 5800 Final Project - Kylie Etwaroo - Fall 2026 - Professor Chen - 
The full report is in FinalProjectSubmission_KE_CISC5800.pdf . 

This project looks at how much a smartphone can learn about what you are doing just from its motion sensors (the accelerometer and the gyroscope). I used machine learning techniques to recognize six everyday activities and tested how much information the models actually need to do it.

## Questions

1. How accurately can machine learning models recognize activities from smartphone sensor data?
2. Which activities are the easiest and hardest to recognize?
3. Can the models still do well with fewer features?
4. Which sensor matters more, the accelerometer or the gyroscope?

## Dataset

Human Activity Recognition Using Smartphones, UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

- 30 people (ages 19 to 48) wore a Samsung Galaxy SII on their waist
- 6 activities: walking, walking upstairs, walking downstairs, sitting, standing, laying
- The sensor signals were cut into 2.56 second windows, and each window has 561 features
- 10,299 windows in total: 7,352 for training (21 people) and 2,947 for testing (9 different people)

The dataset is not included in this repo because the files are large. To get it:

1. Download the zip from the link above and unzip it
2. Inside there is another zip called `UCI HAR Dataset.zip`, unzip that too
3. Put the `UCI HAR Dataset` folder inside the `data` folder

## How to run

```
pip install -r requirements.txt
python har_analysis.py
```

The script prints the results and saves all the tables (CSV) and charts (PNG) in the `results` folder. It uses a random seed of 42, so running it again gives the same numbers.

## What the code does

Everything is in `har_analysis.py`:

- Loads the training and test files with pandas and matches each activity number to its name
- Uses the dataset's original split by person, so the models are always tested on 9 people they never saw in training
- Builds a scikit-learn pipeline for each model: scale the features with StandardScaler, keep only the top features with SelectKBest (ANOVA F-test) if needed, then train the model. The scaler and feature selection are inside the pipeline so they only learn from the training data
- Scores every model by accuracy on the test set. For Logistic Regression it also saves precision, recall, F1 and a confusion matrix

Experiments:

1. **Compare 5 models** with all 561 features: Logistic Regression, SVM, Random Forest, k-Nearest Neighbors, Decision Tree
2. **Hardest activities**: accuracy for each activity and the confusion matrix (Logistic Regression)
3. **Fewer features**: Logistic Regression with only the top 5, 10, 20, 50, 100, 200 and all 561 features
4. **One sensor at a time**: Logistic Regression with only the accelerometer features, only the gyroscope features, and both. Two angle features mix the gyroscope and gravity, so they were left out of the one-sensor tests

Model settings (the same in every experiment):

| Model | Settings |
|---|---|
| Logistic Regression | max_iter = 2000 |
| SVM | RBF kernel, C = 10 |
| Random Forest | 200 trees |
| k-Nearest Neighbors | k = 5 |
| Decision Tree | default settings |

## Results

**Model accuracy (all 561 features)**

| Model | Accuracy |
|---|---|
| Logistic Regression | 95.49% |
| SVM | 95.42% |
| Random Forest | 92.77% |
| k-Nearest Neighbors | 88.36% |
| Decision Tree | 86.26% |

**Hardest activities (Logistic Regression)**

Walking (99.4%) and laying (99.1%) were the easiest. Sitting was the hardest at 87.6%: 58 of the 491 sitting windows were predicted as standing.

**Fewer features (Logistic Regression)**

| Features kept | Accuracy |
|---|---|
| 5 | 71.4% |
| 10 | 76.3% |
| 20 | 86.4% |
| 50 | 89.9% |
| 100 | 92.9% |
| 200 | 93.6% |
| 561 (all) | 95.5% |

**One sensor at a time (Logistic Regression)**

| Sensor | Features | Accuracy |
|---|---|---|
| Accelerometer only | 348 | 90.40% |
| Gyroscope only | 211 | 81.51% |
| Both sensors | 561 | 95.49% |

## What it means

A small set of motion features is enough to tell what someone is doing most of the time. This matters for privacy because motion data seems harmless but can still reveal a person's activities.

Limitations: only 30 people, one phone model, the phone was always worn on the waist, and the model settings were not tuned.

## References

[1] J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, and X. Parra, "Human Activity Recognition Using Smartphones," UCI Machine Learning Repository, 2013. https://doi.org/10.24432/C54S4K

[2] D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, "A public domain dataset for human activity recognition using smartphones," in Proc. ESANN, Bruges, Belgium, Apr. 2013, pp. 437-442.

[3] J.-L. Reyes-Ortiz, L. Oneto, A. Samà, X. Parra, and D. Anguita, "Transition-aware human activity recognition using smartphones," Neurocomputing, vol. 171, pp. 754-767, Jan. 2016.

[4] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," J. Machine Learning Research, vol. 12, pp. 2825-2830, 2011.

[5] W. McKinney, "Data structures for statistical computing in Python," in Proc. 9th Python in Science Conf., 2010, pp. 56-61.

[6] Anthropic, "Claude," large language model, 2026. https://claude.ai. Used for help with debugging, simplifying code, and charts for presentation.

[7] OpenAI, "ChatGPT," large language model, 2026. https://chatgpt.com. Used to check grammar and improve the flow of the report.

[8] Grammarly Inc., "Grammarly," writing assistant, 2026. https://www.grammarly.com. Used to check grammar in the report.

[9] J. D. Hunter, "Matplotlib: A 2D graphics environment," Computing in Science & Engineering, vol. 9, no. 3, pp. 90-95, 2007.
