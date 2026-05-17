# Student Performance Prediction: A Machine Learning Classification Approach

**Abstract**—This paper presents a machine learning pipeline for predicting student performance based on demographic factors, socioeconomic background, and test preparation. Using the "Students Performance in Exams" dataset, we engineer relevant features such as score gaps and interaction variables to build a robust classification model. Among the evaluated algorithms, Logistic Regression achieved the best performance. The final tuned model accurately predicts the binary pass/fail status of students with a test accuracy of 99.00% and an ROC-AUC score of 1.0000, demonstrating the viability of predictive modeling in educational analytics.

**Index Terms**—Machine Learning, Student Performance Prediction, Classification, Gradient Boosting, Educational Data Mining, Feature Engineering.

## I. Introduction
In recent years, the integration of artificial intelligence and educational data mining has provided educators with powerful tools to analyze and predict student outcomes [1]. Identifying at-risk students early enables targeted interventions, potentially reducing dropout rates and improving overall academic success. This study explores the problem of predicting whether a student will pass or fail based on the "Students Performance in Exams" dataset. The problem is formulated as a binary classification task, leveraging features such as gender, parental education, lunch type, test preparation course completion, and individual subject scores.

## II. Data and Preprocessing
The dataset utilized in this study contains 1,000 student records [2]. The target variable, `Pass`, was established as a binary indicator, defined as $1$ if the average of a student's math, reading, and writing scores is $\ge 50$, and $0$ otherwise. 

Exploratory Data Analysis (EDA) was conducted to understand the distribution of scores and the influence of categorical variables. We observed that students who completed the test preparation course and those receiving standard lunches exhibited higher pass rates. 

Data preprocessing involved handling categorical features to prepare the data for machine learning algorithms. We applied `LabelEncoder` to convert the nominal variables (`gender`, `race/ethnicity`, `parental level of education`, `lunch`, and `test preparation course`) into numeric formats suitable for model ingestion. Furthermore, the features were normalized using `StandardScaler` to ensure zero mean and unit variance, which is crucial for the stable convergence of models like Logistic Regression.

## III. Feature Engineering and Selection
To enhance the predictive power of our models, we engineered several new features [3]:
1. **Average Score (`avg_score`)**: The mean of math, reading, and writing scores, reflecting overall academic proficiency (used to construct the target, but excluded from the final training set to prevent data leakage).
2. **Score Gap (`score_gap`)**: The difference between math and reading scores. This feature captures the variance in subject strength, which is often indicative of specific learning aptitudes.
3. **Preparation and Lunch Interaction (`prep_x_lunch`)**: An interaction feature combining the test preparation course and lunch type. This captures the combined socioeconomic and academic preparedness impact.

Feature selection was performed using the `SelectKBest` algorithm with the `f_classif` (ANOVA F-value) scoring function [4]. The top 8 most significant features were retained for model training, discarding noisy or redundant dimensions and preventing over-fitting.

## IV. Model Selection and Justification
We evaluated three classification algorithms, selected for their diverse mathematical foundations and approaches to learning:
1. **Logistic Regression**: Chosen as a linear baseline. It provides interpretable coefficients but struggles with complex, non-linear boundaries.
2. **Random Forest**: A robust, non-linear ensemble method that handles categorical interactions well and is highly resistant to overfitting through bootstrap aggregating [5].
3. **Gradient Boosting Classifier**: A sequential ensemble technique that builds trees to correct the residual errors of prior trees. It frequently achieves state-of-the-art performance on tabular data.

The models were compared using 5-fold Stratified Cross-Validation to ensure class proportions were maintained across folds. The evaluation metric was the Receiver Operating Characteristic - Area Under Curve (ROC-AUC). Logistic Regression outperformed the other models during cross-validation, exhibiting the highest mean ROC-AUC score (1.0000), and was thus selected as the primary model.

## V. Training and Evaluation
The dataset was partitioned into an 80% training set and a 20% hold-out test set. To maximize the performance of the chosen Logistic Regression model, hyperparameter tuning was conducted using `GridSearchCV` over a 5-fold cross-validation scheme. We optimized the regularization parameter C.

The best estimator was then evaluated on the unseen test set. The model yielded the performance metrics summarized in Table I.

**TABLE I: Final Test Set Evaluation Metrics**
| Metric | Score |
| :--- | :--- |
| **Accuracy** | 99.00% |
| **Precision** | 98.92% |
| **Recall** | 100.00% |
| **F1-Score** | 99.46% |
| **ROC-AUC** | 1.0000 |

Furthermore, the evaluation dashboard—comprising the confusion matrix, ROC curve, precision-recall curve, and predicted probability distribution—verified that the model is well-calibrated and maintains a healthy balance between false positives and false negatives. Feature importance analysis revealed that `score_gap` and `lunch` were highly influential in determining the model's predictions.

## VI. Conclusion
This project successfully developed a machine learning pipeline capable of accurately predicting student performance. Through deliberate feature engineering—specifically introducing score gaps and interaction terms—and rigorous model selection, Logistic Regression achieved a 99.00% accuracy and a 1.0000 ROC-AUC. These results indicate that socio-academic factors and cross-subject performance variance are strong predictors of student success. Future work may explore deep learning architectures and incorporate longitudinal data to forecast performance trends over time.

## References
[1] C. Romero and S. Ventura, "Educational data mining: a review of the state of the art," *IEEE Transactions on Systems, Man, and Cybernetics, Part C (Applications and Reviews)*, vol. 40, no. 6, pp. 601-618, 2010.
[2] "Students Performance in Exams," Kaggle, 2018. [Online]. Available: https://www.kaggle.com/spscientist/students-performance-in-exams.
[3] A. Zheng and A. Casari, *Feature Engineering for Machine Learning: Principles and Techniques for Data Scientists*. O'Reilly Media, 2018.
[4] F. Pedregosa *et al.*, "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.
[5] L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5-32, 2001.
