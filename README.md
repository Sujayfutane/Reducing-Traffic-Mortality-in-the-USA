COMPLETE PROJECT DOCUMENTATION
REDUCING TRAFFIC MORTALITY IN THE USA
A Comprehensive Data Analytics, Statistical Analysis, Machine Learning and Interactive Visualization Project
This project focuses on analyzing road traffic fatalities in the United States using data analytics, exploratory data analysis, geographical analysis, statistical techniques, machine learning, and interactive visualization.

The primary objective is to understand traffic mortality patterns, identify important factors associated with road fatalities, examine geographical and temporal variations, and develop a predictive model that can support data-driven road safety decisions.

Below is the complete project documentation, including the project overview, objectives, problem statement, methodology, modules, algorithms, implementation, expected results, applications, limitations, and future enhancements.
1. PROJECT OVERVIEW
Road traffic accidents are a major public safety concern worldwide. They result in the loss of human lives, economic damage, infrastructure costs, and significant social consequences.

In the United States, traffic mortality varies across geographical regions, years, road conditions, and other contributing factors.

Traditional approaches to traffic safety analysis often rely on historical statistics and manual reporting. However, these approaches may not be sufficient to identify complex patterns, relationships, and trends hidden within large datasets.

The proposed project, Reducing Traffic Mortality in the USA, uses data analytics and machine learning to investigate traffic fatality patterns.

The project collects traffic mortality data, performs data cleaning and preprocessing, conducts exploratory and statistical analysis, identifies geographical variations, analyzes yearly trends, and applies machine learning to predict traffic fatality values.

An interactive dashboard is developed using Plotly and HTML to present analytical findings in a meaningful and understandable manner.

The dashboard provides visual representations of the analytical results, allowing users to explore traffic mortality patterns and understand the factors associated with road fatalities.
Main Components
1. Data Collection
2. Data Cleaning and Preprocessing
3. Dataset Information and Exploration
4. Exploratory Data Analysis
5. Geographical Analysis
6. Time Series Analysis
7. Statistical Analysis
8. Correlation Analysis
9. Machine Learning
10. Model Evaluation
11. Feature Importance Analysis
12. Interactive Dashboard Development
2. PROJECT PROBLEM STATEMENT
Road traffic fatalities represent a significant challenge for transportation authorities, policymakers, and public safety organizations.

Although historical traffic mortality datasets contain valuable information, extracting meaningful insights from these datasets requires systematic analytical techniques.

Several challenges exist:
- Difficulty identifying geographical regions with higher traffic fatalities.
- Lack of comprehensive analysis of historical traffic mortality trends.
- Difficulty identifying relationships between different numerical variables.
- Limited understanding of the statistical characteristics of traffic mortality data.
- Difficulty identifying important predictive variables.
- Lack of accessible visual interfaces for understanding analytical results.
- Challenges in using historical information to estimate traffic fatality values.
Proposed Solution
This project proposes an integrated data analytics and machine learning framework that processes historical US traffic mortality data and extracts meaningful information.

The system performs geographical, temporal, statistical, and predictive analysis.

It also develops an interactive dashboard that presents the results through charts, graphs, performance indicators, and analytical tables.

The overall objective is to support better understanding of traffic mortality patterns and provide analytical evidence that may assist road safety planning.
3. PROJECT OBJECTIVES
The major objectives are:
3.1 Data Collection
- Collect historical traffic mortality datasets.
- Load CSV datasets using Python.
- Examine dataset structure and available attributes.
- Identify important analytical variables.
3.2 Data Preprocessing
- Remove duplicate records.
- Standardize column names.
- Convert appropriate columns into numerical formats.
- Identify missing values.
- Handle missing numerical and categorical values.
- Generate a cleaned dataset.
3.3 Exploratory Data Analysis
- Understand the distribution of traffic-related variables.
- Identify unusual observations and potential outliers.
- Examine numerical variable relationships.
- Generate graphical representations.
3.4 Geographical Analysis
- Analyze state-wise traffic fatalities.
- Identify states with comparatively higher fatality totals.
- Compare geographical variations.
- Generate state-wise analytical reports.
3.5 Time Series Analysis
- Examine yearly traffic mortality trends.
- Identify increases and decreases in fatalities.
- Understand changes in historical traffic mortality patterns.
3.6 Statistical Analysis
- Calculate mean and median.
- Calculate standard deviation and variance.
- Examine minimum and maximum values.
- Calculate skewness and kurtosis.
3.7 Machine Learning
- Develop a Random Forest Regression model.
- Identify relationships between numerical predictors and the selected fatality target.
- Generate predicted fatality values.
- Evaluate predictive performance.
3.8 Feature Importance
- Identify influential numerical predictors.
- Rank features according to model importance.
- Understand which variables contribute most to model predictions.
3.9 Interactive Dashboard
- Present important analytical results.
- Display statistical information.
- Visualize geographical and yearly trends.
- Display machine learning evaluation metrics.
- Provide interactive charts and searchable tables.
4. PROJECT SCOPE
The project covers the following areas:
Area	Project Scope
Data Analytics	Analysis of historical traffic mortality records
Data Preprocessing	Cleaning and transformation
EDA	Distribution, correlation and outlier analysis
Geography	State-wise fatality analysis
Time Series	Historical yearly trends
Statistics	Descriptive statistical measurements
Machine Learning	Fatality value prediction
Model Evaluation	MAE, RMSE and R²
Feature Analysis	Random Forest feature importance
Visualization	Interactive Plotly dashboard


The project is primarily designed for historical traffic mortality analysis.

It can also be extended to more advanced predictive analytics when additional traffic, environmental, road infrastructure, and accident-related information is available.
5. DATASET DESCRIPTION
The project uses a CSV dataset containing historical US traffic mortality information.

The dataset is expected to contain records describing traffic-related events, fatality measurements, geographical information, or other relevant numerical attributes.

The exact dataset schema depends on the CSV file supplied by the user.
Important Dataset Attributes
The current program automatically looks for the following types of information:
Attribute	Description
State	US state associated with the record
Year	Year associated with the traffic record
Fatalities	Number of traffic fatalities
Deaths	Recorded traffic deaths
Traffic Deaths	Traffic-related mortality measurements
Numerical Features	Numerical variables available for statistical and predictive analysis


Important: These are recognized column names and categories, not a guarantee that every attribute exists in the actual dataset.
Dataset Requirements
The dataset should ideally contain:
- A state or geographical column.
- A year or date column.
- A numerical traffic fatality column.
- Additional numerical attributes for machine learning.
The more relevant information available, the more comprehensive the analysis can become.
6. SYSTEM ARCHITECTURE
The proposed system follows a sequential data analytics architecture.














Architecture Workflow
Step 1: Data Collection

Historical traffic mortality data is loaded from CSV files.

↓

Step 2: Data Preprocessing

The dataset is cleaned, standardized, and prepared for analysis.

↓

Step 3: Exploratory Data Analysis

The system examines distributions, missing values, correlations, and outliers.

↓

Step 4: Geographical Analysis

Traffic fatalities are aggregated and compared across states.

↓

Step 5: Time Series Analysis

Historical fatality trends are examined using yearly aggregation.

↓

Step 6: Statistical Analysis

Descriptive statistical measurements are calculated.

↓

Step 7: Machine Learning

Random Forest Regression is trained using numerical features.

↓

Step 8: Model Evaluation

Predictions are compared with actual values.

↓

Step 9: Feature Importance

Important predictive variables are identified.

↓

Step 10: Interactive Dashboard

All available analytical findings are presented through an interactive dashboard.
7. DETAILED MODULE DESCRIPTION
MODULE 1: DATA COLLECTION
The first module is responsible for loading the historical traffic mortality dataset.

The system searches the project's raw data directory for CSV files.

Python Pandas is used to read the selected dataset.
Operations
1. Search for CSV files.
2. Select the dataset.
3. Load the dataset into a Pandas DataFrame.
4. Identify the number of records.
5. Identify the number of columns.
6. Display available column names.
Output
- Loaded dataset.
- Dataset dimensions.
- Available attributes.
Technology: Python, Pandas, OS module.
MODULE 2: DATA CLEANING AND PREPROCESSING
Raw datasets may contain duplicate records, inconsistent column names, missing values, and incorrectly formatted numerical attributes.

The preprocessing module prepares the dataset for subsequent analytical operations.
Operations
1. Column Standardization

Column names are converted into lowercase and spaces are replaced with underscores.

Example:

Traffic Deaths becomes traffic_deaths.

2. Duplicate Removal

Duplicate records are removed to reduce repeated observations.

3. Numerical Conversion

Columns containing numerical values stored as strings are converted into numeric formats where appropriate.

4. Missing Value Treatment

Numerical missing values are replaced with median values.

Categorical missing values are replaced with their most frequent values.

5. Cleaned Dataset Storage

The cleaned dataset is saved as:

cleaned_traffic_data.csv
Output
A standardized and cleaned dataset suitable for further analysis.
MODULE 3: DATASET INFORMATION
This module provides an overview of the processed dataset.
Operations
- Display dataset dimensions.
- Display column names.
- Display data types.
- Generate descriptive statistics.
- Calculate missing-value counts.
- Export dataset information.
Important Statistical Measurements
Measurement	Meaning
Count	Number of available observations
Mean	Average value
Standard Deviation	Data dispersion
Minimum	Lowest recorded value
Maximum	Highest recorded value
25%	First quartile
50%	Median
75%	Third quartile


Output
dataset_information.txt

dataset_preview.csv
MODULE 4: EXPLORATORY DATA ANALYSIS (EDA)
Exploratory Data Analysis is one of the most important components of the project.

It helps understand the structure, distribution, variability, and relationships within the traffic mortality dataset.
A. Missing Value Analysis
Identifies the distribution of missing values across dataset columns.

Visualization:
- Missing value bar chart.
B. Distribution Analysis
Examines the distribution of numerical variables.

Visualization:
- Histograms.
- Kernel Density Estimation (KDE).
C. Correlation Analysis
Identifies statistical relationships between numerical variables.

Visualization:
- Correlation heatmap.
D. Outlier Analysis
Examines unusual numerical observations.

Visualization:
- Boxplots.
Expected Benefits
- Understand data characteristics.
- Identify unusual observations.
- Examine numerical relationships.
- Identify variables requiring additional investigation.
MODULE 5: GEOGRAPHICAL ANALYSIS
This module investigates geographical differences in traffic fatalities across US states.

It groups records according to state and calculates total fatalities for each state.
Operations
1. Identify the state column.
2. Identify the fatality column.
3. Group records by state.
4. Calculate total fatalities.
5. Sort states according to fatality totals.
6. Identify the top 15 states.
Visualization
Horizontal bar chart showing the top 15 states by traffic fatalities.
Output
state_wise_fatalities.csv

top_15_states.png
Analytical Importance
Geographical analysis can help identify regions requiring further investigation.

For example, transportation authorities may use these findings to examine:
- Road infrastructure.
- Traffic exposure.
- Urban and rural road conditions.
- Road safety regulations.
- Emergency response systems.
However, a higher total number of fatalities does not automatically indicate a higher individual risk. Population, vehicle miles traveled, and traffic exposure should also be considered.
MODULE 6: TIME SERIES ANALYSIS
This module investigates historical traffic mortality trends.

The system groups fatality records according to year and calculates total fatalities for each year.
Operations
1. Detect the year column.
2. Identify the fatality column.
3. Group records by year.
4. Calculate yearly fatality totals.
5. Sort records chronologically.
6. Generate a yearly trend chart.
Visualization
Line chart representing yearly traffic fatalities.
Output
yearly_fatalities.csv

yearly_fatality_trend.png
Analytical Importance
Time series analysis helps identify:
- Historical increases in fatalities.
- Historical decreases in fatalities.
- Long-term mortality patterns.
- Periods requiring further investigation.
Important: The current implementation performs historical trend analysis, not future forecasting.
MODULE 7: STATISTICAL ANALYSIS
This module calculates descriptive statistical measurements for numerical dataset attributes.
Statistical Techniques
1. Mean

The arithmetic average of observations.
\[
Mean = \frac{\sum_{i=1}^{n}x_i}{n}
\]
2. Median

The middle value of an ordered dataset.

3. Standard Deviation

Measures how widely values are distributed around the mean.
\[
\sigma = \sqrt{\frac{\sum_{i=1}^{n}(x_i-\mu)^2}{n}}
\]
4. Variance

Measures the squared dispersion of observations.

5. Minimum and Maximum

Identify the smallest and largest observed values.

6. Skewness

Measures the asymmetry of a distribution.

7. Kurtosis

Measures the tail characteristics of a distribution.
Output
statistical_analysis.csv

This module provides a statistical foundation for understanding traffic mortality data.
MODULE 8: CORRELATION ANALYSIS
Correlation analysis examines relationships between numerical variables.

The project uses the Pearson correlation coefficient through Pandas.

The coefficient ranges between -1 and +1.
Correlation	Interpretation
+1	Perfect positive correlation
0	No linear correlation
-1	Perfect negative correlation


Formula
\[
r = \frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}
\]
Visualization
Correlation heatmap.
Output
correlation_matrix.csv

correlation_matrix.png
Importance
Correlation analysis helps identify numerical variables that move together.

However, correlation does not establish causation.
8. MACHINE LEARNING MODULE
The project implements a supervised machine learning approach using Random Forest Regression.

The objective is to estimate traffic fatality values using available numerical predictor variables.
8.1 Random Forest Regression
Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

Each tree is trained using sampled training observations and a subset of available features.

For regression, the final prediction is generally calculated as the average prediction of individual trees.
Why Random Forest?
- Captures nonlinear relationships.
- Handles complex numerical patterns.
- Combines multiple decision trees.
- Provides feature importance measurements.
- Reduces dependence on an individual decision tree.
8.2 Model Training Workflow
1. Identify the target variable.
2. Select numerical predictor variables.
3. Remove the target from the predictors.
4. Remove constant features.
5. Divide the dataset into training and testing subsets.
6. Apply missing-value imputation.
7. Apply feature scaling.
8. Train the Random Forest Regression model.
9. Generate predictions.
10. Evaluate model performance.
8.3 Training and Testing
The current implementation uses:
Parameter	Value
Training Data	80%
Testing Data	20%
Random State	42
Algorithm	Random Forest Regressor
Number of Trees	200


These are the settings used in the provided implementation.
9. MODEL EVALUATION
The model is evaluated using three performance measurements.
9.1 Mean Absolute Error (MAE)
MAE calculates the average absolute difference between actual and predicted values.
\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]
Lower MAE generally indicates better prediction accuracy.
9.2 Root Mean Squared Error (RMSE)
RMSE measures the square root of the average squared prediction error.
\[
RMSE =
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}
(y_i-\hat y_i)^2
}
\]
RMSE gives greater weight to larger prediction errors.
9.3 R-Squared Score
R² measures how well the model explains variation in the target variable.
\[
R^2 =
1-
\frac{\sum(y_i-\hat y_i)^2}
{\sum(y_i-\bar y)^2}
\]
An R² value closer to 1 generally indicates better explanatory performance.

An R² below zero indicates performance worse than predicting the test-set mean under this metric.
Model Evaluation Output
Metric	Purpose
MAE	Average absolute prediction error
RMSE	Penalizes larger prediction errors
R²	Measures explained variation


The actual values are generated after running the program on the supplied dataset.
10. FEATURE IMPORTANCE ANALYSIS
Feature importance identifies which numerical predictors contribute most to the Random Forest model's predictions.

The project extracts feature importance values from the trained Random Forest model.
Operations
1. Access the trained Random Forest estimator.
2. Extract feature importance scores.
3. Associate each score with its corresponding feature.
4. Sort features in descending order.
5. Identify the top 15 features.
6. Generate a feature importance visualization.
Output
feature_importance.csv

feature_importance.png
Importance
Feature importance can help researchers understand which variables the model relies on most when estimating traffic fatalities.

However, importance does not prove that a variable causes traffic fatalities. Correlated predictors can also influence the ranking.
11. INTERACTIVE DASHBOARD DEVELOPMENT
The dashboard is the final presentation layer of the project.

It combines important analytical findings into one interface.

The dashboard is developed using:
- HTML
- CSS
- JavaScript
- Plotly
- Python














Dashboard Components
11.1 Project Overview
Displays KPI cards such as:
- Total Records.
- Total Features.
- Numerical Features.
- Total Traffic Fatalities.
- Average Fatalities.
11.2 Dataset Information
Displays a preview of the processed dataset.

Users can search through the displayed records.
11.3 Yearly Fatality Trends
Displays a line chart of yearly traffic fatalities.
11.4 Geographical Analysis
Displays the top 15 states according to fatality totals.
11.5 Correlation Analysis
Displays a correlation heatmap.
11.6 Fatality Distribution
Displays the distribution of fatality values using histograms and boxplots.
11.7 Feature Relationship Analysis
Displays relationships between numerical variables.
11.8 Machine Learning Performance
Displays:
- MAE.
- RMSE.
- R² score.
11.9 Actual vs Predicted Analysis
Compares actual fatality values with model-generated predictions.
11.10 Feature Importance
Displays the most important numerical predictors identified by the Random Forest model.
11.11 Statistical Analysis
Displays descriptive statistical results in tabular format.
12. TECHNOLOGY STACK
The project uses the following technologies.
Technology	Purpose
Python	Main programming language
Pandas	Data manipulation
NumPy	Numerical computation
Matplotlib	Static visualization
Seaborn	Statistical visualization
Plotly	Interactive visualization
SciPy	Statistical operations
Scikit-learn	Machine learning
HTML	Dashboard structure
CSS	Dashboard styling
JavaScript	Interactive functionality
VS Code	Development environment


13. SOFTWARE AND HARDWARE REQUIREMENTS
Software Requirements
Component	Requirement
Operating System	Windows 10/11
Programming Language	Python 3.10 or later
IDE	Visual Studio Code
Data Processing	Pandas, NumPy
Visualization	Matplotlib, Seaborn, Plotly
Machine Learning	Scikit-learn
Statistical Analysis	SciPy
Browser	Chrome, Edge or Firefox


Hardware Requirements
These are suggested development requirements rather than strict minimums.
Component	Recommended
Processor	Intel Core i5 or equivalent
RAM	8 GB or higher
Storage	5 GB available space
Architecture	64-bit
Display	1920 × 1080


Larger datasets may require additional memory and processing capacity.
14. PROJECT DIRECTORY STRUCTURE
The proposed directory structure is:
Reducing Traffic Mortality in the USA/
│
├── data/
│   │
│   ├── raw/
│   │   └── traffic_mortality.csv
│   │
│   └── processed/
│       └── cleaned_traffic_data.csv
│
├── outputs/
│   │
│   ├── graphs/
│   │   ├── missing_values.png
│   │   ├── correlation_matrix.png
│   │   ├── top_15_states.png
│   │   ├── yearly_fatality_trend.png
│   │   ├── feature_importance.png
│   │   └── actual_vs_predicted.png
│   │
│   ├── reports/
│   │   ├── dataset_information.txt
│   │   ├── statistical_analysis.csv
│   │   ├── correlation_matrix.csv
│   │   ├── state_wise_fatalities.csv
│   │   ├── yearly_fatalities.csv
│   │   ├── model_performance.csv
│   │   ├── feature_importance.csv
│   │   └── project_summary.txt
│   │
│   └── dashboard/
│       └── traffic_mortality_dashboard.html
│
├── logs/
│   └── project.log
│
└── traffic_mortality.py

15. PROJECT EXECUTION WORKFLOW
The complete project is executed through a single Python program.
Execution Sequence
Step	Module	Expected Result
1	Data Collection	Load CSV dataset
2	Preprocessing	Clean dataset
3	Dataset Information	Generate dataset summary
4	EDA	Generate exploratory graphs
5	Geographical Analysis	Calculate state-wise fatalities
6	Time Series Analysis	Generate yearly trends
7	Statistical Analysis	Calculate descriptive statistics
8	Machine Learning	Train Random Forest model
9	Project Summary	Generate project report
10	Dashboard	Generate and open interactive HTML dashboard


Execution Command
python traffic_mortality.py

The dashboard is automatically opened after successful program execution.
16. EXPECTED PROJECT RESULTS
After successful execution, the project is expected to generate the following results.
Analysis	Expected Result
Data Collection	Successfully loaded traffic dataset
Preprocessing	Cleaned and standardized dataset
Dataset Analysis	Dataset structure and statistical summary
EDA	Distribution, correlation and outlier visualizations
Geographical Analysis	Top 15 states by fatalities
Time Series	Year-wise fatality trends
Statistical Analysis	Descriptive statistical measurements
Machine Learning	Predicted fatality values
Model Evaluation	MAE, RMSE and R²
Feature Importance	Ranked predictive variables
Dashboard	Interactive analytical dashboard


These are expected outputs, not measured findings. Actual results depend on the dataset.
17. PRACTICAL APPLICATIONS
The project can be useful in several areas.
1. Government Transportation Departments
Can use historical traffic mortality information to identify geographical areas requiring further road safety investigation.
2. Road Safety Organizations
Can study traffic mortality patterns and support evidence-based safety awareness initiatives.
3. Urban Planning Departments
Can use geographical and temporal information to support transportation planning.
4. Traffic Management Authorities
Can investigate patterns that may be associated with traffic mortality.
5. Academic Researchers
Can use the framework for research involving transportation analytics, statistical analysis, and predictive modeling.
6. Policy Development
Can provide historical analytical evidence to support road safety policy discussions.
18. LIMITATIONS OF THE CURRENT PROJECT
For academic and research purposes, it is important to acknowledge the following limitations.
1. The model depends on the availability and quality of the historical dataset.
2. The current machine learning implementation uses numerical features only.
3. The model does not currently include a dedicated classification module.
4. Historical yearly analysis is not equivalent to future forecasting.
5. Geographical analysis is based on absolute fatality totals rather than population-adjusted mortality rates.
6. The current implementation does not independently establish causal relationships.
7. The model uses a random train/test split, which may not be appropriate for evaluating future-year prediction.
8. Missing-value imputation currently occurs before the train/test split, which can introduce data leakage.
9. Random Forest feature importance can be affected by correlated variables and feature characteristics.
These limitations provide opportunities for further research and improvement.
19. FUTURE ENHANCEMENTS
The project can be extended into a more advanced M.Tech-level research implementation.

I recommend the following enhancements.
Enhancement	Description	Research Value
Multiple ML Algorithms	Compare Random Forest, XGBoost, Gradient Boosting and Decision Tree	High
Traffic Mortality Forecasting	Predict future fatality trends	High
State-Level Risk Analysis	Estimate state-level mortality rates	High
Deep Learning	Apply LSTM to suitable temporal data	High
Explainable AI	Use SHAP to explain individual predictions	Very High
Interactive State Map	Display state-level mortality geographically	High
Real-Time Data Integration	Integrate updated traffic-related datasets	High
Risk Classification	Classify geographical areas into risk categories	High
Model Comparison	Compare multiple models using consistent evaluation	Very High
Advanced Dashboard	Add filters, maps and model explanations	High


Particularly Recommended: Explainable AI
For an advanced research project, I strongly recommend incorporating:
- SHAP (SHapley Additive exPlanations).
- Permutation Feature Importance.
- Partial Dependence Plots.
These methods can help explain why a model generates particular predictions.

This would make the project more valuable from a research perspective because it would move beyond prediction toward model interpretability.
20. RESEARCH CONTRIBUTION
The project's research contribution can be described through the integration of multiple analytical approaches.
Contribution 1: Integrated Analytical Framework
Combines data preprocessing, exploratory analysis, statistical analysis, geographical analysis, and machine learning within a unified workflow.
Contribution 2: Geographical Traffic Mortality Assessment
Examines geographical variations in traffic fatalities across US states.
Contribution 3: Temporal Pattern Identification
Uses historical yearly information to investigate changes in traffic mortality.
Contribution 4: Predictive Analytics
Applies Random Forest Regression to estimate traffic fatality values using available numerical variables.
Contribution 5: Data-Driven Interpretability
Uses feature importance to examine which numerical predictors contribute most to the model's predictions.
Contribution 6: Interactive Information Presentation
Presents analytical findings through a user-friendly dashboard.
21. CONCLUSION
The project, Reducing Traffic Mortality in the USA, presents an integrated approach to understanding historical traffic mortality patterns through data analytics, statistical methods, machine learning, and interactive visualization.

The system begins with historical dataset collection and preprocessing, followed by exploratory data analysis to understand numerical distributions, missing values, correlations, and outliers.

Geographical analysis identifies differences in fatality totals across US states, while time series analysis examines historical changes in traffic mortality.

Statistical analysis provides descriptive measurements of the available numerical variables.

The project subsequently implements a Random Forest Regression model to estimate traffic fatality values and evaluates its performance using Mean Absolute Error, Root Mean Squared Error, and R².

Feature importance analysis provides additional insight into the numerical predictors used by the model.

Finally, an interactive dashboard combines the generated analytical results into a single interface, making the findings easier to understand and explore.

Overall, the project establishes a foundation for data-driven traffic mortality research and can be extended through advanced machine learning, time series forecasting, geographical risk assessment, and Explainable Artificial Intelligence.
22. SUGGESTED PROJECT ABSTRACT
The following abstract can be used as the starting point for your project report or academic documentation.
Road traffic fatalities represent a significant public safety challenge, resulting in substantial human, social, and economic consequences. Understanding the patterns and factors associated with traffic mortality is essential for developing effective road safety strategies. This project, titled "Reducing Traffic Mortality in the USA," proposes an integrated data analytics and machine learning framework for analyzing historical traffic mortality information across the United States.

The proposed system employs Python-based data analytics techniques to collect, preprocess, and analyze historical traffic mortality datasets. Exploratory Data Analysis is performed to investigate numerical distributions, missing values, correlations, and potential outliers. Geographical analysis is used to examine state-wise traffic fatality patterns, while time series analysis investigates historical changes in mortality trends. Descriptive statistical techniques are applied to understand the characteristics and variability of the dataset.

Furthermore, a Random Forest Regression algorithm is implemented to estimate traffic fatality values using available numerical predictor variables. Model performance is evaluated using Mean Absolute Error, Root Mean Squared Error, and the R-squared coefficient. Feature importance analysis is also conducted to identify the numerical variables that contribute most to model predictions.

To improve the accessibility and interpretation of analytical findings, an interactive dashboard is developed using HTML, CSS, JavaScript, and Plotly. The dashboard presents key performance indicators, geographical comparisons, yearly trends, statistical summaries, correlation analysis, and machine learning evaluation results.

The proposed framework provides a comprehensive foundation for historical traffic mortality analysis and predictive modeling. It can support researchers, transportation authorities, and road safety organizations in understanding traffic mortality patterns and identifying areas requiring further investigation. Future extensions may incorporate advanced forecasting techniques, geographical risk assessment, and Explainable Artificial Intelligence to improve predictive reliability and analytical interpretability.

