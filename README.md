
# Animal Shelter Outcome Prediction

A machine learning project that analyses animal shelter intake data and predicts animal outcomes using supervised classification algorithms.

## Project Overview

This project uses the **Animal Shelter Intakes and Outcomes** dataset from Long Beach, California. It explores shelter intake patterns and develops machine learning models to predict one of seven outcomes:

- Adoption
- Rescue
- Euthanasia
- Transfer
- Return to Owner
- Died
- Other

## Machine Learning Models

Three classification algorithms were implemented and compared:

- Logistic Regression
- Decision Tree
- Random Forest

Models were trained using Scikit-learn pipelines and hyperparameter tuning through 5-fold stratified cross-validation.

Performance was evaluated using Accuracy, Macro Precision, Macro Recall, Macro F1-score, and Macro ROC-AUC.

**Random Forest achieved the best overall performance.**

## Streamlit Application

The interactive application includes:

- **Dashboard:** Key statistics and data visualisations.
- **Data Exploration:** Dataset overview, missing values, correlations and duplicate detection.
- **Data Preprocessing:** Missing value handling, duplicate management, data type conversion and categorical transformations.
- **Models Training:** Explanations of the selected algorithms and model comparison.
- **Models Evaluation:** Confusion matrices, performance metrics and class-level analysis.

## Libraries Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- Streamlit
- Joblib

## Installation and Usage

1. Clone the repository:

   ```bash
   git clone https://github.com/wushuyuli/animal-shelter-ml-coursework
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit application:

   ```bash
   streamlit run app/app.py
   ```

## Dataset Source

[Animal Shelter Intakes and Outcomes – City of Long Beach Open Data](https://data.longbeach.gov/explore/dataset/animal-shelter-intakes-and-outcomes/)


## URL

https://animal-shelter-ml-coursework-fws3tuiwcsacyzeascvv7g.streamlit.app/
