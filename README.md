# California House Price Prediction



A Machine Learning regression project that predicts median house values in California using demographic, geographic, and housing-related features.



## 1. Project Overview



The objective of this project is to build a complete machine learning pipeline that estimates California housing prices.



The project covers:

- Data exploration and visualization

- Handling missing values

- Stratified train-test splitting

- Categorical feature encoding

- Feature scaling

- Scikit-learn preprocessing pipelines

- Regression model comparison

- Model evaluation

- Saving trained models and generating predictions



## 2. Dataset



The dataset contains 20,640 records and 10 columns.



**Target variable:** `median_house_value`



Features include:

- Longitude and latitude

- Housing median age

- Total rooms and bedrooms

- Population and households

- Median income

- Ocean proximity



There are 207 missing values in `total_bedrooms`, handled through median imputation.



## 3. Technologies Used



- Python

- NumPy

- Pandas

- Scikit-learn

- Matplotlib

- Seaborn

- Joblib

- Jupyter Notebook



## 4. Machine Learning Workflow



1. Load and inspect the housing dataset.

2. Explore distributions, correlations, and geographic patterns.

3. Create income categories for stratified sampling.

4. Split the data into training and testing sets.

5. Build numerical and categorical preprocessing pipelines.

6. Train and compare regression models using 10-fold cross-validation.

7. Select the best-performing model.

8. Evaluate the selected model on the held-out test set.

9. Save the model and generate predictions.



## 5. Models Compared



| Model | Cross-validation RMSE |

|---|---:|

| Linear Regression | $69,204.32 |

| Decision Tree | $69,072.81 |

| Random Forest | $49,397.56 |



Random Forest achieved the lowest cross-validation RMSE and was selected as the final model.



## 6. Model Evaluation



The selected Random Forest model was evaluated on 4,128 held-out test records.



| Metric | Result |

|---|---:|

| Mean Absolute Error (MAE) | $30,929.48 |

| Root Mean Squared Error (RMSE) | $47,197.67 |

| R² Score | 0.8291 |



The R² score indicates that the model explains approximately 82.91% of the variance in the test-set target values.



**Note:** R² is not classification accuracy. These are regression evaluation metrics.



## 7. Project Structure



```text

California-House-Price-Prediction/

â”œâ”€â”€ data/

â”‚   â””â”€â”€ housing.csv

â”œâ”€â”€ models/

â”œâ”€â”€ notebooks/

â”œâ”€â”€ reports/

â”‚   â”œâ”€â”€ evaluation_metrics.json

â”‚   â”œâ”€â”€ model_comparison.json

â”‚   â””â”€â”€ training_summary.json

â”œâ”€â”€ src/

â”‚   â””â”€â”€ main.py

â”œâ”€â”€ requirements.txt

â”œâ”€â”€ .gitignore

â””â”€â”€ README.md

```



## 8. Installation



Clone the repository:



```bash

git clone https://github.com/digambarkoli2004-art/California-House-Price-Prediction.git

cd California-House-Price-Prediction

```



Create a virtual environment:



```bash

python -m venv .venv

```



Activate it in Windows PowerShell:



```powershell

.\.venv\Scripts\Activate.ps1

```



Install dependencies:



```bash

pip install -r requirements.txt

```



## 9. Run the Project



Train and compare models:



```bash

python src/main.py train

```



Evaluate the selected model:



```bash

python src/main.py evaluate

```



Generate predictions:



```bash

python src/main.py predict --input path/to/input.csv

```



The input CSV should contain the required feature columns. If it contains `median_house_value`, the prediction script removes that target column before generating predictions.



## 10. Generated Outputs



- `models/best_model.joblib` - Selected trained model and preprocessing pipeline.

- `reports/model_comparison.json` - Cross-validation comparison results.

- `reports/training_summary.json` - Training information.

- `reports/evaluation_metrics.json` - Test-set evaluation metrics.

- `predictions.csv` - Generated predictions.



Generated model artifacts and prediction files are excluded from Git tracking by default.



## 11. Limitations



- The model is trained on a historical California housing dataset.

- Housing prices and market conditions can change over time.

- The dataset contains a target-value ceiling around $500,001, which may limit predictions for expensive properties.

- Model performance on this dataset does not guarantee performance on current real-world housing markets.



## 12. Future Improvements



- Hyperparameter tuning for Random Forest.

- Feature importance analysis.

- Interactive prediction interface.

- Additional regression algorithms.

- Improved validation on newer housing data.

- Model monitoring and retraining.



---



**Project Type:** Supervised Machine Learning | Regression



**Status:** Core training, model comparison, evaluation, and prediction pipeline implemented.



