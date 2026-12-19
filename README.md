# House Price Prediction

A regression project that compares Linear Regression with a Random Forest model and provides a small Streamlit interface for exploring predictions.

## Project workflow

- Load the California Housing dataset from scikit-learn.
- Split the data into training, validation, and test sets.
- Train Linear Regression and Random Forest models.
- Select a model using validation RMSE.
- Evaluate the selected model on the held-out test set.
- Save the trained model and evaluation metrics.
- Use Streamlit to enter feature values and view a prediction.

## Dataset

The project uses the [California Housing dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html). It contains 20,640 records with eight numeric features. The target, `MedHouseVal`, is measured in units of $100,000.

The data is based on the 1990 U.S. Census and represents California block groups, not individual current property listings. It is suitable for an educational regression exercise, not current property valuation or financial decisions.

## Requirements

Python 3.10 or later is recommended.

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Train and evaluate

```bash
python train_model.py
```

The script downloads and caches the dataset if needed, compares the models, evaluates the selected model, and saves the model and metrics under `artifacts/`.

## Run the app

```bash
streamlit run app.py
```

The app uses the model artifacts created by the training script.

## Tests

```bash
python -m unittest discover -s tests -v
```

The unit tests use small in-memory inputs and do not download the dataset.

## Metrics

- **MAE:** average absolute prediction error.
- **RMSE:** prediction error metric that gives more weight to larger errors.
- **R²:** compares model predictions with a baseline that predicts the test-set mean.

Run the training script before reporting any performance figures. Results should be taken from the generated metrics file.

## Possible improvements

- Add cross-validation and hyperparameter tuning.
- Compare with a DummyRegressor baseline.
- Analyse residuals and prediction errors by region.
- Record dataset and model versions.
