# Customer Churn Prediction

Predict customer churn using machine learning.

## Project structure

```
data/
  raw/          # Original, immutable data
  processed/    # Cleaned and transformed data
notebooks/      # Exploratory analysis and experiments
src/            # Source code (data loading, features, models)
tests/          # Unit and integration tests
reports/        # Generated reports and figures
models/         # Trained model artifacts
```

## Getting started

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run tests
pytest

# Train the model
python -m src.train
```

## License

TBD
