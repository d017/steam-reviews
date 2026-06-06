# Steam reviews classification

## Setup

Creating venv and installing dependencies

```bash
python3 -m venv venv

source venv/bin/activate

pip install -r requirements.txt
```

## Run data collection

Games list is configured through `/config/games.yaml`

Collected data is saved to `/data/raw/*.csv`

```bash
python3 scripts/collect_data.py
```

## Train model

Trains models on all data available in `/data/raw/*.csv`

Models are saved to `/models/*.pkl`

```bash
python3 scripts/train_model.py
```

## Evaluate model

Precision, recall, F1 score for classes, confusion matrix

ROC curve is saved to `/reports/figures`

```bash
python3 scripts/evaluate_model.py
```

## App preview

**App is avaiable [here](https://steam-reviews-hiuaxz4abvydnh4sukrsap.streamlit.app/)**