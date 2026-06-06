# Steam reviews classification

## Setup

```bash
python3 -m venv venv

source venv/bin/activate

pip install -r requirements.txt
```

## Run data collection

```bash
python3 scripts/collect_data.py
```

## Train model

```bash
python3 scripts/train_model.py
```

## Evaluate model
```bash
python3 scripts/evaluate_model.py
```
