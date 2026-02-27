# MLOps Task 0

## Local Run

Install dependencies:
pip install -r requirements.txt

Run:
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log

## Docker

Build:
docker build -t mlops-task .

Run:
docker run --rm mlops-task