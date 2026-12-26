install:
	pip install -r requirements.txt
train:
	python -m src.train
test:
	python -m pytest -q tests
serve:
	uvicorn api.main:app --reload
simulate:
	python -m src.simulate_stream
drift-demo:
	python -m src.simulate_stream --inject-drift
docker:
	docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
data:
	curl -L -o data/creditcard.csv https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv
