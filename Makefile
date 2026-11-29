.PHONY: install data train test run docker
install: ; pip install -r requirements.txt
data:    ; python scripts/generate_data.py
train:   ; python scripts/train_models.py
test:    ; python -m pytest -q tests
run:     ; streamlit run app.py
docker:  ; docker build -t sap-mm-dashboard . && docker run -p 8501:8501 sap-mm-dashboard
