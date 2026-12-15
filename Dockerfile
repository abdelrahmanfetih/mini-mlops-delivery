FROM python:3.12.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY train_model.py track_model.py app.py test_app.py SHA256SUMS ./

RUN sha256sum -c SHA256SUMS && python track_model.py

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
