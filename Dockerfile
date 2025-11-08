FROM python:3.12

WORKDIR /app
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY ce_img_caption_app.py ce_img_caption_app.py

CMD ["python", "ce_img_caption_app.py"]