FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY ce_img_caption_app.py ce_img_caption_app.py

# Preload Hugging Face models (optional, speeds up startup)
RUN python -c "from transformers import AutoProcessor, BlipForConditionalGeneration; \
AutoProcessor.from_pretrained('Salesforce/blip-image-captioning-base'); \
BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-base')"

EXPOSE 7860
ENV GRADIO_SERVER_NAME="0.0.0.0"

CMD ["python", "ce_img_caption_app.py"]