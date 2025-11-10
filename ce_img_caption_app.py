import gradio as gr
import numpy as np
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration
import requests
from kokoro import KPipeline

#load pretraind model
processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")


# Initialize Kokoro pipeline (American English)
pipeline = KPipeline(lang_code="a")
# Define voices (you can list more voices from VOICES.md)
voices = ["af_heart", "af_bella", "am_michael", "bf_emma"]

def caption_and_tts(input_image: np.ndarray, input_prompt: str, max_length: int, min_length: int, voice: str):
    ''' generate image caption and speak it using Kokoro '''
    # Convert numpy array to PIL Image and convert to RGB
    raw_image = Image.fromarray(input_image).convert('RGB')
    
    # Process the image
    if(input_prompt):
        inputs = processor(images=raw_image,text=input_prompt, return_tensors="pt")
    else:
        inputs = processor(images=raw_image, return_tensors="pt")

    # Generate a caption for the image
    outputs = model.generate(**inputs, max_length=max_length, min_length=min_length)
    # Decode the generated tokens to text and store it into `caption`
    caption = processor.decode(outputs[0], skip_special_tokens=True)

    # Generate speech from caption
    generator = pipeline(caption, voice=voice, speed=1.0)
    for graphemes, phonemes, audio in generator:
        sr = 24000
        audio_output = (sr, np.array(audio, dtype=np.float32))
        break

    return caption, audio_output    

     

iface = gr.Interface(
    fn=caption_and_tts, 
    inputs=[
        gr.Image(label="Upload an Image"), 
        gr.Textbox(placeholder="e.g. 'a nice picture of'", label="Make the Model continue a prompt (optional)"),
        gr.Slider(20, 50, value=35, step=5, label="max length of caption"),
        gr.Slider(5, 20, value=5, step=5, label="min length of caption"),
        gr.Dropdown(voices, label="Select a voice", value="af_heart")
        ],
    outputs=[
        gr.Textbox(label="Generated Caption"),
        gr.Audio(label="Generated Speech", autoplay=True,  type="numpy")
    ],
    title="Image Captioning and Kokoro TTS",
    description=("This is a simple web app for generating captions for images using a trained BLIP model." 
        "As an additional feature it can speak the caption using Kokoro model for TTS conversion." 
        "Keep in mind that the implemented model does not answer questions about the picture or gives a detailed description of them." 
        "An app with a feature like this could be used to automaticly generate hundrets of captions for all your private photos so they can be found easily." 
        "The TTS feature improves accessibility by providing audio description to visual impaired users, for example in articles."),
    article="Check out how to build image captioning app on your own with IBM Skills Network --> https://catalog.skills.network/catalog_item/3067",
    flagging_mode="never"
)

iface.launch(server_name="0.0.0.0", server_port=7860)