"""
INFO 6147 - Traffic Sign Classifier App
Runs on your own computer.

Put these 3 files in the same folder:
    app.py
    traffic_sign_cnn.pth   (the saved model from the training notebook)
    logo.png

Then open a terminal in that folder and run:
    pip install -r requirements.txt
    (for Gemini: put your key alone in a text file called gemini_key.txt in this folder)
    python app.py

The Gemini key is free from Google AI Studio: https://aistudio.google.com/apikey
Without a key, the app still works, but only ymy CNN answers.

The app opens in your browser at http://127.0.0.1:7860
Press Ctrl + C in the terminal to stop it.
"""

import os
import re
import time
import base64
import torch
import gradio as gr
from PIL import Image
from torchvision import transforms
from google import genai

# work from the folder this file is in, so it always finds the model and logo
os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ============ Step 1: Load the trained CNN ============
class CNN(torch.nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = torch.nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = torch.nn.MaxPool2d(2)
        self.linear = torch.nn.Linear(32*8*8, 43)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 32*8*8)
        pred = self.linear(x)
        return pred

model = CNN()
model.load_state_dict(torch.load('traffic_sign_cnn.pth', map_location='cpu'))   # load the trained weights
model.eval()                                                 # switch to prediction mode

# same photo preparation as in training: 32x32, colour, numbers
transform = transforms.Compose([transforms.Resize((32, 32)),
                                transforms.ToTensor()])


# ============ Step 2: The 43 signs and what they mean for drivers ============
signs = [
    ("Speed limit 20 km/h", "Do not drive faster than 20 km/h. Slow down and watch for people nearby."),
    ("Speed limit 30 km/h", "Do not drive faster than 30 km/h. This is common near schools and homes."),
    ("Speed limit 50 km/h", "Do not drive faster than 50 km/h. This is a normal city speed limit."),
    ("Speed limit 60 km/h", "Do not drive faster than 60 km/h."),
    ("Speed limit 70 km/h", "Do not drive faster than 70 km/h."),
    ("Speed limit 80 km/h", "Do not drive faster than 80 km/h."),
    ("End of 80 km/h limit", "The 80 km/h limit is over. Follow the normal speed limit for this road."),
    ("Speed limit 100 km/h", "Do not drive faster than 100 km/h."),
    ("Speed limit 120 km/h", "Do not drive faster than 120 km/h."),
    ("No passing", "Do not pass other vehicles. Stay behind the car in front of you."),
    ("No passing for trucks", "Heavy trucks must not pass other vehicles here."),
    ("Intersection ahead", "An intersection is coming. You have the right of way at the next one, but still drive carefully."),
    ("Priority road", "You are on the main road. Traffic from side roads must give way to you."),
    ("Yield", "Slow down and be ready to stop. Let other vehicles and people go first."),
    ("Stop", "Come to a full stop. Look both ways, and go only when the road is clear."),
    ("No vehicles", "No vehicles are allowed to enter this road."),
    ("No trucks", "Heavy trucks are not allowed on this road."),
    ("No entry", "Do not enter. This is usually a one-way road coming toward you."),
    ("General caution", "Danger ahead. Slow down and pay extra attention."),
    ("Dangerous curve left", "A sharp curve to the left is coming. Slow down before the curve."),
    ("Dangerous curve right", "A sharp curve to the right is coming. Slow down before the curve."),
    ("Double curve", "Two curves are coming, one after the other. Slow down and keep control."),
    ("Bumpy road", "The road is rough ahead. Slow down to keep control of your car."),
    ("Slippery road", "The road may be slippery. Slow down and avoid sudden braking or turning."),
    ("Road narrows", "The road gets narrower ahead. Be ready to merge and give space."),
    ("Road work", "Construction ahead. Slow down and watch for workers and machines."),
    ("Traffic lights ahead", "Traffic lights are coming. Be ready to stop."),
    ("Pedestrians", "People may be crossing. Slow down and be ready to stop for them."),
    ("Children crossing", "Children may be crossing, often near a school. Slow down and be very careful."),
    ("Bicycles crossing", "Cyclists may cross or ride here. Give them space."),
    ("Ice or snow", "The road may be icy or snowy. Drive slowly and keep a long distance."),
    ("Wild animals", "Animals such as deer may cross the road. Slow down, especially at night."),
    ("End of all limits", "The earlier speed and passing limits are over. Follow the normal road rules."),
    ("Turn right ahead", "You must turn right ahead."),
    ("Turn left ahead", "You must turn left ahead."),
    ("Ahead only", "You must go straight. Do not turn."),
    ("Straight or right", "You must go straight or turn right. Do not turn left."),
    ("Straight or left", "You must go straight or turn left. Do not turn right."),
    ("Keep right", "Keep to the right side of the sign or obstacle."),
    ("Keep left", "Keep to the left side of the sign or obstacle."),
    ("Roundabout", "A roundabout is ahead. Slow down, give way to traffic already inside, and drive around it."),
    ("End of no passing", "The no-passing zone is over. You may pass when it is safe."),
    ("End of no passing for trucks", "Trucks may now pass other vehicles when it is safe."),
]


# ============ Step 3: Gemini, the LLM we compare my CNN with ============
GEMINI_MODEL = "gemini-3.5-flash"

# the key comes from the GEMINI_API_KEY setting, or from a file called gemini_key.txt in this folder
key = os.environ.get("GEMINI_API_KEY")
if not key and os.path.exists("gemini_key.txt"):
    key = open("gemini_key.txt").read().strip()

try:
    client = genai.Client(api_key=key)
except Exception:
    client = None                 # no key: the app still works with the CNN only

# give Gemini the same 43 choices as my CNN, so the comparison is fair
sign_list = "\n".join(f"{i}: {name}" for i, (name, meaning) in enumerate(signs))
prompt = ("This is a photo of a traffic sign from Germany. Which of these 43 signs is it?\n"
          + sign_list + "\nReply with the number only.")

def ask_gemini(image):
    if client is None:
        return None, "No API key found."
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=[image, prompt])
        number = int(re.search(r"\d+", response.text).group())    # take the number from the reply
        if number < 0 or number > 42:
            return None, "Gemini gave an answer outside the 43 signs."
        return number, None
    except Exception as error:
        return None, "Gemini could not answer: " + str(error)[:80]


# ============ Step 4: The prediction function ============
def result_box(name, confidence, meaning, gemini_text, verdict=""):
    return f'''
    <div class="compare">
        <div class="result">
            <div class="label">My CNN</div>
            <div class="sign">{name}</div>
            <div class="conf">Confidence: {confidence:.0f}%</div>
        </div>
        <div class="gemini">
            <div class="label">✨ Gemini (LLM)</div>
            <div class="sign">{gemini_text}</div>
        </div>
    </div>
    <div class="verdict">{verdict}</div>
    <div class="assistant">
        <div class="label">🤖 Driving Assistant</div>
        <div class="text">{meaning}</div>
    </div>'''

def identify(image):
    if image is None:
        yield "<p class='hint'>Please upload a traffic sign photo first.</p>"
        return
    # put see-through (transparent) pictures on a white background
    background = Image.new("RGB", image.size, "white")
    background.paste(image, mask=image.convert("RGBA"))
    x = transform(background).unsqueeze(0)                   # make it 1 x 3 x 32 x 32
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]       # 43 percentages
    confidence, index = probs.max(0)                    # the highest one wins
    cnn_index = index.item()
    name, meaning = signs[cnn_index]

    # if the model is not sure, say so instead of guessing
    if confidence.item() < 0.6:
        name = "Not sure"
        meaning = ("I don't recognize this sign. It may not be one of the 43 signs I learned, "
                   "or the photo may need to be cropped closer around the sign.")

    # type the meaning out slowly, like an AI assistant
    for i in range(0, len(meaning) + 1, 3):
        yield result_box(name, confidence.item() * 100, meaning[:i] + "▌", "Thinking...")
        time.sleep(0.03)

    # ask Gemini the same question
    gemini_index, error = ask_gemini(background)
    if gemini_index is None:
        gemini_text, verdict = error, ""
    elif name == "Not sure":
        gemini_text, verdict = signs[gemini_index][0], "My CNN was not sure, so only Gemini gave an answer"
    elif gemini_index == cnn_index:
        gemini_text, verdict = signs[gemini_index][0], "✔ My CNN and Gemini agree"
    else:
        gemini_text, verdict = signs[gemini_index][0], "✘ My CNN and Gemini disagree"
    yield result_box(name, confidence.item() * 100, meaning, gemini_text, verdict)


# ============ Step 5: Build the app and launch it ============
# put the logo inside the page
logo = base64.b64encode(open('logo.png', 'rb').read()).decode()

header = f'''
<div class="header">
    <img src="data:image/png;base64,{logo}">
    <h1>INFO 6147</h1>
    <p>Traffic Sign Classifier · Deep Learning with PyTorch</p>
</div>'''

css = '''
.gradio-container {max-width: 900px !important; margin: auto !important;}
.header {text-align: center; padding: 10px 0 20px; border-bottom: 3px solid #d32f2f; margin-bottom: 10px;}
.header img {height: 90px; margin: auto;}
.header h1 {font-size: 34px; margin: 10px 0 0; color: var(--body-text-color);}
.header p {color: var(--body-text-color-subdued); margin: 4px 0 0;}
.label {font-size: 12px; text-transform: uppercase; letter-spacing: 1px; color: #888;}
.compare {display: flex; gap: 12px;}
.compare > div {flex: 1;}
.verdict {text-align: center; font-weight: bold; color: var(--body-text-color); margin-top: 10px;}
.result {background: white; border-left: 5px solid #d32f2f; border-radius: 10px; padding: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.08);}
.sign {font-size: 22px; font-weight: bold; color: #222; margin: 4px 0;}
.conf {color: #555;}
.assistant {background: #f5f5f5; border-radius: 10px; padding: 16px; margin-top: 14px;}
.text {font-size: 17px; color: #333; margin-top: 6px; line-height: 1.5;}
.gemini {background: white; border-left: 5px solid #4285f4; border-radius: 10px; padding: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.08);}
.hint {color: #888; text-align: center; padding: 40px 0;}
'''

with gr.Blocks() as app:
    gr.HTML(header)
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Upload a traffic sign", height=300)
            button = gr.Button("Identify sign", variant="primary")
        with gr.Column():
            output = gr.HTML("<p class='hint'>Your result will appear here.</p>")
    button.click(identify, inputs=image, outputs=output)

app.launch(inbrowser=True, css=css, theme=gr.themes.Soft(primary_hue="red"))
