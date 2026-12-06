# INFO 6147 – Traffic Sign Classifier

A deep learning project in PyTorch that recognizes **43 types of road signs** from photos, such as stop, yield, speed limits and warning signs.
It compares a simple **Softmax** model with a small **CNN**, and includes an app that shows my CNN's answer side by side with **Google Gemini (an LLM)**.

## Dataset
German Traffic Sign Recognition Benchmark (GTSRB), loaded from Hugging Face:
https://huggingface.co/datasets/tanganke/gtsrb

- **Train split:** 26,640 photos (used for training)
- **Test split:** 12,630 photos (3,000 used as the validation quiz, never seen during training)
- Every photo is resized to 32 x 32 pixels in colour.

## Models
| Model | What it does |
|---|---|
| **Softmax** | One linear layer. Looks at every pixel and gives a score for each of the 43 signs. |
| **CNN** | Two convolution layers with ReLU and max pooling, then one linear layer. Looks for shapes (edges, circles, numbers) instead of single pixels. |

Both models are trained with the same loop: CrossEntropyLoss, the Adam optimizer (learning rate 0.001), batch size 64, and 15 epochs.

## Results
| Model | Validation accuracy |
|---|---|
| Softmax | 80.6 % |
| CNN | 87.0 % |

Validation accuracy is measured on 3,000 photos from the separate test split, which the models never saw during training.

## The app
The app runs on your own computer in the browser. You upload a sign photo and it shows:
- **My CNN's answer** and how confident it is
- **Gemini's answer** for the same photo, and whether the two agree
- A **Driving Assistant** that explains what the sign means for drivers
- **"Not sure"** if my CNN is less than 60% confident, instead of a confident wrong answer

## Files
| File | What it is |
|---|---|
| `Traffic_Sign_Classifier.ipynb` | Training notebook (run in Google Colab). Trains both models and saves the CNN. |
| `traffic_sign_cnn.pth` | The trained CNN weights, used by the app. |
| `app.py` | The app. |
| `requirements.txt` | The libraries the app needs. |
| `logo.png` | The app logo. |
| `test_signs/` | 50 photos from the test split for trying the app. The correct answer is in each file name. |

## How to run the app
1. Download or clone this repository.
2. Open a terminal in the project folder and install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Optional, for the Gemini comparison: get a free API key from https://aistudio.google.com/apikey and save it alone in a text file called `gemini_key.txt` in the project folder. Without a key, the app still works with my CNN only.
4. Start the app:
   ```
   python app.py
   ```
   It opens in your browser at http://127.0.0.1:7860
5. Try it with photos from the `test_signs` folder.

## What I learned
- The CNN is more accurate than the Softmax model because it looks at shapes, not single pixels.
- The model works well on photos like its training photos, but struggles with clean internet pictures and signs it never learned. This is called a **domain gap**: a model is only as good as the data it learned from.
- My CNN runs fully on the computer and needs no internet. Gemini needs internet and sends the photo to Google, but it was trained on far more images.
