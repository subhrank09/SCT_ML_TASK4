import gradio as gr
import torch
from torchvision import transforms, models
from PIL import Image

gesture_classes = [
    '01_palm', '02_l', '03_fist', '04_fist_moved', '05_thumb',
    '06_index', '07_ok', '08_palm_moved', '09_c', '10_down'
]

def predict(image):
    if image is None:
        # Popup error with Gradio
        raise gr.Error("No image provided. Please upload OR capture (with camera icon) a hand gesture image.")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Cache/load model once for efficiency
    if not hasattr(predict, "model"):
        checkpoint = torch.load('gesture_model.pth', map_location=device)
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = torch.nn.Linear(model.last_channel, len(gesture_classes))
        model.load_state_dict(checkpoint['weights'])
        model.to(device).eval()
        predict.model = model

    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img_pil = Image.fromarray(image).convert('RGB')
    x = transform(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.nn.functional.softmax(predict.model(x), dim=1)
    conf, idx = probs.max(1)
    return {gesture_classes[idx]: float(conf)}

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(sources=['upload', 'webcam'], type='numpy', label='Hand Gesture Image'),
    outputs=gr.Label(num_top_classes=3, label='Prediction'),
    title='Hand Gesture Recognition',
    description='Upload an image of a hand gesture or use your webcam to classify the gesture. (If using webcam, click the camera icon before \"Submit/Predict\".)'
)

if __name__ == "__main__":
    iface.launch(share=True)
