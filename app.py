import gradio as gr
import torch
from facenet_pytorch import MTCNN
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import resnet34

# Параметры вырезания лица. Должны совпадать с clean_data.py,
# чтобы сеть видела то же, на чём обучалась.
OUT_SIZE = 256     # размер вырезанного лица (квадрат)
MIN_PROB = 0.95    # минимальная уверенность MTCNN, что это лицо
MIN_FACE = 80      # минимальный размер лица в пикселях
CROP_SCALE = 1.4   # во сколько раз вырезаемый квадрат больше рамки лица
MAX_SIDE = 1600    # слишком большие фото уменьшаем


def crop_face(img, box):
    """Вырезает квадрат вокруг лица и приводит его к размеру OUT_SIZE."""
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * CROP_SCALE
    side = min(side, img.width, img.height)

    # Сдвигаем квадрат внутрь фотографии, чтобы не было чёрных полос
    left = min(max(center_x - side / 2, 0), img.width - side)
    top = min(max(center_y - side / 2, 0), img.height - side)

    face = img.crop((left, top, left + side, top + side))
    return face.resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS)


def extract_face(image):
    """Находит на фото самое крупное лицо и вырезает его.
    Если подходящего лица нет, возвращает None.
    """
    image = ImageOps.exif_transpose(image).convert('RGB')
    image.thumbnail((MAX_SIDE, MAX_SIDE))

    boxes, probs = mtcnn.detect(image)
    if boxes is None:  # лиц нет
        return None

    # Оставляем только уверенно найденные и не слишком мелкие лица
    candidates = []
    for box, prob in zip(boxes, probs):
        width = box[2] - box[0]
        height = box[3] - box[1]
        if prob >= MIN_PROB and min(width, height) >= MIN_FACE:
            candidates.append(box)
    if not candidates:
        return None

    # Если лиц несколько, берём самое крупное
    biggest = max(candidates, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return crop_face(image, biggest)


def image_classifier(image):
    if image is None:
        raise gr.Error('Загрузите фотографию.')

    # Вырезаем лицо из исходного изображения
    face = extract_face(image)
    if face is None:
        raise gr.Error('На фотографии не найдено подходящее лицо.')

    # Готовим данные
    inputs = transform(face)
    inputs = inputs.unsqueeze(0)

    # Пропускаем данные через модель
    with torch.no_grad():
        outputs = model(inputs)

    # Ставим метки и вероятности. Сначала оставляем только выходы
    # наших классов, потом считаем softmax, чтобы вероятности давали в сумме 1.
    predictions = torch.nn.functional.softmax(outputs[0][:len(labels)], dim=0)
    result = {labels[i]: p.item() for i, p in enumerate(predictions)}

    # Возвращаем и результат, и вырезанное лицо, чтобы видеть, что получила сеть
    return result, face


# Модель для поиска лиц (веса скачиваются при первом запуске)
mtcnn = MTCNN(keep_all=True, device='cpu')

# Загружаем модель классификации
model = resnet34()
state = torch.load('model.pth', map_location=torch.device('cpu'),
                   weights_only=True)
model.load_state_dict(state)
model.eval()

# Преобразования над вырезанным лицом (те же, что при обучении)
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Названия классов строго в алфавитном порядке
labels = [
    "Anya Taylor Joy",
    "Johnny Depp",
    "Sean Connery"
]

# Добавляем виджеты в интерфейс
img_widget = gr.Image(image_mode='RGB', type='pil')
app = gr.Interface(fn=image_classifier, inputs=img_widget,
                   outputs=['label', gr.Image(label='Найденное лицо')],
                   flagging_mode='never')

# Запускаем приложение
app.launch(share=True)