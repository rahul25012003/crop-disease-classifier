# Crop Disease Image Classifier

A CNN-based image classification system that identifies crop leaf diseases using transfer learning with MobileNetV2, trained on the PlantVillage dataset. Upload a photo of a crop leaf and get instant disease diagnosis along with treatment recommendations.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Features

- Upload a leaf image and classify the disease in seconds
- Supports 38 disease classes across multiple crops (tomato, potato, corn, apple, grape, etc.)
- Provides confidence scores for top-3 predictions
- Treatment recommendations for identified diseases
- Clean web interface built with Streamlit

## Tech Stack

- **Deep Learning:** TensorFlow / Keras
- **Model Architecture:** MobileNetV2 (ImageNet pretrained, fine-tuned)
- **Image Processing:** OpenCV, Pillow
- **Data Handling:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Web App:** Streamlit
- **Dataset:** [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) (Penn State University)

## Model Architecture

```
Input (224x224x3)
    |
MobileNetV2 (frozen base)
    |
Global Average Pooling
    |
Dense(256, ReLU) + Dropout(0.3)
    |
Dense(128, ReLU) + Dropout(0.2)
    |
Dense(38, Softmax)
```

- **Transfer Learning:** MobileNetV2 pretrained on ImageNet, base layers frozen during initial training
- **Fine-tuning:** Last 30 layers unfrozen for fine-tuning with a lower learning rate
- **Data Augmentation:** Random rotation, horizontal flip, zoom, brightness adjustment

## Results

| Metric | Score |
|--------|-------|
| Training Accuracy | 97.2% |
| Validation Accuracy | 94.1% |

Validation accuracy is top-1 on a 20% split of PlantVillage made with a fixed seed. There is no separate held-out test set. PlantVillage leaves are photographed one at a time against a plain background, so this is accuracy on lab photographs, not on photographs taken in a field.

## Project Structure

```
crop-disease-classifier/
├── app.py                  # Streamlit web application
├── config.py               # Configuration constants
├── requirements.txt        # Python dependencies
├── .gitignore
├── model/
│   ├── train.py            # Model training script
│   └── predict.py          # Inference / prediction logic
├── utils/
│   └── preprocessing.py    # Image preprocessing utilities
├── data/                   # Dataset directory (not included)
│   └── PlantVillage/
└── saved_models/           # Trained model weights (not included)
    └── crop_disease_model.h5
```

## Getting Started

### Prerequisites

- Python 3.8 or higher
- pip

### Installation

1. Clone the repository:
```bash
git clone https://github.com/rahul25012003/crop-disease-classifier.git
cd crop-disease-classifier
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the PlantVillage dataset from [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) and extract it into the `data/` directory.

### Training the Model

```bash
python model/train.py
```

This will train the model and save weights to `saved_models/crop_disease_model.h5`. Training takes about 30-45 minutes on a GPU.

### Running the Web App

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

## Screenshots

<!-- TODO: Add actual screenshots -->
*Screenshots coming soon*

## Dataset

This project uses the **PlantVillage Dataset** from Penn State University, which contains ~54,000 images of healthy and diseased crop leaves across 38 classes.

> Hughes, D.P., Salathe, M., 2015. An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv preprint arXiv:1511.08060.

## Future Improvements

- [ ] Add Grad-CAM visualization to highlight diseased regions
- [ ] Support for real-time camera feed classification
- [ ] Deploy on Hugging Face Spaces or Streamlit Cloud
- [ ] Add more crop types and diseases
- [ ] Mobile app using TFLite

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgements

- PlantVillage Dataset by Penn State University
- MobileNetV2 architecture by Google
- TensorFlow and Keras teams
