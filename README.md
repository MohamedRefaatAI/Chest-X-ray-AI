# 🫁 Chest X-ray AI Diagnosis System

Computer Vision project — ResNet50 Transfer Learning + Grad-CAM Explainability

---

## ⚡ Quick Start (VS Code)

### 1. افتح المشروع في VS Code
```bash
cd chest-xray-ai
code .
```

### 2. انشئ Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. ثبّت المكتبات
```bash
pip install -r requirements.txt
```

---

## 📁 هيكل المشروع

```
chest-xray-ai/
│
├── data/
│   ├── train/
│   │   ├── Normal/        ← صور X-ray طبيعية
│   │   ├── Pneumonia/     ← صور ذات التهاب رئوي
│   │   └── COVID/         ← صور COVID-19
│   └── val/
│       ├── Normal/
│       ├── Pneumonia/
│       └── COVID/
│
├── models/                ← الموديل بعد التدريب (best_model.pth)
├── notebooks/             ← EDA notebook
│   └── explore.ipynb
├── app/
│   └── streamlit_app.py  ← واجهة الويب
├── utils/
│   ├── dataset.py        ← تحميل الداتا
│   └── gradcam.py        ← Grad-CAM heatmaps
│
├── train.py              ← التدريب
├── inference.py          ← تجريب صورة واحدة
├── requirements.txt
└── README.md
```

---

## 🗂️ تحضير الداتا

### الخيار الأول — Kaggle (موصى به)
1. حمّل dataset من: https://www.kaggle.com/datasets/praveengovi/coronahack-chest-xraydataset
2. رتّب الصور في المجلدات المذكورة أعلاه

### الخيار الثاني — NIH Chest X-ray
- https://www.kaggle.com/datasets/nih-chest-xrays/data

> **ملاحظة:** كل مجلد (Normal / Pneumonia / COVID) يجب يكون فيه صور بصيغة JPG أو PNG

---

## 🏋️ تدريب الموديل

```bash
python train.py --data_dir data --epochs 10 --batch_size 16
```

الموديل هيتحفظ تلقائياً في `models/best_model.pth`

---

## 🔍 تجريب صورة واحدة

```bash
python inference.py --image data/val/Pneumonia/example.jpg
```

هيطلع:
- اسم التشخيص + confidence
- Grad-CAM heatmap محفوظ في `gradcam_result.png`

---

## 🌐 تشغيل الـ Web App

```bash
streamlit run app/streamlit_app.py
```

افتح المتصفح على: http://localhost:8501

---

## 🧠 الموديل

| المكوّن | التفاصيل |
|--------|---------|
| Base Model | ResNet50 (ImageNet pretrained) |
| Final Layer | Linear(2048 → 3) |
| Loss | CrossEntropyLoss |
| Optimizer | Adam (lr=0.0001) |
| Explainability | Grad-CAM |

---

## 📦 المكتبات الرئيسية

- **PyTorch + torchvision** — الموديل والتدريب
- **Streamlit** — واجهة الويب
- **OpenCV** — معالجة الصور
- **grad-cam** — heatmaps

---

> ⚠️ هذا المشروع لأغراض تعليمية وبحثية فقط. ليس بديلاً عن التشخيص الطبي المتخصص.
