# Hệ thống Nhận diện Biển số xe Việt Nam (ALPR v2)

## Cấu trúc thư mục

```text
XLA/
├── weights_extracted/
│   └── ALPR_v2/
│       ├── best.pt          # Model segmentation biển số
│       └── ocr.pt           # Model nhận diện ký tự
├── app_2.py                 # File chạy giao diện chính (sẽ upload sau)
└── README.md
```

## Cài đặt & Chạy ứng dụng

```bash
git clone https://github.com/dattv2006-beep/XLA.git
cd XLA
pip install ultralytics opencv-python pillow
python app_2.py
```
