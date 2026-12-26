# Hệ thống Nhận diện Biển số xe Việt Nam (ALPR v2)

## Cấu trúc thư mục

```text
XLA/
├── weights_extracted/
│   └── ALPR_v2/
│       ├── models/               
│       ├── alpr_engine.py        
│       ├── app.py                
│       ├── ket_qua_bien_so.xlsx  
│       └── nguồn.txt             
└── README.md
```

## Cài đặt & Chạy ứng dụng

```bash
git clone [https://github.com/dattv2006-beep/XLA.git](https://github.com/dattv2006-beep/XLA.git)
cd XLA/weights_extracted/ALPR_v2
pip install ultralytics opencv-python pillow
python app.py
```
