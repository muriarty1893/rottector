# Rottector

[![License: MIT](https://img.shields.io/badge/license-MIT-2e7d4f.svg)](LICENSE)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111f68)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Python 3](https://img.shields.io/badge/python-3-3776ab?logo=python&logoColor=white)

Rottector finds fruits and vegetables in a photo and tells whether each one is **fresh or rotten**. It is a
YOLOv8 computer-vision prototype for automated quality control, with a small web page where you drop an image
and get it back with labelled boxes.

<p align="center">
  <img src="ss1.png" alt="The web client: drop an image to classify it and check freshness" width="720">
</p>

## How it works

Two YOLOv8 models run on every image:

1. a **detector** (`yolov8_fruit_v13.pt`) that finds the produce in the picture, and
2. a **freshness model** (`final_model.pt`), fine-tuned on a fresh/rotten dataset, that names each item and
   labels it *Fresh* or *Rotten*.

The server matches their boxes by overlap (IoU above 0.3): a detected item takes the freshness label of the
box it overlaps most; items with no match are marked as a plain object (grey), and items only the freshness
model found are kept too. Boxes are drawn green for fresh, red for rotten and blue for other labels, and the
annotated image is returned as base64.

## Repository contents

| File | What it is |
|---|---|
| `server.py` | FastAPI server: `GET /` health check, `POST /predict` takes an image upload |
| `sendrequest_receiverequest.html` | the web client in the screenshot above |
| `finetune_with_boxed_yolov4m_2nd_finetune.ipynb` | fine-tuning the detector on the fresh/rotten dataset (50 epochs, 640 px) |
| `boxing_second_dataset.ipynb` | auto-labelling a second dataset with the detector to get bounding boxes |
| `aaa_yolo_model_test_manual.ipynb`, `aaa_ensembled_model_test.ipynb` | tests of the single model and of the two-model ensemble |
| `Poster.pdf`, `poster.jpg`, `Rapor.pdf` | project poster and report (Turkish) |

The trained weights and the datasets are **not** in this repository; they are too large for git.

## Run it

```bash
pip install ultralytics fastapi uvicorn python-multipart opencv-python numpy
```

1. Put your two weight files somewhere and change the two `YOLO("…")` paths near the top of `server.py`
   (and in the notebooks) to point at them.
2. Start the server: `python server.py` (listens on port 8000).
3. Open `sendrequest_receiverequest.html` and set `BASE_URL` in its script to your server's address, for example
   `http://localhost:8000`. The page shows *Server Online* when it can reach the server.

Inference speed depends on your hardware; a GPU helps a lot.

## Status

This is a prototype and proof of concept. It was started with industrial fruit quality control in mind, and
can be developed further: faster inference, a single combined model, and packaged weights.

## License

Code: [MIT](LICENSE). Datasets and pretrained YOLOv8 weights keep their own licenses (Ultralytics YOLOv8 is AGPL-3.0).
