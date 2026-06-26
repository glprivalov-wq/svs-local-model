# SVS v1 — Local Label Intelligence v0

This build uses no GPT, Claude, API key, cloud vision service, or per-scan tokens.

## Recognition pipeline

1. FFmpeg captures the full-resolution camera frame.
2. The included local ML model proposes complete product-label regions.
3. ZXing reads QR, DataMatrix, and barcodes locally.
4. PaddleOCR reads REF, LOT, SN, and DATE locally.
5. A candidate becomes an Item only when product identity data is readable.
6. Business Central remains the future source of the official Item description and expected quantity.

Physical boxes and verified Items are deliberately separate. A box with its back side facing the camera is shown as `LABEL NOT VISIBLE` and does not become an Item.

## Included local model

`models/product_label_region_v0.joblib`

This is a small seed model trained from the test images already collected in the ChatGPT conversation. It is intended for immediate testing and dataset collection, not final production accuracy.

The original camera snapshots collected from SVS will be substantially more useful than browser screenshots. Use this v0 model to start collecting them.

## First run

1. Extract the ZIP to a normal folder, for example:
   `C:\svs_local_label_model_v0`
2. Copy `ffmpeg.exe` and `ffprobe.exe` into:
   `tools\ffmpeg\bin`
3. Run `run.bat`.
4. Open Service and verify that FFmpeg, PaddleOCR, and the local model are loaded.
5. Calibrate the empty table.
6. Test one G-CAM package, one KERA package, a reverse-side package, and two packages together.

## Training sample collection

After a scan, press **SAVE TRAINING SAMPLE**. The application saves:

- the original camera frame;
- all detected label candidates;
- OCR and code results;
- model version and confidence;
- scan metadata.

Files are stored under:

`dataset\confirmed`

The current button marks the sample as collected, not manually corrected. A later Dataset Editor will allow drawing the exact label rectangle and correcting REF/LOT/SN/DATE.

## Seed training data

The starter dataset is included under:

`training\seed_v0`

It contains chat screenshots and YOLO-style label boxes. The model used at runtime is a lightweight region-ranking classifier rather than YOLO, because the available seed dataset is still very small.

## Important limitation

The v0 model is the beginning of the local-learning workflow. It may miss a label or propose a broad region. Empty proposals are filtered by OCR/code identity, so generic text and website QR codes should not become Items. Save every failure as a training sample; the next version will be trained from original camera snapshots.


## Manual Dataset Editor (v0.1)

After **SCAN TABLE**, open the **Dataset** tab or click **CORRECT / SAVE SAMPLE**.

1. Click **DRAW NEW REGION**.
2. Drag one box around the complete product-data region containing REF / LOT / SN / DATE / DataMatrix. The data may be printed directly on the package; it does not need to be a sticker.
3. Add more boxes when several products are visible.
4. Enter the verified REF, LOT, SN, DATE, and optional product name.
5. For a back side or an image with no valid product data, select **No valid product-data region is visible**.
6. Click **SAVE CONFIRMED TRAINING SAMPLE**.

The application saves:

- original full-resolution image and JSON metadata in `dataset/confirmed`;
- detector-ready images and YOLO labels in `dataset/yolo/images` and `dataset/yolo/labels`;
- negative examples as an image with an empty YOLO label file.

Do not save an incorrect model result without correcting the box first.

## One-button local training (v0.3)

Open **Dataset** and use **TRAIN NEW MODEL**. Training runs entirely on the station computer and uses no cloud API or tokens.

The trainer:
- reads `dataset/confirmed`;
- skips exact duplicate images;
- accepts positive samples with one or more manually drawn product-data regions;
- accepts negative samples saved with `No valid product-data region is visible`;
- creates a versioned model under `models/product_data_region_vN.joblib`;
- activates the new model automatically and updates `config.json`;
- keeps older models for rollback or inspection.

With the included small KERA dataset, the current model is intended to recognize that first known package. Continue adding varied positions, rotations, distances, other products, and negative examples before relying on it in production.


## v0.4 changes
- Separate labels with identical REF/LOT/SN remain separate Items.
- Model and barcode decoding run at 0/90/180/270 degrees.
- Overlay shows physical objects, accepted Items, and unread model candidates.
- One-button local training and Dataset editor remain available.


## v0.5 changes
- Scan result switches to a static annotated image so every detected/accepted frame remains visible.
- Dense multi-scale proposals allow 2, 3, or more identical labels to be learned and detected separately.
- Identical REF/LOT/SN values are not deduplicated across different coordinates.
- Detection and OCR/code decoding run at 0/90/180/270 degrees.
- Continue correcting all missing regions in Dataset, save, then press TRAIN NEW MODEL.
