# Face-detector weights

Place downloaded weights in `models/face_detectors/`. Used by `notebooks/face_detection/02_face_detection_validation.ipynb`, `03_detector_cover_examples.ipynb`, and `notebooks/features_sets/03_fs3_face_geometry.ipynb`; SHA-256 digests are asserted against `notebooks/face_detection/02_face_detection_validation.config.json`.

| file | source | sha256 |
|---|---|---|
| face_detection_yunet_2023mar.onnx | https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx (OpenCV Zoo, YuNet) | 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 |
| det_10g.onnx | SCRFD-10GF from https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip (InsightFace buffalo_l pack; only this file kept) | 5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91 |

MTCNN weights ship inside the `facenet-pytorch` package (pnet/rnet/onet .pt).
Licences: YuNet MIT (OpenCV Zoo); InsightFace pretrained models are for non-commercial research use only.
