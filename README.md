# ADAS Auto-Calibration v2 — Windows-first

## Included
- Webcam and MP4 input.
- YOLO object detection + Ultralytics ByteTrack IDs.
- Adaptive CV lane extraction: frame-relative ROI, per-frame brightness/contrast adaptation,
  white/yellow paint candidates, Hough line fitting, geometry rejection, temporal smoothing.
- Optional lane-specific segmentation model fusion.
- Monocular forward-collision TTC heuristic using tracked bounding-box height growth.
- Confidence gating: if lane confidence is low, FCW reports LIMITED instead of pretending
  the ego lane is known.
- Annotated output MP4 and optional lane-debug view.

## Important about Hybrid Lane Detection
The default lane engine is adaptive Computer Vision. It can fuse an optional segmentation
model trained specifically for lane markings. A generic COCO `yolov8n.pt` model detects
objects such as cars; it is NOT a lane segmentation model. No lane-specific weights are
bundled. Supply your own lane segmentation model with `--lane-model` to activate AI+CV.

## Install (Windows 10/11, Python 3.10/3.11 64-bit)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run
Webcam:
```powershell
python main.py --source 0
```
MP4:
```powershell
python main.py --source videos\drive.mp4
```
Save result and show debug mask:
```powershell
python main.py --source videos\drive.mp4 --save output_adas.mp4 --show-debug
```
Optional lane segmentation:
```powershell
python main.py --source 0 --lane-model models\lane-seg.pt --lane-classes 0
```

## Raspberry Pi 5 + Hailo migration
`adas_app/detection/hailo.py` defines the intended adapter boundary but is deliberately
not a fake working Hailo driver. Connect it on Raspberry Pi OS to the user's working
Hailo Apps pipeline and HEF. The adapter must return detections in the same schema:
`id`, `label`, `conf`, `box`. Tracking can remain on the host CPU or be connected to a
Hailo-compatible tracking stage. The lane/collision logic stays backend-independent.

## Limitations
- Fixed forward-facing camera assumed; a major mount-angle change requires recalibration.
- Lane detection is uncertain on worn/missing lines, rain, fog, glare, shadows, construction,
  intersections, sharp bends, and heavy occlusion.
- TTC is a monocular approximation from bounding-box growth, not actual distance in metres.
  It can be wrong with ego-vehicle acceleration, cut-ins, braking, occlusion, and object-size
  variation. It needs several frames of stable track history.
- This milestone does not include traffic-light detection, OBD speed fusion, turn signals,
  buzzer, or GPIO outputs.
- Research prototype only. Do not connect to vehicle steering/braking or rely on it as a
  certified safety system.
