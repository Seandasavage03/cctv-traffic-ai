<div align="center">

**English** | [繁體中文](README.zh-TW.md)

# Traffic AI: Vehicle Tracking, Calibration & Attribute Recognition
### Any traffic camera → every vehicle's trajectory, speed, type and plate → violation events

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-111F68)
![BoT-SORT](https://img.shields.io/badge/BoT--SORT-tracking-555)
![TensorRT](https://img.shields.io/badge/TensorRT-76B900?logo=nvidia&logoColor=white)
![Jetson](https://img.shields.io/badge/Jetson%20Orin%20Nano-76B900?logo=nvidia&logoColor=white)
![OpenStreetMap](https://img.shields.io/badge/OpenStreetMap-7EBC6F?logo=openstreetmap&logoColor=white)

<img src="images/demo_etracer.gif" width="860">

<sub>Real traffic CCTV. Left: tracking output with 3D vehicle boxes. Right: bird's-eye view after the system automatically registered the camera to the map. The road map is generated from OpenStreetMap and aerial imagery with no manual drawing.</sub>

</div>

---

## Highlights

| Metric | Result |
|---|---|
| 🚗 **Tracking recall** | **95.6% → 96.8%** across 8 intersection scenes (7 of 8 ≥ 95%), track breaks **−93%** |
| 📏 **Auto-calibration error** | **+0.1% / −2%** against lane dashes (10 m period) as ground truth, with no manual point picking |
| 🗺️ **Bird's-eye jitter** | Per-frame vehicle position jitter on the map **0.23 m → 0.012 m** |
| 🔢 **License plates** | **95.4%** on 80 CCTV videos, 800 blind-labeled vehicles (day 94.6%, night 96.7%) |
| 🏷️ **Vehicle make** | 49 brands, trained in-house, **90.7%** on a CCTV test set |
| ⚡ **Edge deployment** | Only small in-house models (YOLO n/s class, TensorRT), targeting Jetson Orin Nano 8G with 4 streams |

<details>
<summary><b>How these numbers were measured</b></summary>

- **Tracking recall**: 8 scenes × 60 s. Reference boxes on 1 frame every 3 s (160 frames, 1,569 vehicles inside the ROI) from a larger YOLO11m at 1920 px plus the in-house model. Every vehicle the tracker missed was cropped and checked by eye (148 cases) to separate real misses from reference errors. Recall = found ÷ (found + confirmed misses). These 8 scenes were also used for tuning, so this is a development figure, not a held-out one.
- **Calibration error**: ground truth is the national lane-dash standard (4 m line + 6 m gap) on the two cameras that have such dashes near the camera. Error = auto-calibrated length vs 10 m.
- **Bird's-eye jitter**: mean per-frame jump of each vehicle's map position on one test camera, before vs after smoothing.
- **License plates**: 80 CCTV test videos, 500 day + 300 night vehicles sampled at random, labeled without seeing the model output. Counted per vehicle: correct if at least one record the platform logged for that vehicle has the right plate.
- **Vehicle type / color**: the 481 cars among those 800 vehicles, same blind labels. Labels marked "unsure" (mostly night infrared color) are excluded.
- **Vehicle make**: held-out split of manually reviewed CCTV vehicle crops from our own cameras.
- **Throughput**: ROI speed-up measured on an RTX 2070; plate pipeline measured on the Jetson Orin Nano 8G.

</details>

## What I did

- **Problem definition**: agreed the delivery order with my manager (trajectories → rule-based violations → database), the rule tools needed (lines, ROI, time windows, sensitivity), and the constraint that calibration must be fully automatic.
- **Data**: recorded 60+ public traffic CCTV videos as a held-out test set and built blind-labeled ground truth (plates, vehicle type, color, calibration measurements). Plate, type and color test videos were never used for tuning.
- **Algorithms**: multi-model fused detection, stitching of tracks for vehicles stopped at lights, vanishing-point auto-calibration, automatic registration to orthophotos, and road maps generated from OSM.
- **Evaluation**: every stage has quantitative metrics and self-checks. Each change is re-run and compared, and rolled back if it is worse.
- **Platform**: a web app where you upload a video, analysis runs in the background, and a results page lets you inspect each vehicle, draw rules, switch to the bird's-eye or 3D map view, and download CSV/JSON.

> These are company projects from my employment. Source code, model weights and data are not public; this page describes only the approach and results. Footage comes from public government traffic cameras, with license plates blurred. The platform UI is in Traditional Chinese.
>
> **Status**: internal R&D prototypes, demonstrated inside the company; not yet deployed to customers.

| Project | Scope |
|---|---|
| [1. Vehicle e-tracer](#1-vehicle-e-tracer-trajectories-and-violations) | Tracking, auto-calibration, map registration, Sky View / 3D, rule-based violations |
| [2. Vehicle attribute recognition](#2-vehicle-attribute-recognition-type-make-color-plate) | 9 vehicle types, 49 makes, 11 colors, Taiwan plates, plus a management platform |

---

## 1. Vehicle e-tracer: trajectories and violations

Turns a traffic CCTV video into **each vehicle's trajectory on the real road surface** (meters, speed, turning movement), then applies rules to detect violations.

### Architecture

```mermaid
flowchart LR
    V[Traffic video] --> D[Detection<br/>in-house YOLO + COCO for far vehicles<br/>tiled zoom on distant area]
    D --> T[Tracking<br/>BoT-SORT + stop-and-go stitching]
    T --> A[Attributes<br/>type, color, plate<br/>multi-frame voting]
    T --> C1[Level-1 calibration<br/>road vanishing point + vehicle-height scale]
    C1 --> M[Metric trajectories<br/>speed, turning]
    C1 -.advanced.-> C2[Level-2 registration<br/>orthophoto + OSM]
    C2 -.-> S[Sky View / 3D map<br/>auto road map]
    M --> R[Rule engine<br/>lines, zones, time windows, sensitivity]
    R --> E[Violation events<br/>snapshot + plate]
```

### Challenges
- **Every camera is different**: height, tilt and focal length are unknown. The usual approach is a site survey or manually clicking lane markings.
- **Distant vehicles are tiny**: scooters waiting at the far end of the frame are a dozen pixels tall and often hidden behind larger vehicles.
- **Stopped traffic breaks tracks**: vehicles occluded for 5–10 seconds at a red light get new IDs.
- **No ground truth for map registration**: the camera frame has to be matched to aerial imagery, but only the camera's rough coordinates are known.

### Detection and tracking
- **Two-model fusion**: an in-house scooter/rider model covers the near field, and a COCO model fills in small distant vehicles. The distant band is split into two tiles and upscaled 2× before detection.
- **Stop-and-go stitching**: a track occluded for up to 10 s is re-linked if it reappears in the same place with appearance similarity ≥ 0.8.
- **Track only the main road (ROI)**: a 2-minute traffic scan proposes an ROI for a person to confirm. Throughput rises from **6.3 to 10.5 fps** on an RTX 2070.

<img src="images/roi.jpg" width="860">

<sub>Intersection under an elevated highway. The yellow polygon is the auto-proposed main-road ROI. The right panel lists each vehicle with type, color, speed and turning movement.</sub>

### Auto-calibration (level 1: no map needed)
- **Road vanishing point**: straight-moving near-field traffic gives the vanishing point of the road direction, from which the camera tilt follows.
- **Vehicles as the scale**: average heights of scooter + rider, cars and pedestrians set the scale, so no lane-width assumption is needed.
- **Self-consistency check**: vehicle height ratios near/far and left/right must agree. If they don't, the system outputs **no speed rather than a wrong speed**.
- **Merge when traffic is sparse**: if a clip has too few straight-moving vehicles, trajectories from earlier analyses of the same camera are merged in. All 5 cameras that failed before were recovered this way.

<img src="images/calib_grid.jpg" width="860">

<sub>Ground-plane meter grid overlaid after auto-calibration (one line per meter, bold every 5 m), with no manual input.</sub>

### Automatic map registration (level 2: advanced)
- **Search**: field of view 40–70° × OSM road bearing × camera height. Lane markings from the frame are projected to the ground and matched pixel by pixel against the national orthophoto (NLSC).
- **Traffic must make sense**: trajectories must lie on the road and follow traffic rules (correct direction on one-way roads, keep right on two-way roads).
- **Robustness**: the background is the mode over 10 minutes of video, which removes queued vehicles. The orthophoto watermark is masked, and cameras under elevated roads are automatically flagged low-confidence.
- **Knows when it is unsure**: if the top candidate doesn't clearly beat the runner-up, the result is marked "low confidence" for a human to pick, with a check image projected back onto the camera view.

<p>
<img src="images/geo_ortho.jpg" height="300">
<img src="images/geo_check.jpg" height="300">
</p>

<sub>Left: estimated camera position and field of view (cyan) on the orthophoto. Green dots are traffic; magenta lines are frame markings projected to the ground. Right: orthophoto markings projected back into the camera view. When registration is correct they land on the crosswalks and stop lines.</sub>

### Sky View and 3D map
- **Automatic road map**: OSM centerlines and widths, refined against aerial imagery (global shift, plus asphalt width measured every 5 m), produce curbs, medians, crosswalks, stop lines and lane lines.
- **Jitter removal**: Gaussian trajectory smoothing (σ 0.4 s), heading from displacement over ±1 s, and heading held while the vehicle is stopped. The box extends half a vehicle away from the camera, because the ground contact point is the end nearest the camera.

<p>
<img src="images/skyview.jpg" width="49%">
<img src="images/twin3d.jpg" width="49%">
</p>

<sub>Left: results page in Sky View (zoom and pan). Right: 3D map page, with 3D boxes in the video synchronized with the map.</sub>

> The 3D view's presentation (3D boxes in the video + a clean vector map) was inspired by the open-source project [TrafficLab 3D](https://github.com/duy-phamduc68/TrafficLab-3D) (MIT). The implementation is my own; tracking, calibration, automatic map registration and the auto-generated road map are not part of TrafficLab.

### Rule-based violations
- **Tools**: entry/exit lines, no-crossing lines, stop lines, no-parking zones, one-way zones, lanes with banned vehicle classes, and a traffic-light box (lights can be found automatically).
- **Each rule has its own** active hours and sensitivity (low = fewer false alarms, high = fewer misses).
- **When a violation happens**, a snapshot is captured with the plate and the event is written to JSON.

<img src="images/rules.jpg" width="860">

<sub>Rule editor: stop line, entry/exit lines, no-parking zone, traffic-light box, sensitivity and active hours.</sub>

### Results and limitations
| Item | Result |
|---|---|
| Tracking | 96.8% recall across 8 scenes, track breaks −93% |
| Level-1 auto-calibration | 10 of 12 clips calibrated; the self-check rejected 2 (no output rather than a wrong one). Four clips from one camera gave heights of 5.4–5.7 m vs 5.84 m measured by hand |
| Level-2 map registration | On the 26 tuning scenes, 9 were marked high-confidence and 8 of those look correct in the check image. On 42 new cameras not used for tuning, 10 were marked high-confidence: 5 correct, 3 roughly right, 2 wrong. The rest were marked low-confidence for a human to choose |

- The system can't yet detect when the camera's listed coordinates are themselves wrong, so high-confidence results should still get a glance at the check image.
- 4:3 video isn't supported for map registration yet, and lens distortion isn't modeled.

---

## 2. Vehicle attribute recognition: type, make, color, plate

<img src="images/demo_car.gif" width="860">

<sub>Left: recognition history. Top right: live recognition (type | color | make). Bottom right: vehicles currently being recognized.</sub>

### Challenges
- **Off-the-shelf models don't fit Taiwanese CCTV**: zero-shot OpenCLIP and foreign car-model classifiers recognized almost nothing.
- **Many scooters, and types are easy to confuse**: sedans, SUVs and MPVs look alike from above, and night-time infrared footage is grayscale, which distorts color.
- **Must run on the edge**: the target is a Jetson Orin Nano 8G running 4 streams at once, where large models don't fit.

### Approach
- **Only small in-house models**: detector (YOLO), 9 vehicle types, 49 makes and 11 colors, replacing OpenCLIP. There is also a 3 MB edge version of the color model.
- **Classes set with the stakeholders**: classes were merged from 20 down to 9 (sports cars into sedans, MPVs into SUVs, tractor-trailers into trucks). Each merge has a stated reason and a file-move log.
- **Data**: crops from real CCTV were pre-sorted with OpenCLIP, then reviewed one by one by a person. Web images were made to look like CCTV (downscaled, blurred, compressed), and night footage was simulated where real night data was short.
- **Plates**: each vehicle crop is searched for its plate, since the plate is larger in the crop. Reads are voted over multiple frames, and **only reads matching the official Taiwan plate formats are accepted** (e.g. 3-4 plates never use I, O or 4).
- **Taiwan plate OCR fine-tuning**: accuracy on the same snapshots rose from **87.9% to 93–94%** (offline validation 90.1% → 97.7%).

### Management platform
- **Live monitoring**: 1/4/16-stream layouts, with ROI and recognition settings per stream.
- **Record search**: fuzzy plate search (partial numbers, tolerant of one or two misread characters); filters by type, color, make, time and ROI; **search by image** (upload a photo to find similar vehicles); CSV export.

<p>
<img src="images/platform_live.jpg" width="49%">
<img src="images/platform_search.jpg" width="49%">
</p>

<sub>Left: 4-stream live view with the latest records. Right: record search. Plate numbers on screen are masked with *.</sub>

### Results
| Item | Test | Result |
|---|---|---|
| License plate | 80 CCTV videos, 500 day + 300 night vehicles, random blind labels | **95.4%** (day 94.6%, night 96.7%) |
| Vehicle type (9) | 481 cars from the same set, blind-labeled | Day 86.2%, night 76.2% |
| Color (11) | Same as above | Day 74.8%, night 84.7% (mostly silver ↔ gray) |
| Make (49) | CCTV test set | 90.7% |
| Speed | Jetson Orin Nano 8G | 4 streams at once; plate pipeline about 14.5 detections/s per stream |

---

## Future work (to be validated)

**Vehicle e-tracer**
- **Speed accuracy**: only the scale has been checked (lane dashes, hand measurement). Speeds haven't yet been compared with a GPS-equipped probe vehicle or a radar gun.
- **Violation accuracy**: the rule engine and tools are done, but there is no labeled set of real violations yet to measure recall and false alarms per rule.
- **Red-light running**: traffic-light boxes can be drawn or found automatically; light-state recognition still has to be connected.
- **Map registration**: detect wrong camera coordinates, support 4:3 video and model lens distortion.
- **Conditions**: tests so far are mostly daytime and dry. Night, rain and camera PTZ moves (which need re-calibration) are untested.
- **Edge speed**: int8 quantization and on-device throughput of the full e-tracer pipeline on the AI box.
- **Next deliverables**: saving events to a database, integration with the event-recording system, and collision detection.

**Vehicle attribute recognition**
- **Night-time vehicle type** (76%), mainly sedan ↔ SUV confusion. The hatchback class definition still has to be agreed.
- **Make generalization**: 90.7% on our CCTV but 77.2% on a colleague's CCTV test set; cross-site accuracy needs more data.
- **Full pipeline on the edge**: plate throughput was measured on the Jetson Orin Nano. The complete type/make/color pipeline with 4 streams still has to be measured on the device.

---

## Data sources and licenses
- Video: public traffic cameras of New Taipei, Taoyuan and Taichung city governments, with plates blurred.
- Orthophotos: © National Land Surveying and Mapping Center (NLSC), Taiwan, Open Government Data License.
- Road data: © OpenStreetMap contributors (ODbL).
