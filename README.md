# OrbitVision: can a satellite pose estimator tell when it is wrong?

**Live demo:** [spacepose-demo.vercel.app](https://spacepose-demo.vercel.app) (runs in your browser, about 60 MB download), also on [my portfolio](https://portfolio-vamsi-krishna-gondu.vercel.app).

A ResNet-18 estimates the position and orientation of a satellite from one camera image. Five simple warning signals then try to flag estimates that should not be trusted. None of them needs labels from camera images.

**Main result:** the combined signal separates failures from good estimates with an AUROC of 0.90 on computer-made images (0.92 with the exported demo model) and 0.77 on camera images of a satellite mock-up (SHIRT ROE2). It is not reliable enough for real use.

## What is in here

| Folder | Contents |
| --- | --- |
| `src/` | Model, loss, dataset loader and image preparation |
| `scripts/` | Training, warning signals, tests, export and single-image inference |
| `web/` | The browser demo page |
| `ros2_demo/` | The same model as three ROS 2 nodes, replaying recorded frames |
| `docs/` | Result plots |

The model file and sample frames are not stored here. `scripts/export_demo.py` creates them.

## Data

| Use | Data |
| --- | --- |
| Training | SPEED+ synthetic, 47,966 images |
| Choosing the model | 2,000 SPEED+ synthetic validation images |
| Setting warning thresholds | SHIRT ROE1 synthetic |
| Testing | SHIRT ROE2 synthetic, ROE2 lightbox and ROE1 lightbox (2,371 images each) |

SPEED+ and SHIRT come from Stanford's Space Rendezvous Laboratory. The datasets are not included here; download them from their official pages and follow their licences.

## Method

- **Model:** ImageNet-pretrained ResNet-18 with separate translation and quaternion heads.
- **Input:** resized to 224 x 224 with the shape kept (black borders), then ImageNet normalisation.
- **Training:** brightness, contrast, blur and noise changes only. AdamW, cosine schedule, 20 epochs. The loss is Smooth L1 for translation plus the quaternion angle.
- **Failure:** rotation error above 30 degrees.

| Signal | What it measures |
| --- | --- |
| copies | How much the estimate changes across 8 altered copies of the image |
| dropout | Spread over 20 passes with dropout on in the output heads |
| jump | Change in orientation from the previous frame's estimate |
| similar_image | Feature distance to the training image whose pose is closest to the estimate |
| nearest_feature | Feature distance to the most similar training image |
| combined | Average of the five, each scaled using the calibration set |

The two feature signals compare against 4,000 training images. Each threshold keeps 95% of the good estimates on the calibration set.

## Pose accuracy (median errors)

| Test set | 16,000 training images | All 47,966 images |
| --- | --- | --- |
| SPEED+ validation | 0.22 m, 13.0° | 0.17 m, 7.5° |
| SHIRT ROE1 synthetic | 0.30 m, 20.3° | 0.23 m, 11.3° |
| SHIRT ROE1 lightbox | 0.53 m, 55.0° | 0.64 m, 34.3° |
| SHIRT ROE2 synthetic | 0.23 m, 14.5° | 0.15 m, 8.2° |
| SHIRT ROE2 lightbox | 0.59 m, 40.2° | 0.46 m, 28.8° |

More data improved rotation on every set. Position improved on all but ROE1 lightbox.

## Warning signals (model trained on all images)

AUROC: 0.5 is guessing, 1.0 is perfect.

| Signal | ROE2 synthetic | ROE2 lightbox | ROE1 lightbox |
| --- | --- | --- | --- |
| copies | 0.90 | 0.69 | 0.67 |
| dropout | 0.70 | 0.67 | 0.72 |
| jump | 0.88 | 0.73 | 0.76 |
| similar_image | 0.80 | 0.73 | 0.68 |
| nearest_feature | 0.88 | 0.75 | 0.82 |
| combined | 0.90 | 0.77 | 0.80 |

Using the combined signal with its threshold:

| Test set | Frames that fail | Frames trusted | Failures among trusted | Failures caught |
| --- | --- | --- | --- | --- |
| ROE2 synthetic | 7% | 90% | 3% | 59% |
| ROE2 lightbox | 48% | 67% | 35% | 51% |
| ROE1 lightbox | 57% | 54% | 37% | 65% |

![Failure rate against share of frames kept](docs/risk_coverage_roe2_lightbox.png)

![Error and warning score over time](docs/timeline_roe2_lightbox.png)

## Harsh lighting (SPEED+ test images)

Exported model (see below). These images are not a sequence, so the jump signal is not used.

| Test set | Median errors | Frames that fail | Frames trusted | Failures among trusted | AUROC |
| --- | --- | --- | --- | --- | --- |
| SPEED+ lightbox (6,740) | 0.39 m, 31.9° | 52% | 57% | 35% | 0.77 |
| SPEED+ sunlamp (2,791) | 0.52 m, 65.6° | 74% | 43% | 61% | 0.69 |

## Smoothing over time

A constant-velocity Kalman filter for position and a simpler predict-and-correct filter for rotation, both leaning less on untrusted frames. The settings were not tuned.

| Test set | Position median | Rotation median | Rotation mean |
| --- | --- | --- | --- |
| ROE1 lightbox | 0.64 → 0.49 m | 34.3 → 35.6° | 60.7 → 54.9° |
| ROE2 synthetic | 0.15 → 0.14 m | 8.2 → 8.0° | 13.9 → 12.3° |
| ROE2 lightbox | 0.46 → 0.47 m | 28.8 → 30.9° | 47.4 → 43.8° |

The result is mixed: mean rotation error falls, but the median rotation error gets slightly worse on camera images.

## Demo model

The website and the ROS 2 demo use one exported ONNX file that returns the pose and the warning score. Its altered copies and dropout masks are fixed, so its numbers differ slightly from the tables above: AUROC 0.92 on ROE2 synthetic and 0.77 on ROE2 lightbox.

## Time per image (MacBook Air CPU)

Pose estimate: 7 ms. Altered copies add about 61 ms, and dropout about 1 ms.

## Limitations

- On ROE2 lightbox, 35% of the trusted estimates are still wrong. Under sunlamp lighting it is 61%.
- One training run with one random seed. Neighbouring frames are very similar, so small differences between signals may not mean anything.
- The decision to train on all images was made after seeing SHIRT lightbox results, so those are not a completely untouched test.
- Only one satellite. These signals are established ideas, and no novelty is claimed.

## What went wrong on the way

- The first version of this repository tested on images it had trained on. Those scores were discarded.
- Training on ROE1 alone gave median rotation errors above 120° on ROE2, most likely because ROE1 shows far fewer orientations. ROE2 views were a median of 89.9° from the nearest ROE1 view (89% more than 30° away), against 3.7° (0%) for the SPEED+ training images.

## Run it

Put the `shirtv1` folder next to the project folder.

```
pip install -r requirements.txt
python scripts/train_speedplus.py --speedplus /path/to/speedplusv2 --train-images 0
python scripts/trust_signals.py --speedplus /path/to/speedplusv2
python scripts/export_demo.py --speedplus /path/to/speedplusv2
python scripts/harsh_light_test.py --speedplus /path/to/speedplusv2
python scripts/kalman_filter.py
python scripts/coverage_check.py /path/to/speedplusv2
```

Website, after the export:

```
python -m http.server 8000 -d web
```

ROS 2 on Ubuntu, in one command. It installs what is missing, downloads the model and sample frames from the live demo, and opens RViz:

```
git clone https://github.com/vamsikrishna-1289/OrbitVision
bash OrbitVision/ros2_demo/run.sh
```

## Licence

The code is under the MIT licence. SPEED+ and SHIRT are under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), so use the trained model and anything made from the data for non-commercial purposes only.

## Acknowledgement

Parts of the code and this text were written with AI assistance (Claude).
