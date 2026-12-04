<div align="center">

# 🚗 Kahrba

### The little robot car that reads the road

A Raspberry Pi 3 robot that sees traffic signs through its camera, recognises them with a neural network, and drives accordingly. Stop at a stop sign, slow down for a school crossing, speed up when the limit allows.

![Python](https://img.shields.io/badge/Python-3.7+-3776AB?logo=python&logoColor=white)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-on%20device-FF6F00?logo=tensorflow&logoColor=white)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-3-A22846?logo=raspberrypi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white)
![Dataset](https://img.shields.io/badge/dataset-GTSRB%20·%2043%20signs-blue)

<img src="demo_screenshot.png" alt="Live detection of a 100 km/h speed limit sign" width="380">

<sub>Live on the Pi: a 100 km/h sign recognised at 93 % confidence in 57 ms.</sub>

</div>

---

## 👀 See → 🧠 Think → 🛞 Drive

```mermaid
flowchart LR
    A[📷 Camera<br/>640 × 480] --> B[✂️ Crop the region<br/>where signs appear]
    B --> C[🔧 Resize to 32 × 32<br/>scale to 0..1]
    C --> D[🧠 CNN on TFLite<br/>43 sign classes]
    D --> E{Confidence<br/>≥ 0.7 ?}
    E -- yes --> F[🚦 Look up the action<br/>for that sign]
    E -- no --> G[➡️ Cruise at<br/>default speed]
    F --> H[⚙️ L298N driver]
    G --> H
    H --> I[🛞 Two DC motors]
```

Every camera frame goes through this loop. The whole pipeline runs on the Pi itself, with no cloud and no network.

## ✨ What is in the box

- **A training notebook** that goes from raw dataset to deployable model on Google Colab.
- **Four ready-to-use TFLite models**, including one converted specially for the Pi 3's older runtime.
- **The robot application** (`main.py`): camera capture, inference, decision, motor control, live overlay.
- **Analysis tools** for inspecting a model and plotting its accuracy and loss curves.

## 🧠 The model

<div align="center">
<img src="Machine%20Learning%20Model%20Architecture.jpg" alt="CNN architecture: convolution and pooling blocks, then fully connected layers and softmax" width="760">
</div>

The network is a compact convolutional classifier trained on the **German Traffic Sign Recognition Benchmark (GTSRB)**.

| | |
|---|---|
| **Dataset** | GTSRB: 39,209 images across 43 classes |
| **Split** | 80 % training (31,367) · 20 % validation (7,842), stratified |
| **Input** | 32 × 32 RGB, pixel values scaled to 0..1 |
| **Augmentation** | rotation ±10°, shifts 10 %, zoom 10 % |
| **Training** | Adam, batch 64, up to 50 epochs, early stopping, learning-rate reduction on plateau |
| **Result in the notebook** | **99.89 %** validation accuracy, unchanged after TFLite conversion |

The notebook builds a three-block CNN (about 675,000 parameters). The model shipped in `deployment_solutions/` is a deeper second version: seven convolution layers with batch normalisation, then a 512-unit dense layer and a 43-way softmax.

```
Input 32×32×3
  → [Conv 32 → BN] ×2 → MaxPool → Dropout 0.25
  → [Conv 64 → BN] ×2 → MaxPool → Dropout 0.25
  → [Conv 128 → BN] ×3 → MaxPool → Dropout 0.25
  → Flatten → Dense 512 → BN → Dropout 0.5
  → Dense 43 (softmax)
```

### Pick your model

| File | Size | Use it when |
|---|:---:|---|
| `traffic_sign_model_pi3_minimalv2.tflite` | 6.0 MB | **You are on a Raspberry Pi 3.** Converted without optimisations so it only uses operations the older `tflite-runtime` supports. |
| `traffic_sign_float32_v2.tflite` | 6.0 MB | You want the full-precision float model. |
| `traffic_sign_model_v2.tflite` | 1.5 MB | You want a smaller, quantised model. |
| `traffic_sign_model_v2_int8.tflite` | 1.5 MB | You want full int8 quantisation. `main.py` detects it and quantises the input for you. |
| `best_model.keras` | 18 MB | You want to retrain, fine-tune or convert again. |

## 🚦 From sign to action

The robot does not just label signs. Each of the 43 classes is tied to a driving behaviour in `main.py` (`DEFAULT_SIGN_ACTIONS`).

| Behaviour | Typical signs | What the motors do |
|---|---|---|
| 🛑 **Stop** | Stop, No entry, No vehicles | Both motors stop |
| ⚠️ **Caution** | Road work, Pedestrians, Children crossing, Slippery road, Bumpy road | Forward at 20 % |
| 🔻 **Yield** | Yield, Priority road, Roundabout | Forward at 20 % |
| ↩️ **Turn** | Turn left ahead, Turn right ahead, Keep left, Keep right | Timed turn at 40 %, 0.5 s by default |
| 🟢 **Go** | Speed limits, Ahead only, End of limits | Forward, 30 to 80 % depending on the sign |
| ❔ **Not sure** | Confidence below the threshold | Forward at the default speed (30 %) |

The full list of signs is in [`deployment_solutions/class_names.txt`](deployment_solutions/class_names.txt).

## 🔩 Hardware

<div align="center">
<img src="rasbperry%20pi%203.png" alt="Raspberry Pi 3 board with its ports labelled" width="360">
</div>

| Part | Notes |
|---|---|
| Raspberry Pi 3 | Raspberry Pi OS |
| Pi Camera or USB webcam | Read through OpenCV, device index 0 by default |
| L298N motor driver | Drives the two motors |
| 2 × DC motors + chassis | |
| Power | 5 V, 2.5 A or more for the Pi, separate supply for the motors recommended |

**Default motor pins** (change them in a config file, see below):

| Motor | Pins |
|---|---|
| Left | 17, 18, 27 |
| Right | 22, 23, 24 |

## 🚀 Getting started

### On the Raspberry Pi

```bash
git clone https://github.com/hiba-essid/Kahrba.git
cd Kahrba
pip3 install tflite-runtime opencv-python numpy

python3 main.py --model deployment_solutions/traffic_sign_model_pi3_minimalv2.tflite
```

Press `Ctrl+C` to stop. The motors are stopped and the GPIO pins released on exit.

> [!IMPORTANT]
> `main.py` imports a `motor_controller` module (`MotorController` and `ON_RASPBERRY_PI`). Place your `motor_controller.py` next to `main.py` before running. It must provide `forward(speed)`, `backward(speed)`, `turn_left(speed, duration)`, `turn_right(speed, duration)`, `stop()` and `cleanup()`.

### Command-line options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | required | The `.tflite` model to load |
| `--camera N` | `0` | Camera device index |
| `--config FILE` | none | JSON file with your own settings |
| `--no-display` | off | Run without the video window (headless) |

### Tuning with a config file

```json
{
  "confidence_threshold": 0.7,
  "default_speed": 30,
  "turn_duration": 0.5,
  "left_motor_pins": [17, 18, 27],
  "right_motor_pins": [22, 23, 24]
}
```

```bash
python3 main.py --model deployment_solutions/traffic_sign_model_pi3_minimalv2.tflite --config config.json
```

## 🎓 Train your own

Open `Traffic_Sign_Recognition_Training.ipynb` in Google Colab with a GPU runtime. The notebook is ten steps, top to bottom:

1. Configure the Kaggle API **with your own token**
2. Download GTSRB
3. Verify the dataset
4. Load and preprocess the images
5. Build the CNN
6. Train
7. Plot the results
8. Convert to TensorFlow Lite
9. Package the model with its class names
10. Download the package

Training takes about 20 minutes on a Colab GPU.

## 🧰 Tools in `deployment_solutions/`

| Script | Purpose |
|---|---|
| `discover_model_params.py` | Prints the input size, data type and quantisation of any `.tflite` file |
| `convert_pi3_no_ops.py` | Converts `best_model.keras` to a Pi 3 compatible `.tflite` (edit the paths at the top first) |
| `analyze_model_curves.py` | Evaluates a TFLite model: accuracy, confusion matrix, classification report |
| `plot_real_training_data.py` | Plots accuracy and loss curves from a saved Keras training history (JSON) |
| `generate_training_curves.py` | Produces example curves from simulated data, for trying out the plotting code |

## 📁 Project layout

```
Kahrba/
├── main.py                                    the robot application
├── Traffic_Sign_Recognition_Training.ipynb    training, start to finish
├── demo_screenshot.png
└── deployment_solutions/
    ├── traffic_sign_*.tflite                  four deployable models
    ├── best_model.keras                       the trained Keras model
    ├── class_names.txt                        the 43 sign names
    └── *.py                                   conversion and analysis tools
```

## 🩺 Troubleshooting

<details>
<summary><b>The model does not load on the Pi</b></summary>

Use `traffic_sign_model_pi3_minimalv2.tflite`. Newer converters emit operation versions that the Pi 3's `tflite-runtime` does not know. Run `discover_model_params.py` on the file to check that it opens.
</details>

<details>
<summary><b>The camera is not found</b></summary>

Enable the camera in `raspi-config`, make sure no other program is using it, and try `--camera 1`.
</details>

<details>
<summary><b>Predictions are unstable</b></summary>

The robot only looks at the upper-centre part of the frame (the green rectangle in the display). Keep the sign inside it, improve the lighting, and consider raising `confidence_threshold`.
</details>

<details>
<summary><b>It is slow</b></summary>

Try one of the 1.5 MB quantised models, run with `--no-display`, and close other programs on the Pi.
</details>

## 🙏 Credits

- Dataset: [GTSRB, German Traffic Sign Recognition Benchmark](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) (CC0)
- Built with [TensorFlow Lite](https://ai.google.dev/edge/litert), [OpenCV](https://opencv.org/) and a [Raspberry Pi](https://www.raspberrypi.com/)

---

<div align="center">

Built by **[Hiba Essid](https://github.com/hiba-essid)**

*Drive safe, little robot.* 🛑

</div>
