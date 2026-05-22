# Drone Detection Without ML

This project detects a moving drone/object in a sky video without using machine learning.

## Files

- `drone_detection.py` = main Python code
- Put your video file in this same folder.

## Your current video name

The code is set to use:

```text
reor21 (1).h264
```

So your folder should look like:

```text
drone_project/
├── drone_detection.py
├── reor21 (1).h264
```

## Install required libraries

Open VS Code terminal inside this folder and run:

```bash
python3 -m pip install opencv-python numpy
```

## Run

```bash
python3 drone_detection.py
```

## Output

After running, it will create:

```text
output_detected.mp4
```

## If .h264 does not open

Install ffmpeg:

```bash
brew install ffmpeg
```

Convert the video:

```bash
ffmpeg -i "reor21 (1).h264" input_video.mp4
```

Then open `drone_detection.py` and change this line:

```python
VIDEO_PATH = "reor21 (1).h264"
```

to:

```python
VIDEO_PATH = "input_video.mp4"
```

Then run again:

```bash
python3 drone_detection.py
```
