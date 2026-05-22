import cv2
import numpy as np

# ============================================================
# Drone/Object Detection in Sky Video WITHOUT ML
# Method: Background subtraction + thresholding + bounding box
# ============================================================

# Your video file name.
# Put the video in the same folder as this Python file.
VIDEO_PATH = "input_video.mp4"

# Output video file name
OUTPUT_PATH = "output_detected.mp4"

# Speed / accuracy settings
RESIZE_SCALE = 0.5
FRAME_SKIP = 2

THRESHOLD_VALUE = 25
MIN_AREA = 20
MAX_AREA = 3000

BACKGROUND_UPDATE_RATE = 0.01


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Could not open video file.")
        print("Make sure your video is in the same folder and named exactly:")
        print(VIDEO_PATH)
        return

    ret, first_frame = cap.read()

    if not ret:
        print("Error: Could not read first frame.")
        print("Your .h264 video may need conversion to .mp4.")
        print('Try: ffmpeg -i "reor21 (1).h264" input_video.mp4')
        return

    first_frame = cv2.resize(first_frame, None, fx=RESIZE_SCALE, fy=RESIZE_SCALE)
    first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    first_gray = cv2.GaussianBlur(first_gray, (5, 5), 0)

    background = first_gray.astype("float")

    height, width = first_frame.shape[:2]

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 20

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps / FRAME_SKIP, (width, height))

    frame_index = 0
    processed_frames = 0

    print("Processing started...")
    print("Press q in the video window to stop.")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_index += 1

        if frame_index % FRAME_SKIP != 0:
            continue

        frame = cv2.resize(frame, None, fx=RESIZE_SCALE, fy=RESIZE_SCALE)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        diff = cv2.absdiff(gray, cv2.convertScaleAbs(background))

        _, thresh = cv2.threshold(diff, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)

        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.erode(thresh, kernel, iterations=1)
        thresh = cv2.dilate(thresh, kernel, iterations=2)

        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < MIN_AREA or area > MAX_AREA:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            aspect_ratio = w / float(h)
            if aspect_ratio < 0.3 or aspect_ratio > 4.0:
                continue

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.putText(
                frame,
                "Drone/Object",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        cv2.accumulateWeighted(gray, background, BACKGROUND_UPDATE_RATE)

        out.write(frame)
        processed_frames += 1

        cv2.imshow("Drone Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("Done.")
    print("Processed frames:", processed_frames)
    print("Output saved as:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
