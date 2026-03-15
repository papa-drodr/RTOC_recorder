import os
from datetime import datetime

import cv2 as cv
import torch
import torchvision.transforms as transforms
from torchvision.models import ResNet18_Weights, resnet18


# ------------------------
# model
# ------------------------
def load_model():
    print("Getting ResNet18")
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.eval()
    class_names = weights.meta["categories"]

    # pipeline for imagenette2
    preprocess = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    return model, preprocess, class_names


# ------------------------
# predictor
# ------------------------
def predictor(model, class_names, input_tensor):
    with torch.no_grad():
        output = model(input_tensor)

    prob = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_catid = torch.topk(prob, 1)

    label = class_names[top_catid]
    score = top_prob.item() * 100

    return label, score


# ------------------------
# Video_Recorder
# ------------------------
def Video_Recorder(video_file, model, preprocess, class_names):
    video = cv.VideoCapture(video_file)

    if video.isOpened():
        print("video connecting")

        target_x, target_y = 200, 200
        target_w, target_h = 50, 50

        # fps = video.get(cv.CAP_PROP_FPS)
        # frame = int(video.get(cv.CAP_PROP_FRAME_COUNT))
        # print(fps, frame) (900000.0, -9223372036854775808)

        # video record val
        is_recording = False
        video_writer = None

        while True:
            valid, img = video.read()
            if not valid:
                print("Can't get frame")
                break

            full_h, full_w, _ = img.shape  # (480, 640, 3)

            target_img = img[  # target for model
                target_y : target_y + target_h, target_x : target_x + target_w
            ]
            cv.rectangle(
                img,
                (target_x, target_y),
                (target_x + target_w, target_y + target_h),
                (0, 0, 255),
                2,
            )

            # CV: BGR -> RGB
            rgb_img = cv.cvtColor(target_img, cv.COLOR_BGR2RGB)

            # preprocess and make tensor
            input_tensor = preprocess(rgb_img).unsqueeze(0)

            # get label and score
            label, score = predictor(model, class_names, input_tensor)

            text = f"{label}: {score:.1f}"
            color = (0, 255, 0) if score > 50 else (0, 0, 255)
            cv.putText(  # result text
                img,
                text,
                (20, 40),
                cv.FONT_HERSHEY_SIMPLEX,
                1,
                (50, 50, 50),
                1,
                cv.LINE_AA,
            )
            cv.putText(
                img, text, (20, 40), cv.FONT_HERSHEY_SIMPLEX, 1, color, 1, cv.LINE_AA
            )

            # recorder text and circle
            if is_recording and video_writer is not None:
                video_writer.write(img)
                cv.circle(img, (full_w - 60, 40), 10, (0, 0, 255), -1)
                cv.putText(
                    img,
                    "REC",
                    (full_w - 140, 50),
                    cv.FONT_HERSHEY_SIMPLEX,
                    1,
                    (50, 50, 50),
                    2,
                    cv.LINE_AA,
                )
                cv.putText(
                    img,
                    "REC",
                    (full_w - 140, 50),
                    cv.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    1,
                    cv.LINE_AA,
                )
            else:
                cv.putText(
                    img,
                    "PREVIEW",
                    (full_w - 140, 50),
                    cv.FONT_HERSHEY_SIMPLEX,
                    1,
                    (50, 50, 50),
                    2,
                    cv.LINE_AA,
                )
                cv.putText(
                    img,
                    "PREVIEW",
                    (full_w - 140, 50),
                    cv.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    1,
                    cv.LINE_AA,
                )

            cv.imshow("RTOC Recorder", img)

            key = cv.waitKey(1) & 0xFF
            if key == 27:  # ESC
                video.release()
                break
            elif key == ord("w"):  # move target box
                if target_y > 0:
                    target_y -= 4
            elif key == ord("s"):
                if target_y + target_h < full_h:
                    target_y += 4
            elif key == ord("a"):
                if target_x > 0:
                    target_x -= 4
            elif key == ord("d"):
                if target_x + target_w < full_w:
                    target_x += 4
            elif key == 32:
                if not is_recording:
                    # record file dir
                    save_dir = "Record_file"

                    # make record file dir
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir)
                        print(f"Making [{save_dir}] dir")

                    # record file path
                    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
                    file_name = f"cctv_{current_time}.avi"
                    save_path = os.path.join(save_dir, file_name)

                    fourcc = cv.VideoWriter_fourcc(*"XVID")
                    video_writer = cv.VideoWriter(
                        save_path, fourcc, 30.0, (full_w, full_h)
                    )
                    is_recording = True
                    print(f"Start recording. [{save_path}].")
                else:
                    is_recording = False
                    video_writer.release()
                    video_writer = None
                    print("Stop recoding.")

        # after loop clear
        if video_writer is not None:
            video_writer.release()
            video.release()
    else:
        print("Can not open video, check video_file")


if __name__ == "__main__":
    video_file = "rtsp://210.99.70.120:1935/live/cctv007.stream"
    my_model, my_preprocess, my_class_names = load_model()
    Video_Recorder(video_file, my_model, my_preprocess, my_class_names)
