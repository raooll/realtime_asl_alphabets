'''
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
'''
#
# Blaze Demo Application: single-hand tracking + Kaggle ASL fingerspelling sequence recognition
#
# References:
#   https://www.github.com/AlbertaBeef/blaze_app_python
#   https://www.github.com/AlbertaBeef/blaze_tutorial/tree/2023.1
#

import json
import numpy as np
import cv2
import os
from datetime import datetime
import itertools

from ctypes import *
from typing import List
import pathlib
import sys
import argparse
import glob
import subprocess
import re

import getpass
import socket
user = getpass.getuser()
host = socket.gethostname()
user_host_descriptor = user+"@"+host
print("[INFO] user@hosthame : ",user_host_descriptor)

sys.path.append(os.path.abspath('blaze_common/'))
sys.path.append(os.path.abspath('blaze_tflite/'))
sys.path.append(os.path.abspath('blaze_pytorch/'))
sys.path.append(os.path.abspath('blaze_vitisai/'))
sys.path.append(os.path.abspath('blaze_hailo/'))
sys.path.append(os.path.abspath('blaze_onnx/'))
sys.path.append(os.path.abspath('blaze_rpp/'))
sys.path.append(os.path.abspath('blaze_tflite_qnn/'))
sys.path.append(os.path.abspath('blaze_qairt/'))

supported_targets = {
    "blaze_tflite": False,
    "blaze_tflite_quant": False,
    "blaze_pytorch": False,
    "blaze_vitisai": False,
    "blaze_hailo": False,
    "blaze_onnx": False,
    "blaze_tflite_qnn": False,
    "blaze_qairt": False,
    "blaze_rpp": False
}
try:
    from blaze_tflite.blazedetector import BlazeDetector as BlazeDetector_tflite
    from blaze_tflite.blazelandmark import BlazeLandmark as BlazeLandmark_tflite
    print("[INFO] blaze_tflite supported ...")
    supported_targets["blaze_tflite"] = True
except Exception as e:
    print(f"[INFO] blaze_tflite NOT supported ... ({e})")

try:
    from blaze_tflite_quant.blazedetector import BlazeDetector as BlazeDetector_tflite_quant
    from blaze_tflite_quant.blazelandmark import BlazeLandmark as BlazeLandmark_tflite_quant
    print("[INFO] blaze_tflite_quant supported ...")
    supported_targets["blaze_tflite_quant"] = True
except Exception as e:
    print(f"[INFO] blaze_tflite_quant NOT supported ... ({e})")

try:
    from blaze_pytorch.blazedetector import BlazeDetector as BlazeDetector_pytorch
    from blaze_pytorch.blazelandmark import BlazeLandmark as BlazeLandmark_pytorch
    print("[INFO] blaze_pytorch supported ...")
    supported_targets["blaze_pytorch"] = True
except Exception as e:
    print(f"[INFO] blaze_pytorch NOT supported ... ({e})")

try:
    from blaze_vitisai.blazedetector import BlazeDetector as BlazeDetector_vitisai
    from blaze_vitisai.blazelandmark import BlazeLandmark as BlazeLandmark_vitisai
    print("[INFO] blaze_vitisai supported ...")
    supported_targets["blaze_vitisai"] = True

    def detect_dpu_architecture():
        proc = subprocess.run(['xdputil','query'], capture_output=True, encoding='utf8')
        for line in proc.stdout.splitlines():
            if 'DPU Arch' in line:
                dpu_re_search = re.search('DPUCZDX8G_ISA0_(.+?)_', line)
                if dpu_re_search == None:
                    dpu_re_search = re.search('DPUCZDX8G_ISA1_(.+?)_', line)
                if dpu_re_search == None:
                    dpu_re_search = re.search('DPUCZDX8G_ISA1_(.+?)"', line)
                if dpu_re_search == None:
                    dpu_re_search = re.search('DPUCV2DX8G_ISA1_(.+?)"', line)
                dpu_arch = dpu_re_search.group(1)
                return dpu_arch

    dpu_arch = detect_dpu_architecture()
    print("[INFO] DPU Architecture : ",dpu_arch)
except Exception as e:
    print(f"[INFO] blaze_vitisai NOT supported ... ({e})")
    dpu_arch = "B?"

try:
    from blaze_hailo.hailo_inference import HailoInference
    hailo_infer = HailoInference()
    from blaze_hailo.blazedetector import BlazeDetector as BlazeDetector_hailo
    from blaze_hailo.blazelandmark import BlazeLandmark as BlazeLandmark_hailo
    print("[INFO] blaze_hailo supported ...")
    supported_targets["blaze_hailo"] = True
except Exception as e:
    print(f"[INFO] blaze_hailo NOT supported ... ({e})")

try:
    from blaze_onnx.blazedetector import BlazeDetector as BlazeDetector_onnx
    from blaze_onnx.blazelandmark import BlazeLandmark as BlazeLandmark_onnx
    print("[INFO] blaze_onnx supported ...")
    supported_targets["blaze_onnx"] = True
except Exception as e:
    print(f"[INFO] blaze_onnx NOT supported ... ({e})")

try:
    from blaze_tflite_qnn.blazedetector import BlazeDetector as BlazeDetector_tflite_qnn
    from blaze_tflite_qnn.blazelandmark import BlazeLandmark as BlazeLandmark_tflite_qnn
    print("[INFO] blaze_tflite_qnn supported ...")
    supported_targets["blaze_tflite_qnn"] = True
except Exception as e:
    print(f"[INFO] blaze_tflite_qnn NOT supported ... ({e})")

try:
    from blaze_qairt.blazedetector import BlazeDetector as BlazeDetector_qairt
    from blaze_qairt.blazelandmark import BlazeLandmark as BlazeLandmark_qairt
    print("[INFO] blaze_qairt supported ...")
    supported_targets["blaze_qairt"] = True
except Exception as e:
    print(f"[INFO] blaze_qairt NOT supported ... ({e})")

try:
    from blaze_rpp.blazedetector import BlazeDetector as BlazeDetector_rpp
    from blaze_rpp.blazelandmark import BlazeLandmark as BlazeLandmark_rpp
    print("[INFO] blaze_rpp supported ...")
    supported_targets["blaze_rpp"] = True
except Exception as e:
    print(f"[INFO] blaze_rpp NOT supported ... ({e})")


from visualization import draw_detections, draw_landmarks, draw_roi
from visualization import HAND_CONNECTIONS, FACE_CONNECTIONS, POSE_FULL_BODY_CONNECTIONS, POSE_UPPER_BODY_CONNECTIONS
from visualization import draw_detection_scores
from visualization import draw_stacked_bar_chart, stacked_bar_latency_colors, stacked_bar_performance_colors
from utils_linux import get_media_dev_by_name, get_video_dev_by_name

from timeit import default_timer as timer


# --- ASL fingerspelling sequence recognizer (Kaggle Transformer TFLite) ---
ASL_NUM_FEATURES = 156
ASL_FRAME_LEN = 128
ASL_POSE_INDICES = [13, 15, 17, 19, 21, 14, 16, 18, 20, 22]


class ASLSequenceRecognizer:
    """
    Wrapper for the Kaggle notebook's TFLite signature.

    The model accepts a variable-length sequence shaped [T, 156].
    The TFLite wrapper itself performs dominant-hand selection,
    normalization, 128-frame resize/padding and autoregressive decoding.
    """
    def __init__(self, model_path: str, labels_path: str):
        self.enabled = False
        self.runner = None
        self.idx_to_char = {}

        if labels_path and os.path.exists(labels_path):
            try:
                with open(labels_path, "r", encoding="utf-8") as f:
                    char_to_idx = json.load(f)
                self.idx_to_char = {
                    int(index): str(char)
                    for char, index in char_to_idx.items()
                    if int(index) < 59
                }
                missing = [i for i in range(59) if i not in self.idx_to_char]
                if missing:
                    print(
                        "[WARNING] Label mapping has missing output indices:",
                        missing[:10],
                    )
                print(
                    f"[INFO] Loaded {len(self.idx_to_char)} ASL output labels "
                    f"from '{labels_path}'."
                )
            except Exception as e:
                print(f"[WARNING] Could not load ASL labels '{labels_path}': {e}")

        if not model_path or not os.path.exists(model_path):
            print(f"[WARNING] ASL model not found: '{model_path}'")
            return

        try:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                from tflite_runtime.interpreter import Interpreter

            interpreter = Interpreter(model_path=model_path, num_threads=4)
            interpreter.allocate_tensors()
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()

            if len(input_details) != 1 or input_details[0]["shape"][-1] != ASL_NUM_FEATURES:
                raise ValueError(
                    f"Expected one input with 156 features; got "
                    f"{[d['shape'] for d in input_details]}"
                )

            self.runner = interpreter.get_signature_runner("serving_default")
            self.enabled = True
            print(
                f"[INFO] ASL sequence model loaded: {model_path}; "
                f"input signature {input_details[0].get('shape_signature')}"
            )
        except Exception as e:
            print(f"[WARNING] Failed to load ASL sequence model '{model_path}': {e}")

    def decode(self, frames: np.ndarray) -> str:
        if not self.enabled or self.runner is None:
            raise RuntimeError("ASL sequence model is not loaded.")

        sequence = np.asarray(frames, dtype=np.float32)
        if sequence.ndim != 2 or sequence.shape[1] != ASL_NUM_FEATURES:
            raise ValueError(
                f"Expected [T,156] sequence, got {sequence.shape}"
            )
        if sequence.shape[0] == 0:
            return ""

        # The TFLite signature expects [T, 156], NOT [1, T, 156].
        result = self.runner(inputs=sequence)
        outputs = np.asarray(result["outputs"])

        if outputs.size == 0:
            return ""

        if outputs.ndim == 1:
            token_ids = [int(np.argmax(outputs))]
        else:
            token_ids = np.argmax(outputs, axis=-1).astype(int).tolist()

        return "".join(self.idx_to_char.get(token_id, "") for token_id in token_ids)


def _put_xyz_features(
    row: np.ndarray,
    landmarks: np.ndarray,
    indices,
    x_start: int,
    y_start: int,
    z_start: int,
    frame_width: int,
    frame_height: int,
    z_scale: float,
):
    """Write image-normalized x/y/z coordinates into Kaggle's column layout."""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] <= max(indices) or points.shape[1] < 3:
        return

    selected = points[np.asarray(indices, dtype=np.int32), :3]
    count = len(indices)
    width = max(float(frame_width), 1.0)
    height = max(float(frame_height), 1.0)

    # BlazeLandmarkBase.denormalize_landmarks transforms x/y to image pixels,
    # but leaves z in ROI-normalized units. z_scale converts that ROI z value
    # to the image-width-normalized scale used by MediaPipe training landmarks.
    row[x_start:x_start + count] = selected[:, 0] / width
    row[y_start:y_start + count] = selected[:, 1] / height
    row[z_start:z_start + count] = selected[:, 2] * float(z_scale)


def build_kaggle_asl_frame(
    right_hand,
    left_hand,
    pose_landmarks,
    frame_width: int,
    frame_height: int,
    right_z_scale: float,
    left_z_scale: float,
    pose_z_scale: float,
) -> np.ndarray:
    """
    Build one raw 156-value frame in the exact Kaggle FEATURE_COLUMNS order:
      X: right hand, left hand, pose(13,15,17,19,21,14,16,18,20,22)
      Y: same order
      Z: same order

    Missing landmarks remain NaN intentionally; the model wrapper uses NaNs
    to select the dominant hand, then replaces remaining NaNs with zero.
    """
    row = np.full((ASL_NUM_FEATURES,), np.nan, dtype=np.float32)

    if right_hand is not None:
        _put_xyz_features(
            row, right_hand, range(21),
            0, 52, 104, frame_width, frame_height, right_z_scale
        )
    if left_hand is not None:
        _put_xyz_features(
            row, left_hand, range(21),
            21, 73, 125, frame_width, frame_height, left_z_scale
        )
    if pose_landmarks is not None:
        _put_xyz_features(
            row, pose_landmarks, ASL_POSE_INDICES,
            42, 94, 146, frame_width, frame_height, pose_z_scale
        )

    return row


def blaze_roi_z_scale(roi_affine: np.ndarray, roi_index: int, resolution: int, frame_width: int) -> float:
    """
    Convert Blaze ROI-normalized z to image-width-normalized z.

    denormalize_landmarks() applies the inverse ROI affine only to x/y.
    The norm of the affine's first column gives image pixels per model pixel.
    """
    affine = np.asarray(roi_affine[roi_index], dtype=np.float32)
    pixels_per_model_pixel = float(np.linalg.norm(affine[:, 0]))
    return float(resolution) * pixels_per_model_pixel / max(float(frame_width), 1.0)


# Parameters (tweaked for video)
scale = 1.0
text_fontType = cv2.FONT_HERSHEY_SIMPLEX
text_fontSize = 0.75*scale
text_color    = (0,0,255)
text_lineSize = max( 1, int(2*scale) )
text_lineType = cv2.LINE_AA

# construct the argument parser and parse the arguments
ap = argparse.ArgumentParser()
ap.add_argument('-i', '--input'      , type=str, default="", help="Video input device. Default is auto-detect (first usbcam)")
ap.add_argument('-I', '--testimage'  , default=False, action='store_true', help="Use test image as input (womand_hands.jpg). Default is usbcam")
ap.add_argument('-b', '--blaze'      , type=str,  default="hand,face,pose", help="Command seperated list of targets  (hand, face, pose).  Default is 'hand, face, pose'")
ap.add_argument('-t', '--target'     , type=str,  default="blaze_tflite,blaze_tflite_quant,blaze_pytorch,blaze_vitisai,blaze_hailo,blaze_onnx,blaze_tflite_qnn,blaze_qairt,blaze_rpp", help="Command seperated list of targets (blaze_tflite,blaze_tflite_quant,blaze_pytorch,blaze_vitisai,blaze_hailo,blaze_onnx,blaze_tflite_qnn,blaze_qairt,blaze_rpp).  Default is 'blaze_tflite,blaze_tflite_quant,blaze_pytorch,blaze_vitisai,blaze_hailo,blaze_rpp'")
ap.add_argument('-p', '--pipeline'   , type=str,  default="all", help="Command seperated list of pipelines (Use --list to get list of targets). Default is 'all'")
ap.add_argument('-l', '--list'       , default=False, action='store_true', help="List pipelines.")
ap.add_argument('-v', '--verbose'    , default=False, action='store_true', help="Enable Verbose mode. Default is off")
ap.add_argument('-d', '--debug'      , default=False, action='store_true', help="Enable Debug mode. Default is off")
ap.add_argument('-w', '--withoutview', default=False, action='store_true', help="Disable Output viewing. Default is on")
ap.add_argument('-z', '--profilelog' , default=False, action='store_true', help="Enable Profile Log (Latency). Default is off")
ap.add_argument('-y', '--profileview', default=False, action='store_true', help="Enable Profile View (Latency). Default is off")
ap.add_argument('-f', '--fps'        , default=False, action='store_true', help="Enable FPS display. Default is off")
ap.add_argument('--asl-model'        , type=str,  default="./model.tflite", help="Path to ASL .tflite model. Default is './model.tflite'")
ap.add_argument('--asl-labels'       , type=str,  default="./character_to_prediction_index.json", help="Path to ASL label mapping JSON or text file")
ap.add_argument('--asl-max-frames'  , type=int,  default=384, help="Maximum frames buffered for one phrase. Default is 384")
ap.add_argument('--asl-min-frames'  , type=int,  default=24, help="Minimum captured frames required before decoding. Default is 24")
ap.add_argument('--asl-endpoint-frames', type=int, default=20, help="Consecutive frames without a detected hand that end a phrase. Default is 20")
ap.add_argument('--asl-manual'       , default=False, action='store_true', help="Disable automatic phrase endpointing; decode with ENTER")

args = ap.parse_args()

print('Command line options:')
print(' --input        : ', args.input)
print(' --testimage    : ', args.testimage)
print(' --blaze        : ', args.blaze)
print(' --target       : ', args.target)
print(' --pipeline     : ', args.pipeline)
print(' --list         : ', args.list)
print(' --verbose      : ', args.verbose)
print(' --debug        : ', args.debug)
print(' --withoutview  : ', args.withoutview)
print(' --profilelog   : ', args.profilelog)
print(' --profileview  : ', args.profileview)
print(' --fps          : ', args.fps)
print(' --asl-model    : ', args.asl_model)
print(' --asl-labels   : ', args.asl_labels)
print(' --asl-max-frames: ', args.asl_max_frames)
print(' --asl-min-frames: ', args.asl_min_frames)
print(' --asl-endpoint-frames: ', args.asl_endpoint_frames)
print(' --asl-manual: ', args.asl_manual)

asl_recognizer = ASLSequenceRecognizer(args.asl_model, args.asl_labels)
if asl_recognizer.enabled:
    print(
        "[INFO] Single-hand mode: only the highest-confidence hand is tracked. "
        "Pose landmarks are not collected; the Kaggle model may be less accurate "
        "than its original hand+pose configuration.",
        flush=True,
    )
asl_sequence_frames = []
asl_capture_active = False
asl_recognized_text = ""
asl_buffer_full = False
asl_no_hand_frames = 0


def decode_asl_sequence(recognizer, frames, min_frames, current_text, reason):
    """Decode one completed phrase and return updated text plus decoded text."""
    if len(frames) < max(1, min_frames):
        print(
            f"[ASL] Skipping {reason}: only {len(frames)} frames "
            f"(minimum {min_frames}).",
            flush=True,
        )
        return current_text, ""

    sequence = np.stack(frames).astype(np.float32)
    valid_right = int(np.isfinite(sequence[:, 0:21]).all(axis=1).sum())
    valid_left = int(np.isfinite(sequence[:, 21:42]).all(axis=1).sum())
    valid_pose = int(np.isfinite(sequence[:, 42:52]).all(axis=1).sum())

    decoded = recognizer.decode(sequence)
    current_text += decoded
    print(
        f"[ASL] {reason}: '{decoded}' | "
        f"frames={len(sequence)}, right-hand={valid_right}, "
        f"left-hand={valid_left}, pose={valid_pose} | "
        f"Text: '{current_text}'",
        flush=True,
    )
    return current_text, decoded


blaze_pipelines = [
    { "blaze": "hand", "pipeline": "tfl_hand_v0_07"       , "model1": "blaze_tflite/models/palm_detection_without_custom_op.tflite", "model2": "blaze_tflite/models/hand_landmark_v0_07.tflite" },
    { "blaze": "hand", "pipeline": "tfl_hand_v0_10_lite"  , "model1": "blaze_tflite/models/palm_detection_lite.tflite",              "model2": "blaze_tflite/models/hand_landmark_lite.tflite" },
    { "blaze": "hand", "pipeline": "tfl_hand_v0_10_full"  , "model1": "blaze_tflite/models/palm_detection_full.tflite",              "model2": "blaze_tflite/models/hand_landmark_full.tflite" },
    { "blaze": "hand", "pipeline": "pyt_hand_v0_07"       , "model1": "blaze_pytorch/models/blazepalm.pth",                          "model2": "blaze_pytorch/models/blazehand_landmark.pth" },
    { "blaze": "hand", "pipeline": "vai_hand_v0_07"       , "model1": "blaze_vitisai/models/BlazePalm/"+dpu_arch+"/BlazePalm.xmodel","model2": "blaze_vitisai/models/BlazeHandLandmark/"+dpu_arch+"/BlazeHandLandmark.xmodel" },
    { "blaze": "hand", "pipeline": "hai_hand_v0_07"       , "model1": "blaze_hailo/models/palm_detection_v0_07.hef",                 "model2": "blaze_hailo/models/hand_landmark_v0_07.hef" },
    { "blaze": "hand", "pipeline": "hai_hand_v0_10_lite"  , "model1": "blaze_hailo/models/palm_detection_lite.hef",                  "model2": "blaze_hailo/models/hand_landmark_lite.hef" },
    { "blaze": "hand", "pipeline": "hai_hand_v0_10_full"  , "model1": "blaze_hailo/models/palm_detection_full.hef",                  "model2": "blaze_hailo/models/hand_landmark_full.hef" },
    { "blaze": "hand", "pipeline": "onnx_hand_v0_07"      , "model1": "blaze_onnx/models/palm_detection_v0_07.onnx",                 "model2": "blaze_onnx/models/hand_landmark_v0_07.onnx" },
    { "blaze": "hand", "pipeline": "onnx_hand_v0_10_lite" , "model1": "blaze_onnx/models/palm_detection_lite.onnx",                  "model2": "blaze_onnx/models/hand_landmark_lite.onnx" },
    { "blaze": "hand", "pipeline": "onnx_hand_v0_10_full" , "model1": "blaze_onnx/models/palm_detection_full.onnx",                  "model2": "blaze_onnx/models/hand_landmark_full.onnx" },
    { "blaze": "hand", "pipeline": "tflqnn_hand_v0_07"    , "model1": "blaze_tflite_qnn/models/palm_detection_v0_07.tflite",         "model2": "blaze_tflite_qnn/models/hand_landmark_v0_07.tflite" },
    { "blaze": "hand", "pipeline": "tflqnn_hand_v0_10_lite","model1": "blaze_tflite_qnn/models/palm_detection_lite.tflite",          "model2": "blaze_tflite_qnn/models/hand_landmark_lite.tflite" },
    { "blaze": "hand", "pipeline": "tflqnn_hand_v0_10_full","model1": "blaze_tflite_qnn/models/palm_detection_full.tflite",          "model2": "blaze_tflite_qnn/models/hand_landmark_full.tflite" },
    { "blaze": "hand", "pipeline": "qairt_hand_v0_07"     , "model1": "blaze_qairt/models/palm_detection_v0_07.bin",                 "model2": "blaze_qairt/models/hand_landmark_v0_07.bin" },
    { "blaze": "hand", "pipeline": "qairt_hand_v0_10_lite", "model1": "blaze_qairt/models/palm_detection_lite.bin",                  "model2": "blaze_qairt/models/hand_landmark_lite.bin" },
    { "blaze": "hand", "pipeline": "qairt_hand_v0_10_full", "model1": "blaze_qairt/models/palm_detection_full.bin",                  "model2": "blaze_qairt/models/hand_landmark_full.bin" },
    { "blaze": "hand", "pipeline": "rpp_hand_v0_07"       , "model1": "blaze_rpp/models/palm_detection_v0_07_sim.onnx",              "model2": "blaze_rpp/models/hand_landmark_v0_07_sim.onnx" },
    { "blaze": "hand", "pipeline": "rpp_hand_v0_10_lite"  , "model1": "blaze_rpp/models/palm_detection_lite_sim.onnx",               "model2": "blaze_rpp/models/hand_landmark_lite_sim.onnx" },
    { "blaze": "hand", "pipeline": "rpp_hand_v0_10_full"  , "model1": "blaze_rpp/models/palm_detection_full_sim.onnx",               "model2": "blaze_rpp/models/hand_landmark_full_sim.onnx" },
    { "blaze": "face", "pipeline": "tfl_face_v0_07_front" , "model1": "blaze_tflite/models/face_detection_front_v0_07.tflite",       "model2": "blaze_tflite/models/face_landmark_v0_07.tflite" },
    { "blaze": "face", "pipeline": "tfl_face_v0_07_back"  , "model1": "blaze_tflite/models/face_detection_back_v0_07.tflite",        "model2": "blaze_tflite/models/face_landmark_v0_07.tflite" },
    { "blaze": "face", "pipeline": "tfl_face_v0_10_short" , "model1": "blaze_tflite/models/face_detection_short_range.tflite",       "model2": "blaze_tflite/models/face_landmark.tflite" },
    { "blaze": "face", "pipeline": "tfl_face_v0_10_full"  , "model1": "blaze_tflite/models/face_detection_full_range.tflite",        "model2": "blaze_tflite/models/face_landmark.tflite" },
    { "blaze": "face", "pipeline": "tfl_face_v0_10_sparse", "model1": "blaze_tflite/models/face_detection_full_range_sparse.tflite", "model2": "blaze_tflite/models/face_landmark.tflite" },
    { "blaze": "face", "pipeline": "pyt_face_v0_07_front" , "model1": "blaze_pytorch/models/blazeface.pth",                          "model2": "blaze_pytorch/models/blazeface_landmark.pth" },
    { "blaze": "face", "pipeline": "pyt_face_v0_07_back"  , "model1": "blaze_pytorch/models/blazefaceback.pth",                      "model2": "blaze_pytorch/models/blazeface_landmark.pth" },
    { "blaze": "face", "pipeline": "hai_face_v0_10_short" , "model1": "blaze_hailo/models/face_detection_short_range.hef",           "model2": "blaze_hailo/models/face_landmark.hef" },
    { "blaze": "face", "pipeline": "hai_face_v0_10_full"  , "model1": "blaze_hailo/models/face_detection_full_range.hef",            "model2": "blaze_hailo/models/face_landmark.hef" },
    { "blaze": "face", "pipeline": "onnx_face_v0_07_front", "model1": "blaze_onnx/models/face_detection_front_v0_07.onnx",           "model2": "blaze_onnx/models/face_landmark_v0_07.onnx" },
    { "blaze": "face", "pipeline": "onnx_face_v0_07_back" , "model1": "blaze_onnx/models/face_detection_back_v0_07.onnx",            "model2": "blaze_onnx/models/face_landmark_v0_07.onnx" },
    { "blaze": "face", "pipeline": "onnx_face_v0_10_short", "model1": "blaze_onnx/models/face_detection_short_range.onnx",           "model2": "blaze_onnx/models/face_landmark.onnx" },
    { "blaze": "face", "pipeline": "onnx_face_v0_10_full" , "model1": "blaze_onnx/models/face_detection_full_range.onnx",            "model2": "blaze_onnx/models/face_landmark.onnx" },
    { "blaze": "face", "pipeline": "qairt_face_v0_10_short","model1": "blaze_qairt/models/face_detection_short_range.bin",           "model2": "blaze_qairt/models/face_landmark.bin" },
    { "blaze": "face", "pipeline": "qairt_face_v0_10_full" ,"model1": "blaze_qairt/models/face_detection_full_range.bin",            "model2": "blaze_qairt/models/face_landmark.bin" },
    { "blaze": "face", "pipeline": "rpp_face_v0_07_front" , "model1": "blaze_rpp/models/face_detection_front_v0_07_sim.onnx",        "model2": "blaze_rpp/models/face_landmark_v0_07_sim.onnx" },
    { "blaze": "face", "pipeline": "rpp_face_v0_07_back"  , "model1": "blaze_rpp/models/face_detection_back_v0_07_sim.onnx",         "model2": "blaze_rpp/models/face_landmark_v0_07_sim.onnx" },
    { "blaze": "face", "pipeline": "rpp_face_v0_10_short" , "model1": "blaze_rpp/models/face_detection_short_range_sim.onnx",        "model2": "blaze_rpp/models/face_landmark_sim.onnx" },
    { "blaze": "face", "pipeline": "rpp_face_v0_10_full"  , "model1": "blaze_rpp/models/face_detection_full_range_sim.onnx",         "model2": "blaze_rpp/models/face_landmark_sim.onnx" },
    { "blaze": "pose", "pipeline": "tfl_pose_v0_10_lite"  , "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_tflite/models/pose_landmark_lite.tflite" },
    { "blaze": "pose", "pipeline": "tfl_pose_v0_10_full"  , "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_tflite/models/pose_landmark_full.tflite" },
    { "blaze": "pose", "pipeline": "tfl_pose_v0_10_heavy" , "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_tflite/models/pose_landmark_heavy.tflite" },
    { "blaze": "pose", "pipeline": "tfl_pose_v0_07_upper" , "model1": "blaze_tflite/models/pose_detection_v0_07.tflite",             "model2": "blaze_tflite/models/pose_landmark_v0_07_upper_body.tflite" },
    { "blaze": "pose", "pipeline": "tflq_pose_v0_07_upper", "model1": "blaze_tflite_quant/models/pose_detection_128x128_full_integer_quant.tflite","model2": "blaze_tflite_quant/models/pose_landmark_upper_body_256x256_full_integer_quant.tflite" },
    { "blaze": "pose", "pipeline": "tflh_pose_v0_07_upper", "model1": "blaze_tflite/models/pose_detection_v0_07.tflite","model2": "blaze_tflite_quant/models/pose_landmark_upper_body_256x256_full_integer_quant.tflite" },
    { "blaze": "pose", "pipeline": "tflq_pose_v0_10_upper", "model1": "blaze_tflite_quant/models/pose_detection_full_quant.tflite",  "model2": "blaze_tflite_quant/models/pose_landmark_full_quant.tflite" },
    { "blaze": "pose", "pipeline": "pyt_pose_v0_07"       , "model1": "blaze_pytorch/models/blazepose.pth",                          "model2": "blaze_pytorch/models/blazepose_landmark.pth" },
    { "blaze": "pose", "pipeline": "hai_pose_v0_10_lite"  , "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_hailo/models/pose_landmark_lite.hef" },
    { "blaze": "pose", "pipeline": "onnx_pose_v0_10_lite" , "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_onnx/models/pose_landmark_lite.onnx" },
    { "blaze": "pose", "pipeline": "onnx_pose_v0_10_full" , "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_onnx/models/pose_landmark_full.onnx" },
    { "blaze": "pose", "pipeline": "onnx_pose_v0_10_heavy", "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_onnx/models/pose_landmark_heavy.onnx" },
    { "blaze": "pose", "pipeline": "qairt_pose_v0_10_lite", "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_qairt/models/pose_landmark_lite.bin" },
    { "blaze": "pose", "pipeline": "qairt_pose_v0_10_full", "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_qairt/models/pose_landmark_full.bin" },
    { "blaze": "pose", "pipeline": "qairt_pose_v0_10_heavy","model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_qairt/models/pose_landmark_heavy.bin" },
    { "blaze": "pose", "pipeline": "rpp_pose_v0_10_lite"  , "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_rpp/models/pose_landmark_lite_sim.onnx" },
    { "blaze": "pose", "pipeline": "rpp_pose_v0_10_full"  , "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_rpp/models/pose_landmark_full_sim.onnx" },
    { "blaze": "pose", "pipeline": "rpp_pose_v0_10_heavy" , "model1": "blaze_tflite/models/pose_detection.tflite",                   "model2": "blaze_rpp/models/pose_landmark_heavy_sim.onnx" }
]
nb_blaze_pipelines = len(blaze_pipelines)

if args.list:
   print("")
   print("List of target pipelines:")
   for i in range(nb_blaze_pipelines):
      print("%02d %s %s"%(i,
         blaze_pipelines[i]["pipeline"].ljust(25),
         blaze_pipelines[i]["model1"])
         )
      print("%s %s"%("".ljust(2+1+25),
         blaze_pipelines[i]["model2"])
         )
   print("")
   exit()


bInputImage = False
bInputVideo = False
bInputCamera = True

if os.path.exists(args.input):
    print("[INFO] Input exists : ",args.input)
    file_name, file_extension = os.path.splitext(args.input)
    file_extension = file_extension.lower()
    print("[INFO] Input type : ",file_extension)
    if file_extension == ".jpg" or file_extension == ".png" or file_extension == ".tif":
        bInputImage = True
        bInputVideo = False
        bInputCamera = False
    if file_extension == ".mov" or file_extension == ".mp4":
        bInputImage = False
        bInputVideo = True
        bInputCamera = False

if bInputCamera == True:
    print("[INFO] Searching for USB camera ...")
    dev_video = get_video_dev_by_name("uvcvideo")
    dev_media = get_media_dev_by_name("uvcvideo")
    print(dev_video)
    print(dev_media)

    if args.input != "":
        input_video = args.input
    elif dev_video != None:
        input_video = dev_video
    else:
        input_video = 0

    # Camera nodes such as /dev/video0 must use V4L2 explicitly on Linux.
    # CAP_ANY may select FFmpeg for a device path, which can open the node
    # but fail to dequeue frames on some OpenCV builds.
    cap = cv2.VideoCapture(input_video, cv2.CAP_V4L2)
    frame_width = 640
    frame_height = 480

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {input_video} using V4L2")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

    # Prefer MJPEG for USB cameras such as the Logitech BRIO when supported.
    # The camera can fall back to its default pixel format if MJPG is rejected.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    print(
        "[INFO] input : camera", input_video,
        "requested (", frame_width, ",", frame_height, ")",
        "actual (", actual_width, ",", actual_height, ")",
        "backend:", cap.getBackendName(),
        "fourcc:", actual_fourcc,
        flush=True,
    )

if bInputVideo == True:
    cap = cv2.VideoCapture(args.input)
    frame_width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    frame_height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print("[INFO] input : video ",args.input," (",frame_width,",",frame_height,")")

if bInputImage == True:
    image = cv2.imread(args.input)
    frame_height,frame_width,_ = image.shape
    print("[INFO] input : image ",args.input," (",frame_width,",",frame_height,")")

output_dir = './captured-images'

profile_csv = './blaze_detect_live.csv'
if os.path.isfile(profile_csv):
    f_profile_csv = open(profile_csv, "a")
    print("[INFO] Appending to existing profiling results file :",profile_csv)
else:
    f_profile_csv = open(profile_csv, "w")
    print("[INFO] Creating new profiling results file :",profile_csv)
    f_profile_csv.write("time,user,hostname,pipeline,detector_qty,resize,detector_pre,detector_model,detector_post,extract_roi,landmark_pre,landmark_model,landmark_post,annotate,total,fps\n")

if not os.path.exists(output_dir):
    os.mkdir(output_dir)


nb_active_pipelines = 0
for i in range(nb_blaze_pipelines):
    blaze    = blaze_pipelines[i]["blaze"]
    pipeline = blaze_pipelines[i]["pipeline"]
    model1   = blaze_pipelines[i]["model1"]
    model2   = blaze_pipelines[i]["model2"]

    blaze_pipelines[i]["supported"] = False
    blaze_pipelines[i]["selected"] = False

    target1 = re.search('(.+?)/', model1).group(1)
    target2 = re.search('(.+?)/', model2).group(1)

    if blaze in args.blaze and target1 in args.target and target2 in args.target and (pipeline in args.pipeline or args.pipeline == "all"):
        blaze_pipelines[i]["selected"] = True
        if args.debug:
            print("[blaze_detect_live] Pipeline ",pipeline," selected.")

    if supported_targets[target1]==True and supported_targets[target2]==True and blaze_pipelines[i]["selected"] == True:
        if blaze=="hand":
            detector_type = "blazepalm"
            landmark_type = "blazehandlandmark"
        elif blaze=="face":
            detector_type = "blazeface"
            landmark_type = "blazefacelandmark"
        elif blaze=="pose":
            detector_type = "blazepose"
            landmark_type = "blazeposelandmark"
        else:
            print("[ERROR] Invalid Blaze application : ",blaze,".  MUST be one of hand,face,pose.")

        if target1=="blaze_tflite":
            blaze_detector = BlazeDetector_tflite(detector_type)
        elif target1=="blaze_tflite_quant":
            blaze_detector = BlazeDetector_tflite_quant(detector_type)
        elif target1=="blaze_pytorch":
            blaze_detector = BlazeDetector_pytorch(detector_type)
        elif target1=="blaze_vitisai":
            blaze_detector = BlazeDetector_vitisai(detector_type)
        elif target1=="blaze_hailo":
            blaze_detector = BlazeDetector_hailo(detector_type,hailo_infer)
        elif target1=="blaze_onnx":
            blaze_detector = BlazeDetector_onnx(detector_type)
        elif target1=="blaze_tflite_qnn":
            blaze_detector = BlazeDetector_tflite_qnn(detector_type)
        elif target1=="blaze_qairt":
            blaze_detector = BlazeDetector_qairt(detector_type)
        elif target1=="blaze_rpp":
            blaze_detector = BlazeDetector_rpp(detector_type)
        else:
            print("[ERROR] Invalid target : ",target1,".  MUST be a valid blaze_* directory.")

        if target2=="blaze_tflite":
            blaze_landmark = BlazeLandmark_tflite(landmark_type)
        elif target2=="blaze_tflite_quant":
            blaze_landmark = BlazeLandmark_tflite_quant(landmark_type)
        elif target2=="blaze_pytorch":
            blaze_landmark = BlazeLandmark_pytorch(landmark_type)
        elif target2=="blaze_vitisai":
            blaze_landmark = BlazeLandmark_vitisai(landmark_type)
        elif target2=="blaze_hailo":
            blaze_landmark = BlazeLandmark_hailo(landmark_type,hailo_infer)
        elif target2=="blaze_onnx":
            blaze_landmark = BlazeLandmark_onnx(landmark_type)
        elif target2=="blaze_tflite_qnn":
            blaze_landmark = BlazeLandmark_tflite_qnn(landmark_type)
        elif target2=="blaze_qairt":
            blaze_landmark = BlazeLandmark_qairt(landmark_type)
        elif target2=="blaze_rpp":
            blaze_landmark = BlazeLandmark_rpp(landmark_type)
        else:
            print("[ERROR] Invalid target : ",target1,".  MUST be a valid blaze_* directory.")

        try:
            blaze_detector.set_debug(debug=args.verbose)
            blaze_detector.load_model(model1)

            blaze_landmark.set_debug(debug=args.verbose)
            blaze_landmark.load_model(model2)

            blaze_pipelines[i]["supported"]     = True
            blaze_pipelines[i]["detector_type"] = detector_type
            blaze_pipelines[i]["detector"]      = blaze_detector
            blaze_pipelines[i]["landmark_type"] = landmark_type
            blaze_pipelines[i]["landmark"]      = blaze_landmark
            blaze_pipelines[i]["thresh_confidence"] = 0.5

            print("[blaze_detect_live] Pipeline ",pipeline," supported and initialized.")

            nb_active_pipelines += 1
        except Exception as e:
            blaze_pipelines[i]["supported"]     = False
            blaze_pipelines[i]["detector_type"] = detector_type
            blaze_pipelines[i]["detector"]      = None
            blaze_pipelines[i]["landmark_type"] = landmark_type
            blaze_pipelines[i]["landmark"]      = None
            blaze_pipelines[i]["thresh_confidence"] = 0.5

            print(f"[blaze_detect_live] Pipeline {pipeline} FAILED to initialize ({e})")


if nb_active_pipelines == 0:
    print("[ERROR] no active pipelines !")
    exit()
print("[INFO] ",nb_active_pipelines," active pipelines")

bStep = False
bPause = False
bWrite = False

bUseImage = args.testimage
bMirrorImage = False
bShowDetection = True
bShowExtractROI = True
bShowLandmarks = True
bShowDebugImage = args.debug
bShowScores = False
bShowFPS = args.fps
bVerbose = args.verbose
bViewOutput = not args.withoutview
bProfileLog = args.profilelog
bProfileView = args.profileview

print(
    "[INFO] OpenCV controls: ENTER=decode ASL sequence | R=discard sequence | "
    "SPACE=add space | G=clear text | Q/ESC=quit | H=mirror | W=capture | "
    "P=pause | C=continue | S=step | A=detections | B=ROI | L=landmarks | "
    "D=debug (optional extra view) | E=scores (optional extra view) | F=FPS | V=verbose | Z=profile log | Y=profile view",
    flush=True,
)

def ignore(x):
    pass

# All selected Blaze pipelines and the ASL recognizer share one display window.
app_main_title = "ASL Fingerspelling"
app_ctrl_title = app_main_title
pipeline_trackbars = {}

if bViewOutput:
    cv2.namedWindow(app_main_title, cv2.WINDOW_NORMAL)
    for pipeline_id in range(nb_blaze_pipelines):
        if blaze_pipelines[pipeline_id]["supported"] and blaze_pipelines[pipeline_id]["selected"]:
            blaze_title = blaze_pipelines[pipeline_id]["pipeline"]

            # Each selected pipeline owns its detector instance. Do not use the
            # lingering `blaze_detector` variable from the model-loading loop.
            pipeline_detector = blaze_pipelines[pipeline_id]["detector"]

            # Some backend implementations do not initialize these threshold
            # attributes in __init__. The live loop and score overlay expect them.
            if not hasattr(pipeline_detector, "min_score_thresh"):
                pipeline_detector.min_score_thresh = 0.5
            if not hasattr(pipeline_detector, "min_suppression_threshold"):
                pipeline_detector.min_suppression_threshold = 0.3

            # OpenCV trackbars belong to the one shared window. Prefix names so
            # hand and pose pipelines can each retain independent thresholds.
            prefix = f"{pipeline_id} {blaze_title}"
            names = {
                "min_score": f"{prefix} MinScore",
                "nms": f"{prefix} NMS",
                "confidence": f"{prefix} Confidence",
            }
            pipeline_trackbars[pipeline_id] = names
            cv2.createTrackbar(
                names["min_score"], app_ctrl_title,
                int(pipeline_detector.min_score_thresh * 100), 100, ignore
            )
            cv2.createTrackbar(
                names["nms"], app_ctrl_title,
                int(pipeline_detector.min_suppression_threshold * 100), 100, ignore
            )
            cv2.createTrackbar(
                names["confidence"], app_ctrl_title,
                int(blaze_pipelines[pipeline_id]["thresh_confidence"] * 100), 100, ignore
            )

image = []
output = []

frame_count = 0

rt_fps_count = 0
rt_fps_time = cv2.getTickCount()
rt_fps_valid = False
rt_fps = 0.0
rt_fps_message = "FPS: {0:.2f}".format(rt_fps)
rt_fps_x = int(10*scale)
rt_fps_y = int((frame_height-10)*scale)

while True:
    if rt_fps_count == 0:
        rt_fps_time = cv2.getTickCount()

    frame_count = frame_count + 1

    if bUseImage:
        frame = cv2.imread('woman_hands.jpg')
        if not (type(frame) is np.ndarray):
            print("[ERROR] cv2.imread('woman_hands.jpg') FAILED !")
            break
    elif bInputImage:
        frame = cv2.imread(args.input)
        if not (type(frame) is np.ndarray):
            print("[ERROR] cv2.imread(",args.input,") FAILED !")
            break
    else:
        flag, frame = cap.read()
        if not flag:
            print("[ERROR] cap.read() FAILEd !")
            break

    if bMirrorImage:
        frame = cv2.flip(frame, 1)

    if bProfileLog or bProfileView:
        prof_title          = ['']*nb_blaze_pipelines
        prof_detector_qty   = np.zeros(nb_blaze_pipelines)
        prof_resize         = np.zeros(nb_blaze_pipelines)
        prof_detector_pre   = np.zeros(nb_blaze_pipelines)
        prof_detector_model = np.zeros(nb_blaze_pipelines)
        prof_detector_post  = np.zeros(nb_blaze_pipelines)
        prof_extract_roi    = np.zeros(nb_blaze_pipelines)
        prof_landmark_pre   = np.zeros(nb_blaze_pipelines)
        prof_landmark_model = np.zeros(nb_blaze_pipelines)
        prof_landmark_post  = np.zeros(nb_blaze_pipelines)
        prof_annotate       = np.zeros(nb_blaze_pipelines)
        prof_total          = np.zeros(nb_blaze_pipelines)
        prof_fps            = np.zeros(nb_blaze_pipelines)
        profile_latency_title     = "Latency (sec)"
        profile_performance_title = "Performance (FPS)"

    # Per-frame raw landmarks for the Kaggle ASL sequence model. In hand-only mode,
    # pose channels remain NaN and the model wrapper handles missing landmarks.
    asl_right_hand = None
    asl_left_hand = None
    asl_right_score = -1.0
    asl_left_score = -1.0
    asl_pose_landmarks = None
    asl_pose_score = -1.0
    asl_right_z_scale = 1.0
    asl_left_z_scale = 1.0
    asl_pose_z_scale = 1.0

    # Draw every selected pipeline onto the same canvas so the user sees one
    # combined camera view rather than one window per detector.
    display_output = frame.copy()

    for pipeline_id in range(nb_blaze_pipelines):

        if blaze_pipelines[pipeline_id]["supported"] and blaze_pipelines[pipeline_id]["selected"]:

            image = frame.copy()

            blaze_detector_type = blaze_pipelines[pipeline_id]["detector_type"]
            blaze_landmark_type = blaze_pipelines[pipeline_id]["landmark_type"]
            blaze_title = blaze_pipelines[pipeline_id]["pipeline"]
            blaze_detector = blaze_pipelines[pipeline_id]["detector"]
            blaze_landmark = blaze_pipelines[pipeline_id]["landmark"]

            app_debug_title = blaze_title+" Debug"
            app_scores_title = blaze_title+" Detection Scores (sigmoid)"

            if bViewOutput:
                trackbars = pipeline_trackbars[pipeline_id]
                thresh_min_score = max(
                    10, cv2.getTrackbarPos(trackbars["min_score"], app_ctrl_title)
                ) * 0.01
                thresh_nms = min(
                    99, cv2.getTrackbarPos(trackbars["nms"], app_ctrl_title)
                ) * 0.01
                thresh_confidence = (
                    cv2.getTrackbarPos(trackbars["confidence"], app_ctrl_title) * 0.01
                )
                blaze_detector.min_score_thresh = thresh_min_score
                blaze_detector.min_suppression_threshold = thresh_nms
                blaze_pipelines[pipeline_id]["thresh_confidence"] = thresh_confidence

            thresh_confidence = blaze_pipelines[pipeline_id]["thresh_confidence"]

            # `output` is shared by the hand and pose pipelines for this frame.
            output = display_output

            start = timer()
            image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            img1,scale1,pad1=blaze_detector.resize_pad(image)
            profile_resize = timer()-start

            if bShowDebugImage:
                debug_img = img1.astype(np.float32)/255.0
                debug_img = cv2.resize(debug_img,(blaze_landmark.resolution,blaze_landmark.resolution))

            normalized_detections = blaze_detector.predict_on_image(img1)

            if bShowScores:
                detection_scores_chart = draw_detection_scores( blaze_detector.detection_scores, blaze_detector.min_score_thresh );
                cv2.imshow(app_scores_title,detection_scores_chart);

            profile_detector_qty = len(normalized_detections)

            if len(normalized_detections) > 0:

                start = timer()
                detections = blaze_detector.denormalize_detections(normalized_detections,scale1,pad1)

                xc,yc,scale,theta = blaze_detector.detection2roi(detections)
                roi_img,roi_affine,roi_box = blaze_landmark.extract_roi(image,xc,yc,theta,scale)
                profile_extract = timer()-start

                landmark_results = blaze_landmark.predict(roi_img)
                handedness_results = []
                if blaze_landmark_type == "blazehandlandmark" and len(landmark_results) == 3:
                    flags, normalized_landmarks, handedness = landmark_results
                    for i in range(len(handedness)):
                        if bMirrorImage == False:
                            handedness[i] = 1.0 - handedness[i]
                        if handedness[i] > 0.5:
                            handedness_results.append("left")
                        else:
                            handedness_results.append("right")
                else:
                    flags, normalized_landmarks = landmark_results[:2]

                if bShowDebugImage:
                    for i in range(roi_img.shape[0]):
                        roi_landmarks = normalized_landmarks[i,:,:].copy()
                        roi_landmarks = roi_landmarks*blaze_landmark.resolution
                        if blaze_landmark_type == "blazehandlandmark":
                            if len(handedness_results) == 0:
                                draw_landmarks(roi_img[i], roi_landmarks[:,:2], HAND_CONNECTIONS, thickness=2, radius=4)
                            elif handedness_results[i] == "left":
                                draw_landmarks(roi_img[i], roi_landmarks[:,:2], HAND_CONNECTIONS, thickness=2, radius=4, color=(0, 255, 0))
                            else:
                                draw_landmarks(roi_img[i], roi_landmarks[:,:2], HAND_CONNECTIONS, thickness=2, radius=4, color=(0, 161, 190))
                        elif blaze_landmark_type == "blazefacelandmark":
                            draw_landmarks(roi_img[i], roi_landmarks[:,:2], FACE_CONNECTIONS, thickness=2, radius=1)
                        elif blaze_landmark_type == "blazeposelandmark":
                            if roi_landmarks.shape[1] > 33:
                                draw_landmarks(roi_img[i], roi_landmarks[:,:2], POSE_FULL_BODY_CONNECTIONS, thickness=2, radius=4)
                            else:
                                draw_landmarks(roi_img[i], roi_landmarks[:,:2], POSE_UPPER_BODY_CONNECTIONS, thickness=2, radius=4)
                        debug_img = cv2.hconcat([debug_img,roi_img[i]])

                start = timer()
                landmarks = blaze_landmark.denormalize_landmarks(normalized_landmarks, roi_affine)

                active_hand_landmarks = []
                # Keep only the highest-confidence hand ROI in this frame.
                # The ASL model therefore receives one hand, not a two-hand pair.
                single_hand_index = None
                if blaze_landmark_type == "blazehandlandmark" and len(flags) > 0:
                    best_index = int(np.argmax(np.asarray(flags).reshape(-1)))
                    if float(flags[best_index]) > thresh_confidence:
                        single_hand_index = best_index

                for i in range(len(flags)):
                    landmark, flag = landmarks[i], float(flags[i])
                    if flag > thresh_confidence and (
                        blaze_landmark_type != "blazehandlandmark" or i == single_hand_index
                    ):
                        if blaze_landmark_type == "blazehandlandmark":
                            active_hand_landmarks.append(landmark)

                            # The Kaggle feature set keeps right and left hands
                            # in separate columns. Use BlazeHand handedness,
                            # already corrected above for the mirror setting.
                            if i < len(handedness_results):
                                side = handedness_results[i]
                                z_scale = blaze_roi_z_scale(
                                    roi_affine, i, blaze_landmark.resolution, frame.shape[1]
                                )
                                if side == "right" and flag > asl_right_score:
                                    asl_right_hand = landmark
                                    asl_right_score = flag
                                    asl_right_z_scale = z_scale
                                elif side == "left" and flag > asl_left_score:
                                    asl_left_hand = landmark
                                    asl_left_score = flag
                                    asl_left_z_scale = z_scale

                            if bShowLandmarks:
                                if i >= len(handedness_results):
                                    draw_landmarks(
                                        output, landmark[:, :2], HAND_CONNECTIONS,
                                        thickness=2, radius=4
                                    )
                                elif handedness_results[i] == "left":
                                    draw_landmarks(
                                        output, landmark[:, :2], HAND_CONNECTIONS,
                                        thickness=2, radius=4, color=(0, 255, 0)
                                    )
                                else:
                                    draw_landmarks(
                                        output, landmark[:, :2], HAND_CONNECTIONS,
                                        thickness=2, radius=4, color=(190, 161, 0)
                                    )

                        elif blaze_landmark_type == "blazefacelandmark":
                            if bShowLandmarks:
                                draw_landmarks(
                                    output, landmark[:, :2], FACE_CONNECTIONS,
                                    thickness=2, radius=1
                                )

                        elif blaze_landmark_type == "blazeposelandmark":
                            # Kaggle uses the 10 shoulder/elbow/wrist/pinky
                            # pose points from the 33-point MediaPipe pose set.
                            if (
                                landmark.ndim == 2
                                and landmark.shape[0] >= 33
                                and flag > asl_pose_score
                            ):
                                asl_pose_landmarks = landmark
                                asl_pose_score = flag
                                asl_pose_z_scale = blaze_roi_z_scale(
                                    roi_affine, i, blaze_landmark.resolution, frame.shape[1]
                                )

                            if bShowLandmarks:
                                if landmark.shape[0] > 33:
                                    draw_landmarks(
                                        output, landmark[:, :2],
                                        POSE_FULL_BODY_CONNECTIONS,
                                        thickness=2, radius=4
                                    )
                                else:
                                    draw_landmarks(
                                        output, landmark[:, :2],
                                        POSE_UPPER_BODY_CONNECTIONS,
                                        thickness=2, radius=4
                                    )

                if bShowExtractROI:
                    draw_roi(output,roi_box)
                if bShowDetection:
                    draw_detections(output,detections)
                profile_annotate = timer()-start

            if bShowDebugImage:
                if debug_img.shape[0] == debug_img.shape[1]:
                    zero_img = np.full_like(debug_img,0.0)
                    debug_img = cv2.hconcat([debug_img,zero_img])
                debug_img = cv2.cvtColor(debug_img,cv2.COLOR_RGB2BGR)
                cv2.imshow(app_debug_title, debug_img)

            if rt_fps_valid == True and bShowFPS:
                cv2.putText(output,rt_fps_message, (rt_fps_x,rt_fps_y),text_fontType,text_fontSize,text_color,text_lineSize,text_lineType)

            if bProfileLog or bProfileView:
               prof_title[pipeline_id] = blaze_title
               prof_detector_qty[pipeline_id]   = profile_detector_qty
               prof_resize[pipeline_id]         = profile_resize
               prof_detector_pre[pipeline_id]   = blaze_detector.profile_pre
               prof_detector_model[pipeline_id] = blaze_detector.profile_model
               prof_detector_post[pipeline_id]  = blaze_detector.profile_post
               if len(normalized_detections) > 0:
                   prof_extract_roi[pipeline_id]    = profile_extract
                   prof_landmark_pre[pipeline_id]   = blaze_landmark.profile_pre
                   prof_landmark_model[pipeline_id] = blaze_landmark.profile_model
                   prof_landmark_post[pipeline_id]  = blaze_landmark.profile_post
                   prof_annotate[pipeline_id]       = profile_annotate
               prof_total[pipeline_id] = profile_resize + \
                                         blaze_detector.profile_pre + \
                                         blaze_detector.profile_model + \
                                         blaze_detector.profile_post
               if len(normalized_detections) > 0:
                   prof_total[pipeline_id] += profile_extract + \
                                              blaze_landmark.profile_pre + \
                                              blaze_landmark.profile_model + \
                                              blaze_landmark.profile_post + \
                                              profile_annotate
               prof_fps[pipeline_id] = 1.0 / prof_total[pipeline_id]

            if bWrite:
                filename = ("blaze_detect_live_frame%04d_%s_input.tif"%(frame_count,blaze_title))
                print("Capturing ",filename," ...")
                input_img = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(output_dir,filename),input_img)

                filename = ("blaze_detect_live_frame%04d_%s_detection.tif"%(frame_count,blaze_title))
                print("Capturing ",filename," ...")
                cv2.imwrite(os.path.join(output_dir,filename),output)

                if bShowDebugImage:
                    filename = ("blaze_detect_live_frame%04d_%s_debug.tif"%(frame_count,blaze_title))
                    print("Capturing ",filename," ...")
                    cv2.imwrite(os.path.join(output_dir,filename),debug_img)

    # Collect one raw Kaggle feature row per visible-hand frame.
    # In automatic mode, a sustained hand disappearance marks the end of a phrase.
    if asl_recognizer.enabled:
        frame_h, frame_w = frame.shape[:2]
        hand_visible = asl_right_hand is not None or asl_left_hand is not None

        if hand_visible:
            if not asl_capture_active:
                asl_capture_active = True
                asl_sequence_frames.clear()
                asl_no_hand_frames = 0
                print("[ASL] Phrase capture started.", flush=True)

            asl_no_hand_frames = 0
            if not asl_buffer_full:
                raw_row = build_kaggle_asl_frame(
                    asl_right_hand,
                    asl_left_hand,
                    asl_pose_landmarks,
                    frame_w,
                    frame_h,
                    asl_right_z_scale,
                    asl_left_z_scale,
                    asl_pose_z_scale,
                )
                asl_sequence_frames.append(raw_row)

                if len(asl_sequence_frames) >= max(1, args.asl_max_frames):
                    asl_buffer_full = True
                    if args.asl_manual:
                        print(
                            f"[ASL] Buffer reached {args.asl_max_frames} frames. "
                            "Press ENTER to decode or R to discard.",
                            flush=True,
                        )
                    else:
                        try:
                            asl_recognized_text, _ = decode_asl_sequence(
                                asl_recognizer,
                                asl_sequence_frames,
                                args.asl_min_frames,
                                asl_recognized_text,
                                "Auto-decoded (maximum sequence length)",
                            )
                        except Exception as e:
                            print(f"[ASL] Automatic decode failed: {e}", flush=True)
                        asl_sequence_frames.clear()
                        asl_capture_active = False
                        asl_buffer_full = False
                        asl_no_hand_frames = 0
        elif asl_capture_active:
            asl_no_hand_frames += 1
            if (
                not args.asl_manual
                and asl_no_hand_frames >= max(1, args.asl_endpoint_frames)
            ):
                try:
                    asl_recognized_text, _ = decode_asl_sequence(
                        asl_recognizer,
                        asl_sequence_frames,
                        args.asl_min_frames,
                        asl_recognized_text,
                        "Auto-decoded (hand disappeared)",
                    )
                except Exception as e:
                    print(f"[ASL] Automatic decode failed: {e}", flush=True)
                asl_sequence_frames.clear()
                asl_capture_active = False
                asl_buffer_full = False
                asl_no_hand_frames = 0

        if bViewOutput and isinstance(display_output, np.ndarray):
            preview = display_output
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 62), (18, 22, 30), -1)
            capture_status = (
                f"CAPTURING {len(asl_sequence_frames)} frames"
                if asl_capture_active else "Show a hand to start"
            )
            if asl_capture_active and not hand_visible and not args.asl_manual:
                capture_status += (
                    f" | ENDING {asl_no_hand_frames}/{args.asl_endpoint_frames}"
                )
            if asl_buffer_full:
                capture_status += " | BUFFER FULL"
            cv2.putText(
                preview,
                f"ASL (single hand): {capture_status}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (52, 211, 153),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                preview,
                f"Text: {asl_recognized_text[-60:] or '-'} | "
                f"{'AUTO decode on hand-lift' if not args.asl_manual else 'ENTER decode'} "
                "| R reset | SPACE space | G clear",
                (10, 49),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            display_output = preview

    # One and only one primary live-view window: single hand + ASL.
    if bViewOutput and isinstance(display_output, np.ndarray):
        cv2.imshow(app_main_title, display_output)

    if bProfileLog:
        timestamp = datetime.now()
        for pipeline_id in range(nb_blaze_pipelines):
            if blaze_pipelines[pipeline_id]["supported"] and blaze_pipelines[pipeline_id]["selected"]:
                csv_str = \
                    str(timestamp)+","+\
                    str(user)+","+\
                    str(host)+","+\
                    blaze_pipelines[pipeline_id]["pipeline"]+","+\
                    str(prof_detector_qty[pipeline_id])+","+\
                    str(prof_resize[pipeline_id])+","+\
                    str(prof_detector_pre[pipeline_id])+","+\
                    str(prof_detector_model[pipeline_id])+","+\
                    str(prof_detector_post[pipeline_id])+","+\
                    str(prof_extract_roi[pipeline_id])+","+\
                    str(prof_landmark_pre[pipeline_id])+","+\
                    str(prof_landmark_model[pipeline_id])+","+\
                    str(prof_landmark_post[pipeline_id])+","+\
                    str(prof_annotate[pipeline_id])+","+\
                    str(prof_total[pipeline_id])+","+\
                    str(prof_fps[pipeline_id])+"\n"
                f_profile_csv.write(csv_str)

    if bProfileView:
        component_labels = [
            "resize",
            "detector[pre]",
            "detector[model]",
            "detector[post]",
            "extract_roi",
            "landmark[pre]",
            "landmark[model]",
            "landmark[post]",
            "annotate"
        ]
        component_idx = [i for i, s in enumerate(prof_title) if s]
        pipeline_titles = [prof_title[i] for i in component_idx]
        component_values=[
            prof_resize[component_idx],
            prof_detector_pre[component_idx],
            prof_detector_model[component_idx],
            prof_detector_post[component_idx],
            prof_extract_roi[component_idx],
            prof_landmark_pre[component_idx],
            prof_landmark_model[component_idx],
            prof_landmark_post[component_idx],
            prof_annotate[component_idx]
        ]
        profile_latency_chart = draw_stacked_bar_chart(
            pipeline_titles=pipeline_titles,
            component_labels=component_labels,
            component_values=component_values,
            component_colors=stacked_bar_latency_colors,
            chart_name=profile_latency_title
        )
        cv2.imshow(profile_latency_title, profile_latency_chart)

        component_labels = ["fps"]
        component_values=[prof_fps[component_idx]]
        profile_performance_chart = draw_stacked_bar_chart(
            pipeline_titles=pipeline_titles,
            component_labels=component_labels,
            component_values=component_values,
            component_colors=stacked_bar_performance_colors,
            chart_name=profile_performance_title
        )
        cv2.imshow(profile_performance_title, profile_performance_chart)

    if bStep == True:
        key = cv2.waitKey(0)
    elif bPause == True:
        key = cv2.waitKey(0)
    else:
        key = cv2.waitKey(1)

    bWrite = False
    if key == 119: # 'w'
        bWrite = True
    if key in (10, 13):  # ENTER: force-decode current phrase (manual override)
        if not asl_recognizer.enabled:
            print("[ASL] Model is not loaded.", flush=True)
        elif asl_sequence_frames:
            try:
                asl_recognized_text, _ = decode_asl_sequence(
                    asl_recognizer,
                    asl_sequence_frames,
                    args.asl_min_frames,
                    asl_recognized_text,
                    "Manually decoded",
                )
            except Exception as e:
                print(f"[ASL] Decode failed: {e}", flush=True)
            asl_sequence_frames.clear()
            asl_capture_active = False
            asl_buffer_full = False
            asl_no_hand_frames = 0
        else:
            print("[ASL] No phrase is currently buffered.", flush=True)

    if key == 114:  # 'r': discard current captured sequence
        asl_sequence_frames.clear()
        asl_capture_active = False
        asl_buffer_full = False
        asl_no_hand_frames = 0
        print("[ASL] Captured sequence discarded.", flush=True)

    if key == 103:  # 'g': clear recognized text
        asl_recognized_text = ""
        print("[ASL] Recognized text cleared.", flush=True)

    if key == 32:  # SPACE: add a word separator
        asl_recognized_text += " "
        print(f"[ASL] Added space | Text: '{asl_recognized_text}'", flush=True)
    if key == 115: # 's'
        bStep = True
    if key == 112: # 'p'
        bPause = not bPause
    if key == 99: # 'c'
        bStep = False
        bPause = False
    if key == 116: # 't'
        bUseImage = not bUseImage
    if key == 104: # 'h'
        bMirrorImage = not bMirrorImage
    if key == 97: # 'a'
        bShowDetection = not bShowDetection
    if key == 98: # 'b'
        bShowExtractROI = not bShowExtractROI
    if key == 108: # 'l'
        bShowLandmarks = not bShowLandmarks
    if key == 100: # 'd'
        bShowDebugImage = not bShowDebugImage
    if key == 101: # 'e'
        bShowScores = not bShowScores
    if key == 102: # 'f'
        bShowFPS = not bShowFPS
    if key == 118: # 'v'
        bVerbose = not bVerbose
        for pipeline_id in range(nb_blaze_pipelines):
            if blaze_pipelines[pipeline_id]["supported"] and blaze_pipelines[pipeline_id]["selected"]:
                blaze_pipelines[pipeline_id]["detector"].set_debug(debug=bVerbose)
                blaze_pipelines[pipeline_id]["landmark"].set_debug(debug=bVerbose)
    if key == 122: # 'z'
        bProfileLog = not bProfileLog
    if key == 121: # 'y'
        bProfileView = not bProfileView
    if key == 27 or key == 113: # ESC or 'q':
        break
    if bStep:
        bStep = False
        bPause = True

    rt_fps_count = rt_fps_count + 1
    if rt_fps_count == 10:
        t = (cv2.getTickCount() - rt_fps_time)/cv2.getTickFrequency()
        rt_fps_valid = 1
        rt_fps = 10.0/t
        rt_fps_message = "FPS: {0:.2f}".format(rt_fps)
        rt_fps_count = 0

f_profile_csv.close()
cv2.destroyAllWindows()

