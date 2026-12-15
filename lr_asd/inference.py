"""
Inference API for LR-ASD, added for the NICE Toolbox integration.

A thin convenience layer over the authors' code: model loading and the preprocessing / scoring steps of
the demo (`Columbia_test.py`) and data loader (`dataLoader.py`) as plain functions. It adds no processing
of its own; face tracking, smoothing of scores and thresholding stay with the caller.

Typical use for one face track of T frames at `fps` (frames as read by OpenCV, BGR):

    net = LRASD.from_checkpoint("weight/pretrain_AVA.model", device="cuda")
    x, y, s = smooth_track(boxes)                                   # boxes: (T, 4) x0, y0, x1, y1
    faces = np.stack([crop_face(frames[t], x[t], y[t], s[t]) for t in range(T)])
    mfcc = extract_mfcc(audio, fps, T)                              # 16 kHz mono int16 audio of these frames
    prob = logits_to_probability(score_track(net, faces, mfcc, fps))

Deviations from the authors' code are marked "NICE fork change" in the docstrings.
"""

import cv2
import numpy as np
import python_speech_features
import torch
import torch.nn as nn
from python_speech_features import sigproc
from scipy import signal

from .model.Model import ASD_Model

# Window lengths in seconds for the score ensemble (Columbia_test.evaluate_network). The demo writes
# {1,1,1,2,2,2,3,3,4,5,6}, copied from TalkNet's demo; as a Python set it collapses to these six values,
# which is what produced the published Columbia results. A list with repeats would weight short windows
# more (see TalkNet-ASD issues #51, #75, #78); callers can pass that to score_track instead.
DURATIONS = (1, 2, 3, 4, 5, 6)


class _ClassifierHead(nn.Module):
    """Weights-only stand-in for loss.lossAV / loss.lossV, which keep the final FC layer."""

    def __init__(self):
        super().__init__()
        self.FC = nn.Linear(128, 2)


class LRASD(nn.Module):
    """LR-ASD model with its audio-visual classifier head, for inference only.

    Mirrors the attributes of `ASD.ASD` (`model`, `lossAV`, `lossV`) so the released checkpoints load
    unchanged, without the optimizer and hard-coded CUDA calls of the training wrapper.
    """

    def __init__(self):
        super().__init__()
        self.model = ASD_Model()
        self.lossAV = _ClassifierHead()
        self.lossV = _ClassifierHead()

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cuda") -> "LRASD":
        """Load a released checkpoint (from ASD.loadParameters).

        NICE fork change: loads via map_location so no GPU is needed, and raises on mismatched keys or
        shapes instead of printing and skipping them.

        Args:
            path: Path to a checkpoint such as `weight/pretrain_AVA.model`.
            device: Torch device to run on, e.g. "cuda" or "cpu".

        Returns:
            The model in eval mode on `device`.

        Raises:
            RuntimeError: If checkpoint keys or shapes do not match the model.
        """
        net = cls()
        state = torch.load(path, map_location="cpu")
        net.load_state_dict({name.replace("module.", ""): param for name, param in state.items()})
        return net.to(device).eval()

    @torch.no_grad()
    def forward_logits(self, faces: np.ndarray, mfcc: np.ndarray) -> np.ndarray:
        """Run the model on one window (from Columbia_test.evaluate_network and loss.lossAV).

        Args:
            faces: (T, 112, 112) greyscale face crops, uint8.
            mfcc: (4 * T, 13) MFCC features of the same time span.

        Returns:
            (T, 2) raw logits [not_speaking, speaking]. NICE fork change: the demo keeps only column 1;
            both are returned so the softmax probability can be computed.
        """
        device = next(self.parameters()).device
        audio = torch.FloatTensor(mfcc).unsqueeze(0).to(device)
        video = torch.FloatTensor(faces).unsqueeze(0).to(device)
        embed_audio = self.model.forward_audio_frontend(audio)
        embed_video = self.model.forward_visual_frontend(video)
        out = self.model.forward_audio_visual_backend(embed_audio, embed_video)
        return self.lossAV.FC(out).cpu().numpy()


def extract_mfcc(audio: np.ndarray, fps: float, n_frames: int) -> np.ndarray:
    """Audio features for `n_frames` video frames (from dataLoader.load_audio).

    Window and step are scaled by 25 / fps as in training, which gives 4 feature rows per video frame
    at any frame rate; at 25 fps this equals the demo's MFCC settings.

    NICE fork changes:
    - Feature row j starts at its exact sample position, round(j * 16000 / (4 * fps)). The authors' code
      lets python_speech_features frame the audio, which rounds the step to whole samples (133 instead of
      133.33 at 30 fps). Its rows then drift against the video by a fraction that accumulates over the
      audio passed in: at 30 fps 0.25 %, i.e. 0.15 s after one minute and 2.8 s after 18.5 minutes of a
      face track. The authors' framing is exact only where 4000 / fps is a whole number (20, 25, 40, 50,
      80 fps, ...); there, and whenever the audio covers the frames plus one extra frame (as the NICE
      Toolbox passes it), the result is identical to the authors' code.
    - A row is computed if at least half of its step lies inside the audio; the end of its window is
      zero-padded. Rows for frames the audio does not reach repeat the last computed row. The authors'
      code makes one row too few when the audio covers exactly the frames and fills it, and any other
      missing row, by wrapping around to the first rows of the track.
    - The MFCC itself is python_speech_features.mfcc with its defaults.

    Args:
        audio: Mono 16 kHz samples on the int16 scale (as read by scipy.io.wavfile), covering the frames;
            ideally with one extra frame of audio at the end.
        fps: Exact video frame rate, e.g. 30000 / 1001 rather than 29.97 or 30. A rounded rate drifts too.
        n_frames: Number of video frames the audio covers.

    Returns:
        (4 * n_frames, 13) MFCC features.

    Raises:
        ValueError: If fps is below 10000 / 512 (about 19.5 fps), where the scaled window is longer than the
            512-point FFT and would be cut short, or if the audio does not reach the first feature row.
    """
    sample_rate, nfft = 16000, 512
    frame_len = int(sigproc.round_half_up(0.025 * 25 / fps * sample_rate))
    if frame_len > nfft:
        raise ValueError(f"fps {fps:g} is too low: the MFCC window of {frame_len} samples exceeds the FFT size {nfft}")
    step = 0.010 * 25 / fps * sample_rate  # in samples, fractional at most frame rates
    n_rows = 4 * int(n_frames)
    if n_rows == 0:
        return np.zeros((0, 13))

    audio = np.asarray(audio, dtype=float)
    starts = np.floor(np.arange(n_rows) * step + 0.5).astype(np.int64)  # round half up, as sigproc
    starts = starts[starts + step / 2 <= len(audio)]
    if len(starts) == 0:
        raise ValueError(f"{len(audio)} audio samples do not cover the first video frame")
    # pre-emphasis on the continuous signal; zeros after its end complete the last windows
    samples = np.pad(sigproc.preemphasis(audio, 0.97), (0, frame_len))

    # Frames laid end to end with winstep == winlen come out of python_speech_features as the same rows.
    frames = samples[starts[:, None] + np.arange(frame_len)]
    winlen = frame_len / sample_rate
    feat = python_speech_features.mfcc(
        frames.ravel(), sample_rate, winlen=winlen, winstep=winlen, numcep=13, nfft=nfft, preemph=0
    )
    return np.pad(feat, ((0, n_rows - len(feat)), (0, 0)), "edge")


def smooth_track(boxes: np.ndarray, kernel_size: int = 13) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop centre and size per frame of a face track (from Columbia_test.crop_video).

    Args:
        boxes: (T, 4) face boxes [x0, y0, x1, y1] of one track, without gaps or NaNs.
        kernel_size: Median filter length in frames; the demo uses 13.

    Returns:
        Tuple (x, y, s) of (T,) arrays: box centre x, centre y and half of the longer box side,
        each median-filtered over time.
    """
    boxes = np.asarray(boxes, dtype=float)
    s = np.maximum(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]) / 2
    y = (boxes[:, 1] + boxes[:, 3]) / 2
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    return (
        signal.medfilt(x, kernel_size=kernel_size),
        signal.medfilt(y, kernel_size=kernel_size),
        signal.medfilt(s, kernel_size=kernel_size),
    )


def crop_face(image: np.ndarray, x: float, y: float, s: float, crop_scale: float = 0.4) -> np.ndarray:
    """Model input for one frame, as in the demo (Columbia_test.crop_video and evaluate_network).

    Cuts a square around the face, padded by `crop_scale` and shifted down, resizes it to 224x224,
    converts to greyscale and keeps the centre 112x112, which covers the lower face and mouth.
    NICE fork change: works on the frame directly; the demo writes the 224x224 crops to an XVID video and
    reads them back, which adds compression (about 2 grey levels on average).

    Args:
        image: Full BGR frame as read by cv2.imread.
        x: Face centre x, from smooth_track.
        y: Face centre y, from smooth_track.
        s: Half of the longer face box side, from smooth_track.
        crop_scale: Padding factor; the demo uses 0.4.

    Returns:
        (112, 112) greyscale face crop, uint8.
    """
    pad = int(s * (1 + 2 * crop_scale))
    frame = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), "constant", constant_values=(110, 110))
    my, mx = y + pad, x + pad
    top, bottom = int(my - s), int(my + s * (1 + 2 * crop_scale))
    left, right = int(mx - s * (1 + crop_scale)), int(mx + s * (1 + crop_scale))
    face = frame[top:bottom, left:right]
    face = cv2.cvtColor(cv2.resize(face, (224, 224)), cv2.COLOR_BGR2GRAY)
    return face[56:168, 56:168]


def crop_face_tight(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Model input for one frame, as in training on AVA (utils/tools.extract_video_clips, dataLoader.load_visual).

    The face box itself, converted to greyscale and resized to 112x112, with no padding or smoothing.
    NICE fork change: the box is clipped to the image. AVA boxes always lie inside the frame; boxes from
    other face detectors can extend past the border, where negative indices would crop the wrong region.

    Args:
        image: Full BGR frame as read by cv2.imread.
        box: Face box [x0, y0, x1, y1] in pixels.

    Returns:
        (112, 112) greyscale face crop, uint8.
    """
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in np.clip(box, 0, [width, height, width, height]))
    face = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(face, (112, 112))


def score_track(net: LRASD, faces: np.ndarray, mfcc: np.ndarray, fps: float, durations=DURATIONS) -> np.ndarray:
    """Score a whole face track with the demo's window ensemble (from Columbia_test.evaluate_network).

    For each duration the track is split into consecutive windows of duration * fps frames, each
    window is scored on its own, and the logits are averaged over all durations.
    NICE fork change: windows are duration * fps frames instead of the demo's fixed 25 fps (identical at
    25 fps), and the demo's final rounding to one decimal is left out.

    Args:
        net: Loaded model.
        faces: (T, 112, 112) face crops of the track, uint8.
        mfcc: (4 * T, 13) features from extract_mfcc.
        fps: Video frame rate.
        durations: Window lengths in seconds.

    Returns:
        (T, 2) averaged logits [not_speaking, speaking].
    """
    n_frames = faces.shape[0]
    all_logits = []
    for duration in durations:
        window = int(round(duration * fps))
        logits = [
            net.forward_logits(faces[start : start + window], mfcc[start * 4 : (start + window) * 4])
            for start in range(0, n_frames, window)
        ]
        all_logits.append(np.concatenate(logits))
    return np.mean(all_logits, axis=0)


def logits_to_probability(logits: np.ndarray) -> np.ndarray:
    """Probability of speaking per frame (from loss.lossAV.forward, softmax of the logits).

    Args:
        logits: (..., 2) logits [not_speaking, speaking].

    Returns:
        (...) softmax probability of the speaking class.
    """
    return torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1)[..., 1].numpy()
