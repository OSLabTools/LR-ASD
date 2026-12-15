"""Tests for lr_asd.extract_mfcc: audio feature rows must stay aligned with the video frames.

Run from the repository root with `pytest tests`.
"""

import numpy as np
import pytest
import python_speech_features

from lr_asd import extract_mfcc

SAMPLE_RATE = 16000


def extract_mfcc_original(audio, fps, n_frames):
    """MFCC as computed in training (dataLoader.load_audio) and in lr-asd 0.1.0."""
    mfcc = python_speech_features.mfcc(audio, 16000, numcep=13, winlen=0.025 * 25 / fps, winstep=0.010 * 25 / fps)
    max_rows = int(n_frames * 4)
    if mfcc.shape[0] < max_rows:
        mfcc = np.pad(mfcc, ((0, max_rows - mfcc.shape[0]), (0, 0)), "wrap")
    return mfcc[: int(round(n_frames * 4)), :]


def row_start(row, fps):
    """First audio sample of MFCC row `row`: 4 rows per video frame, rounded half up."""
    return int(np.floor(row * SAMPLE_RATE / (4 * fps) + 0.5))


def frame_length(fps):
    return int(python_speech_features.sigproc.round_half_up(0.025 * 25 / fps * SAMPLE_RATE))


@pytest.mark.parametrize("fps", [20, 25, 40, 50])
@pytest.mark.parametrize(
    "n_frames, audio_frames",
    [
        (250, 251),  # as the NICE Toolbox calls it: audio of the frames plus one frame
        (250, 300),  # audio too long: rows are truncated
        (1, 2),
    ],
)
def test_identical_to_original_where_its_step_is_exact(fps, n_frames, audio_frames):
    """Where the MFCC step is a whole number of samples and the audio covers the frames, nothing changes."""
    rng = np.random.default_rng(0)
    audio = rng.integers(-3000, 3000, size=int(audio_frames * SAMPLE_RATE / fps), dtype=np.int16)
    np.testing.assert_array_equal(extract_mfcc(audio, fps, n_frames), extract_mfcc_original(audio, fps, n_frames))


@pytest.mark.parametrize("fps", [25, 30, 30000 / 1001])
def test_audio_of_exactly_the_frames_needs_no_padding(fps):
    """Every row is computed from the audio, none is copied.

    The original makes one row too few here at 25 fps (and wherever its rounded step is too long) and
    fills it with row 0. Rows whose window lies inside the
    audio equal those from longer audio; the last ones are zero-padded after pre-emphasis.
    """
    n_frames = 250
    rng = np.random.default_rng(2)
    audio = rng.integers(-3000, 3000, size=int(round(n_frames * SAMPLE_RATE / fps)), dtype=np.int16)
    longer = np.concatenate([audio, rng.integers(-3000, 3000, size=SAMPLE_RATE, dtype=np.int16)])
    mfcc = extract_mfcc(audio, fps, n_frames)
    inside = [row for row in range(4 * n_frames) if row_start(row, fps) + frame_length(fps) <= len(audio)]
    assert len(inside) < 4 * n_frames
    np.testing.assert_array_equal(mfcc[inside], extract_mfcc(longer, fps, n_frames)[inside])
    assert not np.array_equal(mfcc[-1], mfcc[0])
    if fps == 25:  # where the original's step is exact or rounded up, it copies row 0 into the last row
        assert np.array_equal(extract_mfcc_original(audio, fps, n_frames)[-1], mfcc[0])


def test_missing_audio_repeats_the_last_row():
    fps, n_frames = 30, 250
    audio = np.random.default_rng(3).integers(-3000, 3000, size=int(200 * SAMPLE_RATE / fps), dtype=np.int16)
    mfcc = extract_mfcc(audio, fps, n_frames)
    assert mfcc.shape == (4 * n_frames, 13)
    n_real = int(np.count_nonzero([row_start(row, fps) + SAMPLE_RATE / (8 * fps) <= len(audio) for row in range(4 * n_frames)]))
    assert n_real == 800
    np.testing.assert_array_equal(mfcc[n_real:], np.repeat(mfcc[n_real - 1 : n_real], 4 * n_frames - n_real, axis=0))


def test_errors():
    with pytest.raises(ValueError, match="too low"):
        extract_mfcc(np.zeros(16000, dtype=np.int16), 15, 10)
    with pytest.raises(ValueError, match="do not cover"):
        extract_mfcc(np.zeros(0, dtype=np.int16), 30, 10)
    assert extract_mfcc(np.zeros(16000, dtype=np.int16), 30, 0).shape == (0, 13)


@pytest.mark.parametrize("fps", [24, 25, 29.97, 30, 60])
@pytest.mark.parametrize("click_time", [1.0, 120.0])
def test_rows_start_at_exact_sample_positions(fps, click_time):
    """A click in silence must light up exactly the rows whose exact window contains it.

    Row j covers samples [round(j * 16000 / (4 * fps)), ... + window length). The original code advances
    by a rounded step (133 instead of 133.33 samples at 30 fps), so after two minutes its rows are 0.3 s
    (36 rows) early at 30 fps.
    """
    n_frames = int(round((click_time + 2.0) * fps))
    audio = np.zeros(int(n_frames * SAMPLE_RATE / fps) + 1000, dtype=np.int16)
    click = int(click_time * SAMPLE_RATE)
    audio[click] = 10000

    energy = extract_mfcc(audio, fps, n_frames)[:, 0]  # column 0 is the log frame energy
    lit = np.flatnonzero(energy > np.log(1.0))  # silent rows have log(eps) = -36

    frame_len = frame_length(fps)
    # pre-emphasis spreads the click over samples `click` and `click + 1`
    expected = [
        row
        for row in range(4 * n_frames)
        if row_start(row, fps) <= click + 1 and click < row_start(row, fps) + frame_len
    ]
    np.testing.assert_array_equal(lit, expected)


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_features_do_not_depend_on_track_start(fps):
    """Frames k..k+n must get the same features whether the face track starts at frame 0 or at frame k.

    k is a multiple of 3 so that frame k starts at a whole sample at 24, 30 and 60 fps. The first row
    differs because pre-emphasis has no previous sample at the start of the cut audio.
    """
    k, n = int(120 * fps), int(10 * fps)  # 2 minutes into the track, 10 s of frames
    assert k % 3 == 0
    rng = np.random.default_rng(1)
    audio = rng.integers(-3000, 3000, size=int((k + n + 1) * SAMPLE_RATE / fps), dtype=np.int16)

    whole_track = extract_mfcc(audio, fps, k + n)[4 * k : 4 * (k + n)]
    late_track = extract_mfcc(audio[row_start(4 * k, fps) :], fps, n)
    np.testing.assert_allclose(whole_track[1:], late_track[1:], rtol=0, atol=1e-9)
