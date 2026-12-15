# LR-ASD: Lightweight and Robust Network for Active Speaker Detection


This repository contains the code and model weights for the [extended version](https://junhua-liao.github.io/Junhua-Liao/publications/papers/IJCV_2025.pdf) (IJCV 2025) of our conference publication ([A Light Weight Model for Active Speaker Detection](https://openaccess.thecvf.com/content/CVPR2023/papers/Liao_A_Light_Weight_Model_for_Active_Speaker_Detection_CVPR_2023_paper.pdf), CVPR 2023, [code](https://github.com/Junhua-Liao/Light-ASD)):

> LR-ASD: Lightweight and Robust Network for Active Speaker Detection  
> Junhua Liao, Haihan Duan, Kanghui Feng, Wanbing Zhao, Yanbing Yang, Liangyin Chen, Yanru Chen


***
### NICE Toolbox fork

This fork makes LR-ASD installable as an inference package for [NICE Toolbox](https://github.com/OSLabTools/nicetoolbox). The original training, evaluation and demo scripts are unchanged and still run from the repository root.

Install (put the CUDA build of PyTorch you need in place first; weights are not part of the package):
```
pip install git+https://github.com/OSLabTools/LR-ASD.git@<commit>
```

Score one face track of `T` frames at `fps`:
```python
from lr_asd import LRASD, crop_face, extract_mfcc, logits_to_probability, score_track, smooth_track

net = LRASD.from_checkpoint("weight/pretrain_AVA.model", device="cuda")
x, y, s = smooth_track(face_boxes)                          # (T, 4) x0, y0, x1, y1 of one track
faces = np.stack([crop_face(frames[t], x[t], y[t], s[t]) for t in range(T)])   # BGR frames
mfcc = extract_mfcc(audio, fps, T)                          # mono 16 kHz int16 audio of these T frames
prob = logits_to_probability(score_track(net, faces, mfcc, fps))   # (T,) P(speaking)
```

Changes compared to upstream:
- `pyproject.toml`: installs the packages `lr_asd` (inference API) and `lr_asd.model` (the unchanged `model/` folder, without the S3FD face detector).
- `lr_asd/inference.py`: device-agnostic model loading (`map_location`, strict key check) and the demo's preprocessing and scoring as functions, with no extra processing. MFCC windows are scaled by `25 / fps` as in training, so videos need not be re-encoded to 25 fps. `crop_face` is the demo crop, `crop_face_tight` the AVA training crop.
- `lr_asd/inference.py`, since 0.2.0: `extract_mfcc` places every MFCC row at its exact sample position. Upstream's `python_speech_features.mfcc` call rounds the step to whole samples (133 instead of 133.33 at 30 fps), so the audio drifts against the video by 0.25 % of the time since the track start: 0.15 s after one minute, 2.8 s after 18.5 minutes. Where upstream's step is exact (20, 25, 40, 50 fps, ...) and the audio covers the frames plus one frame, as the NICE Toolbox passes it, the features are unchanged; scores at other frame rates (24, 29.97, 30, 60 fps, ...) change, most for long face tracks. Missing audio at the end of a track now repeats the last row instead of wrapping around to the track start, and frame rates below about 19.5 fps, where the window would exceed the FFT size, raise an error. Training (`dataLoader.py`) is unchanged.
- `model/Model.py`: relative imports so the folder works as a package; `model/__init__.py` added.
- S3FD (demo only): `np.int` replaced by `int` (removed in numpy 1.24) and `gdown --id` replaced by the positional id (removed in gdown 5).


***
### Evaluate on AVA-ActiveSpeaker dataset 

#### Data preparation
Use the following code to download and preprocess the AVA dataset.
```
python train.py --dataPathAVA AVADataPath --download 
```
The AVA dataset and the labels will be downloaded into `AVADataPath`.

#### Training
You can train the model on the AVA dataset by using:
```
python train.py --dataPathAVA AVADataPath
```
`exps/exps1/score.txt`: output score file, `exps/exp1/model/model_00xx.model`: trained model, `exps/exps1/val_res.csv`: prediction for val set.

#### Testing
Our model weights have been placed in the `weight` folder. It performs `mAP: 94.45%` in the validation set. You can check it by using: 
```
python train.py --dataPathAVA AVADataPath --evaluation
```


***
### Evaluate on Columbia ASD dataset

#### Testing
The model weights trained on the AVA dataset have been placed in the `weight` folder. Then run the following code.
```
python Columbia_test.py --evalCol --colSavePath colDataPath
```
The Columbia ASD dataset and the labels will be downloaded into `colDataPath`. And you can get the following F1 result.
| Name |  Bell  |  Boll  |  Lieb  |  Long  |  Sick  |  Avg.  |
|----- | ------ | ------ | ------ | ------ | ------ | ------ |
|  F1  |  88.8% |  77.9% |  90.3% |  85.4% |  88.3% |  86.1% |

We have also provided the model weights fine-tuned on the TalkSet dataset.
```
python Columbia_test.py --evalCol --pretrainModel weight/finetuning_TalkSet.model --colSavePath colDataPath
```
You can get the following result.
| Name |  Bell  |  Boll  |  Lieb  |  Long  |  Sick  |  Avg.  |
|----- | ------ | ------ | ------ | ------ | ------ | ------ |
|  F1  |  96.9% |  89.4% |  97.6% |  99.0% |  99.2% |  96.4% |


***
### An ASD Demo with pretrained LR-ASD model
You can put the raw video (`.mp4` and `.avi` are both fine) into the `demo` folder, such as `0001.mp4`. 
```
python Columbia_test.py --videoName 0001 --videoFolder demo
```
By default, the model loads weights trained on the AVA-ActiveSpeaker dataset. If you want to load weights fine-tuned on TalkSet, you can execute the following code.
```
python Columbia_test.py --videoName 0001 --videoFolder demo --pretrainModel weight/finetuning_TalkSet.model
```
You can obtain the output video `demo/0001/pyavi/video_out.avi`, where the active speaker is marked by a green box and the non-active speaker by a red box.


***
### Citation

Please cite our papers if you use this code or model weights. 

```
@InProceedings{Liao_2023_CVPR,
    title     = {A Light Weight Model for Active Speaker Detection},
    author    = {Liao, Junhua and Duan, Haihan and Feng, Kanghui and Zhao, Wanbing and Yang, Yanbing and Chen, Liangyin},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2023},
    pages     = {22932-22941}
}
```
```
@article{Liao_2025_IJCV,
  title     = {LR-ASD: Lightweight and Robust Network for Active Speaker Detection},
  author    = {Liao, Junhua and Duan, Haihan and Feng, Kanghui and Zhao, Wanbing and Yang, Yanbing and Chen, Liangyin and Chen, Yanru},
  journal   = {International Journal of Computer Vision},
  pages     = {1--21},
  year      = {2025},
  publisher = {Springer}
}
```


***
### Acknowledgments
Thanks for the support of TaoRuijie's open source [repository](https://github.com/TaoRuijie/TalkNet-ASD) for this research.
