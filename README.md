# LightStereo-Instance
Official PyTorch implementation of "LightStereo-Instance: A Unified Real-Time Model for Stereo Matching and Instance Segmentation".
This repository includes the KITTI2015-IS annotations. The original KITTI 2015 stereo images must be downloaded separately.

## Installation

### Dependencies
- Python >= 3.8
- PyTorch >= 1.13.1
- torchvision
- timm == 0.4.12
- pyyaml
- tensorboard
- opencv-python
- tqdm
- scikit-image
- easydict
- thop
- matplotlib
- open3d
- easydict

### Step-by-step Installation

**1. Git clone this repo and enter the project root directory**
```bash
git clone https://github.com/laserquit/LightStereo-Instance.git
```

**2. Create a conda environment:**
```bash
conda create -n lightstereo-ins python=3.9 -y
conda activate lightstereo-ins
```

**3. Install PyTorch:**
*(You can adjust the CUDA version according to your machine's environment)*
```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

**4. Install other dependencies:**
```bash
pip install -r requirements.txt
```

## Prepare KITTI2015-IS Dataset

KITTI stereo dataset is available at the KITTI [official website](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo).
Please download the dataset and place it in the `data/KITTI15` directory.

The KITTI2015-IS annotations are provided as JSON files under `data/KITTI15/training/json`.
If you want to train the model, you need to convert the annotations into YOLO label format following the structure in `data/KITTI15/training/seg_label`.

To achieve better performance, you need to put the YOLO weights (`data/yolo.pt`) in this directory too. You can get the weights by training yourself or use the weights we provide.
The directory structure should be as follows:

```text
data
|   KITTI15
...
|   |   ├── calib
|   |   ├── training
|   |   |   ├── disp_noc_0
|   |   |   ├── disp_noc_1
|   |   |   ├── disp_occ_0
|   |   |   ├── disp_occ_1
|   |   |   ├── flow_noc
|   |   |   ├── flow_occ
|   |   |   ├── image_2
|   |   |   ├── image_3
|   |   |   ├── json
|   |   |   ├── obj_map
|   |   |   ├── seg_label
|   |   |   ├── viz_flow_occ
|   |   |   ├── viz_flow_occ_dilate_1
...
|   |   ├── testing
|   |   |   ├── image_2
|   |   |   ├── image_3
|
|   yolo.pt
...
```

### Reference

```bibtex
@inproceedings{kitti2015,
  title={Object scene flow for autonomous vehicles},
  author={Menze, Moritz and Geiger, Andreas},
  booktitle={CVPR},
  year={2015}
}
```

## Train
Use the pretrained weights from the  [official Lightstereo repository](https://github.com/XiandaGuo/OpenStereo). Specify the checkpoint path in the YAML config file.
```
python tools/train.py --cfg_file cfgs/lightstereo/lightstereo_s_kitti.yaml
```
### Reference
```bibtex
@inproceedings{guo2025lightstereo,
        title={Lightstereo: Channel boost is all you need for efficient 2d cost aggregation},
        author={Guo, Xianda and Zhang, Chenming and Zhang, Youmin and Zheng, Wenzhao and Nie, Dujun  and Chen, Long},
        booktitle={ICRA},
        year={2025}
}
```

## Get trained model

You can get the pretrained weights on [drive](https://drive.google.com/file/d/1jOnDsFK-lAxQmOA56QRy1h4PobHjkIcu/view?usp=sharing).

## Val

Stereo matching evaluation:

```bash
python tools/evalstereo.py \
  --cfg_file cfgs/lightstereo/lightstereo_s_kitti.yaml \
  --pretrained_model yourweights.pth
```

Instance segmentation evaluation:

```bash
python tools/evalseg.py \
  --cfg_file cfgs/lightstereo/lightstereo_s_kitti.yaml \
  --pretrained_model yourweights.pth \
  --save_format none
```

## Infer
Infer the trained model by
```bash
python tools/infer.py \
  --cfg_file cfgs/lightstereo/lightstereo_s_kitti.yaml \
  --left_img_path your_left_img_path \
  --right_img_path your_right_img_path \
  --pretrained_model yourweights.pth
```

Infer pointcloud by
```bash
python tools/inferpointcloud.py \
  --cfg_file cfgs/lightstereo/lightstereo_s_kitti.yaml \
  --left_img_path your_left_img_path \
  --right_img_path your_right_img_path \
  --pretrained_model yourweights.pth
```

