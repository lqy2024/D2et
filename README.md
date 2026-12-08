<h2 align="center">
✨Rethinking Bias in Open-Vocabulary Object Detection (Under Review)
</h2>

## 📍Installation
### Requirements
- Linux with Cuda == 11.1.
- Python == 3.8.20.
- PyTorch == 1.9.0.
  Install them together at [pytorch.org](https://pytorch.org) to make sure of this. Note, please check
  PyTorch version matches that is required by Detectron2.
- Detectron2: follow [Detectron2 installation instructions](https://detectron2.readthedocs.io/tutorials/install.html).

### Example conda environment setup
```bash
conda create --name d2et python=3.8.20 -y
conda activate tldet
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 -f https://download.pytorch.org/whl/torch_stable.html -i https://pypi.tuna.tsinghua.edu.cn/simple

# under your working directory

```

## 🚀Benchmark evaluation and training

Please first [prepare datasets](prepare_datasets.md).

To train a model with OV-COCO dataset, run

```
python train_net.py --num-gpus 8 --config-file configs/TLDet_OVCOCO_CLIP_R50_1x_caption.yaml
``` 

To evaluate a model with a trained weight, run 

```
python train_net.py --num-gpus 8 --config-file configs/TLDet_OVCOCO_CLIP_R50_1x_caption.yaml --eval-only MODEL.WEIGHTS /path/to/weight.pth
``` 

Download the trained network weights.

| OV-COCO  | Novel AP50 | Base AP50 | Overall AP50 | Weight |
|----------|-----------|-----------------|-----------------|-----------------|
| [config_RN50](configs/TLDet_OVCOCO_CLIP_R50_1x_caption.yaml) | 36.1      | 54.5            |49.7             | paper| 
| [config_RN50](configs/TLDet_OVCOCO_CLIP_R50_1x_caption.yaml) | 36.1      | 54.5            |49.7             | [weight](https://drive.google.com/file/d/1MSO7x6Pv4ocK8PCpCCY3IUe-EXweTucS/view?usp=drive_link)| 


## 🤝Acknowledgement
This repository was built on top of [Detectron2](https://github.com/facebookresearch/detectron2), [Detic](https://github.com/facebookresearch/Detic.git), [RegionCLIP](https://github.com/microsoft/RegionCLIP.git), [OVR-CNN](https://github.com/alirezazareian/ovr-cnn), [VLDet](https://github.com/clin1223/VLDet) and [Object Centric Open Vocabulary Detection](https://github.com/hanoonaR/object-centric-ovd). We thank for their hard work.
# D2et
