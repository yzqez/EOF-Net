# Evidential Fusion of Optimized Multi-Scale Features for Uncertainty-Aware Fine-Grained Visual Recognition

Authors: Zicheng Pan, Guangyue Li,Yilin Dong

## Descriptions of key algorithms
EOF-Net’s open-source implementation is structured as follows: `van.py` defines the VAN backbone with hierarchical multi-scale attention extraction and implements the Counterfactual Attention Learning Module (CALM) through causal intervention; `DetailEnhancer.py` contains the dual-branch Detail Enhancer (DE) for low-level feature refinement; `The_DS.py` implements the Dempster-Shafer evidence fusion logic, including Dirichlet parameterization and uncertainty-aware combination; `train.py` handles the complete training pipeline, including data loading, multi-loss optimization with adaptive weighting, and optional distributed training; `validate.py` performs model evaluation with uncertainty-aware accuracy metrics and evidence fusion; other utility files support dataset preprocessing and configuration management.

## How to run

### Prepare the datasets

**To use the training and testing sets as partitioned in this paper, please click the link below to download.**

Please download the public benchmark datasets and unzip them to a directory of your choice.

- [FGSC-23](https://drive.google.com/file/d/1DFir2wvzVnMYqleqgvxLoN760hYZe3TW/view?usp=sharing)

- [FGSCR-42](https://drive.google.com/file/d/1o8QzGA3wEhobGFZ-Hbey0GCgCNIdnEmf/view?usp=sharing)

- [Aircraft-16](https://drive.google.com/file/d/1n0aoB0FJIvrA5xpC8AfeXKZKqCFu2Gca/view?usp=sharing)

**The source files download links of those public datasets can be found in https://github.com/JACYI/Dataset-for-Remote-Sensing.** 

### Download the pre-trained model

The feature extraction model is based on VAN-B2. Please download the pre-trained parameters file:

"van_base_828.pth.tar": "https://drive.google.com/file/d/1qApsgXCbngNYOji2UzJsfeEsPOu6dBo3/view",

and move the pre-trained model to `./pretrained` directory.

### Requirement

```
1. Pytorch >= 1.8.1
2. timm == 0.4.12
```

### For Training

1. **Run on a single GPU**

```shell
python train.py
```

2. **Run on multiple GPUs** (2 GPUs for example)

```shell
python -m torch.distributed.launch --nproc_per_node=2 train.py
```

## Corresponding author information

For questions or collaboration, please contact:
- Zicheng Pan: 202530310158@shmtu.edu.cn
- Guangyue Li: liguangyue@stu.shmtu.edu.cn
- Yilin Dong: yldong@shmtu.edu.cn

## LICENSE

This repo is under the Apache-2.0 license. For commercial use, please contact the authors.

## To do

1. Enhance the codebase with comprehensive documentation and detailed inline comments.
2. Expose more interfaces to allow flexible parameter tuning.
