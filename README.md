# TexAvatars-EMO

This repository performs extraction of extreme expression embeddings, which are used in [TexAvatars](https://github.com/summertight/TexAvatars_repo).


## ⚙️ Settings

Since this repository shares the same installation dependency with [EMOPortraits](https://github.com/neeek2303/EMOPortraits), please follow the instruction of [installation](https://github.com/neeek2303/EMOPortraits?tab=readme-ov-file#installation) section.


### Key Differences from Main Repository

#### 1. Minimal usage
Before following the instruction, please clone this repository to get the minimal requirements only.

```bash
# Instead of EMOPortraits,
git clone https://github.com/justin4ai/TexAvatars-EMO.git 
cd TexAvatars-EMO
```

#### 2. Refactored folder structure
When following [2. Installing Additional Repositories](https://github.com/neeek2303/EMOPortraits/tree/main?tab=readme-ov-file#2-installing-additional-repositories) and [3. Downloading Pre-trained Models and Dependencies](https://github.com/neeek2303/EMOPortraits/tree/main?tab=readme-ov-file#3-downloading-pre-trained-models-and-dependencies) sections, please install or download them inside ```pretrained_models/EMOPortraits/```. That is, 

```bash
cd pretrained_models/EMOPortraits

# Then sequentially follow the instructions
# Sec 2.
git clone XXX/face_detection.git
cd face_detection
pip install -e .

git clone XXX/roi_tanh_warping.git
...

# Sec 3.
unzip logs.zip -d ./
...

cd losses
...
unzip loss_model_weights.zip -d ./
...
```



## 🚀 Run

Run the following command to process a single sequence of certain ID:

```bash
python3 extract_embedding.py \
        --base_path XXX \
        --id 074 \
        --seq_type FREE
```

. If you want to process multiple sequences at once, edit ```extract_embeddings.sh``` then try:

```bash
bash extract_embeddings.sh
```

## Note

Because of the partial modification of codes, the integreation with the heavy installation instruction might be imperfect. 

Please prioritize the code files downloaded from this repository against redundancies or conflicts. If you still face problems, please report issues such that I could help.