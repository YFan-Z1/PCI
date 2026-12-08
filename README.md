<div align="center">

# Prototype-Conditioned Imagination for Compositional Zero-Shot Learning

<h3><strong>ECCV 2026</strong></h3>

<p>
  <a href="mailto:yifanzhu12138@njust.edu.cn"><strong>Yifan Zhu</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="mailto:zhanghf@njust.edu.cn"><strong>Haofeng Zhang</strong></a><sup>&dagger;</sup>
</p>

<p>
  School of Computer Science and Engineering, Nanjing University of Science and Technology (NJUST), China<br>
  <sub><sup>&dagger;</sup>Corresponding Author</sub>
</p>

<p>
  <a href="https://eccv.ecva.net/"><img src="https://img.shields.io/badge/ECCV-2026-4b44ce.svg" alt="ECCV 2026"></a>
  <a href="#-citation"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" alt="Paper"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-%3E%3D2.1-ee4c2c.svg?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2ea44f.svg" alt="License: Apache-2.0"></a>
  <a href="https://github.com/YFan-Z1/PCI/stargazers"><img src="https://img.shields.io/github/stars/YFan-Z1/PCI?style=social" alt="GitHub Stars"></a>
</p>

<p>
  <a href="#-overview">Overview</a> &bull;
  <a href="#-main-results">Results</a> &bull;
  <a href="#-installation">Installation</a> &bull;
  <a href="#-dataset-preparation">Datasets</a> &bull;
  <a href="#-training--evaluation">Training &amp; Eval</a> &bull;
  <a href="#-model-zoo">Model Zoo</a> &bull;
  <a href="#-citation">Citation</a>
</p>

</div>

---

## 📢 News

- **[2026]** 🎉 **PCI** has been accepted to **ECCV 2026**!
- **[2026]** 🚀 Official PyTorch implementation and training/evaluation configurations are released.
- **[Upcoming]** 📦 Pretrained checkpoints for UT-Zappos, MIT-States, C-GQA, and Clothing16K will be uploaded soon.

---

## 🔍 Overview

**Compositional Zero-Shot Learning (CZSL)** aims to recognize unseen attribute–object compositions by recombining visual primitives learned from seen pairs. Existing VLM-based approaches often suffer from two limitations:
1. **Ambiguous Vision–Language Alignment**: Unconstrained cross-modal attention tends to collapse onto identical high-saliency patches, entangling semantically proximate primitives.
2. **Implicit Cross-Primitive Interaction**: Disentangling attributes and objects into isolated branches lacks an explicit mechanism to model how an attribute conditionally transforms an object.

To address both challenges, we propose **Prototype-Conditioned Imagination (PCI)**, a two-stage CLIP-based framework:

- **Stage I — Bidirectional Alignment and Disentanglement (BAD)**:
  - *Visual Enrichment (VE)* injects linguistic priors into pathway-specific visual tokens via cross-attention.
  - *Semantic Disentanglement (SD)* formulates text-to-patch alignment as an **entropic Optimal Transport (OT)** problem solved via Sinkhorn iterations with mixed marginal priors and JS-divergence regularization ($\mathcal{L}_{ot}$), enforcing globally consistent, competitive visual evidence allocation.
- **Stage II — Prototype-driven Compositional Modulation (PCM)**:
  - Freezes BAD and maintains a learnable bank of attribute prototypes refined with localized spatial context via a lightweight Q-Former and regularized by bidirectional alignment ($\mathcal{L}_{align}$) and orthogonality ($\mathcal{L}_{orth}$).
  - Selects the target attribute prototype via differentiable Gumbel-Softmax and applies **Feature-wise Linear Modulation (FiLM)** to object representations to synthesize *imagined* compositional features ($\widetilde{\mathbf{f}}_{ic}$).

<div align="center">
  <img src="assets/framework.png" width="96%" alt="PCI Framework Overview">
  <p><sub><strong>Figure 1.</strong> Overview of the proposed two-stage <strong>PCI</strong> framework: (a) Stage-I BAD with Visual Enrichment (VE) and Semantic Disentanglement (SD); (b) Optimal-Transport-regularized cross-modal attention in SD; (c) Stage-II PCM with context-refined attribute prototypes and conditional compositional modulation.</sub></p>
</div>

---

## 📊 Main Results

### 1. UT-Zappos, MIT-States, and C-GQA (CLIP ViT-L/14)

<div align="center">
<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Venue</th>
      <th colspan="4" align="center">UT-Zappos</th>
      <th colspan="4" align="center">MIT-States</th>
      <th colspan="4" align="center">C-GQA</th>
    </tr>
    <tr>
      <th align="center">U &uarr;</th>
      <th align="center">S &uarr;</th>
      <th align="center">HM &uarr;</th>
      <th align="center">AUC &uarr;</th>
      <th align="center">U &uarr;</th>
      <th align="center">S &uarr;</th>
      <th align="center">HM &uarr;</th>
      <th align="center">AUC &uarr;</th>
      <th align="center">U &uarr;</th>
      <th align="center">S &uarr;</th>
      <th align="center">HM &uarr;</th>
      <th align="center">AUC &uarr;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="14" align="center"><em><strong>Closed-World Setting</strong></em></td>
    </tr>
    <tr>
      <td>CLIP</td><td align="center">ICML'21</td>
      <td align="center">49.1</td><td align="center">15.8</td><td align="center">15.6</td><td align="center">5.0</td>
      <td align="center">30.2</td><td align="center">46.0</td><td align="center">26.1</td><td align="center">11.0</td>
      <td align="center">25.0</td><td align="center">7.5</td><td align="center">8.6</td><td align="center">1.4</td>
    </tr>
    <tr>
      <td>CSP</td><td align="center">ICLR'23</td>
      <td align="center">66.2</td><td align="center">64.2</td><td align="center">46.6</td><td align="center">33.0</td>
      <td align="center">49.9</td><td align="center">46.6</td><td align="center">36.3</td><td align="center">19.4</td>
      <td align="center">26.8</td><td align="center">28.8</td><td align="center">20.3</td><td align="center">6.2</td>
    </tr>
    <tr>
      <td>DFSP</td><td align="center">CVPR'23</td>
      <td align="center">71.7</td><td align="center">66.7</td><td align="center">47.2</td><td align="center">36.0</td>
      <td align="center">52.0</td><td align="center">46.9</td><td align="center">37.3</td><td align="center">20.6</td>
      <td align="center">32.0</td><td align="center">38.2</td><td align="center">27.1</td><td align="center">10.5</td>
    </tr>
    <tr>
      <td>Troika</td><td align="center">CVPR'24</td>
      <td align="center">73.8</td><td align="center">66.8</td><td align="center">54.6</td><td align="center">41.7</td>
      <td align="center">53.0</td><td align="center">49.0</td><td align="center">39.3</td><td align="center">22.1</td>
      <td align="center">35.7</td><td align="center">41.0</td><td align="center">29.4</td><td align="center">12.4</td>
    </tr>
    <tr>
      <td>MSCI</td><td align="center">IJCAI'25</td>
      <td align="center">75.5</td><td align="center">67.4</td><td align="center">59.2</td><td align="center">45.8</td>
      <td align="center">53.4</td><td align="center">50.2</td><td align="center">39.9</td><td align="center">22.8</td>
      <td align="center">38.2</td><td align="center">42.4</td><td align="center">31.7</td><td align="center">14.2</td>
    </tr>
    <tr>
      <td>Logic</td><td align="center">CVPR'25</td>
      <td align="center">74.9</td><td align="center">69.6</td><td align="center">57.8</td><td align="center">45.8</td>
      <td align="center">53.9</td><td align="center">50.8</td><td align="center">40.5</td><td align="center">23.4</td>
      <td align="center">39.4</td><td align="center">44.4</td><td align="center">33.3</td><td align="center">15.3</td>
    </tr>
    <tr>
      <td>CLUSPRO</td><td align="center">ICLR'25</td>
      <td align="center">76.0</td><td align="center">70.7</td><td align="center">58.5</td><td align="center">46.6</td>
      <td align="center">54.0</td><td align="center">52.1</td><td align="center">40.7</td><td align="center">23.8</td>
      <td align="center">37.8</td><td align="center">44.3</td><td align="center">32.8</td><td align="center">14.9</td>
    </tr>
    <tr>
      <td>VP-CMJL</td><td align="center">ICCV'25</td>
      <td align="center">76.3</td><td align="center">71.9</td><td align="center">58.5</td><td align="center">47.9</td>
      <td align="center">52.6</td><td align="center">51.8</td><td align="center">40.4</td><td align="center">23.3</td>
      <td align="center">40.2</td><td align="center">46.0</td><td align="center">34.9</td><td align="center">16.3</td>
    </tr>
    <tr>
      <td><strong>PCI (Ours)</strong></td><td align="center"><strong>ECCV'26</strong></td>
      <td align="center">76.0</td><td align="center">71.9</td><td align="center"><strong>60.4</strong></td><td align="center"><strong>49.0</strong></td>
      <td align="center">53.9</td><td align="center">52.7</td><td align="center"><strong>40.8</strong></td><td align="center"><strong>24.1</strong></td>
      <td align="center">42.7</td><td align="center">46.5</td><td align="center"><strong>36.4</strong></td><td align="center"><strong>17.6</strong></td>
    </tr>
    <tr>
      <td colspan="14" align="center"><em><strong>Open-World Setting</strong></em></td>
    </tr>
    <tr>
      <td>CLIP</td><td align="center">ICML'21</td>
      <td align="center">20.6</td><td align="center">15.7</td><td align="center">11.2</td><td align="center">2.2</td>
      <td align="center">14.3</td><td align="center">30.1</td><td align="center">12.8</td><td align="center">3.0</td>
      <td align="center">4.6</td><td align="center">7.5</td><td align="center">4.0</td><td align="center">0.3</td>
    </tr>
    <tr>
      <td>CSP</td><td align="center">ICLR'23</td>
      <td align="center">44.1</td><td align="center">64.1</td><td align="center">38.9</td><td align="center">22.7</td>
      <td align="center">15.7</td><td align="center">46.3</td><td align="center">17.4</td><td align="center">5.7</td>
      <td align="center">5.2</td><td align="center">28.7</td><td align="center">6.9</td><td align="center">1.2</td>
    </tr>
    <tr>
      <td>DFSP</td><td align="center">CVPR'23</td>
      <td align="center">60.0</td><td align="center">66.8</td><td align="center">44.0</td><td align="center">30.3</td>
      <td align="center">18.5</td><td align="center">47.5</td><td align="center">19.3</td><td align="center">6.8</td>
      <td align="center">7.2</td><td align="center">38.3</td><td align="center">10.4</td><td align="center">2.4</td>
    </tr>
    <tr>
      <td>Troika</td><td align="center">CVPR'24</td>
      <td align="center">61.2</td><td align="center">66.4</td><td align="center">47.8</td><td align="center">33.0</td>
      <td align="center">18.4</td><td align="center">48.8</td><td align="center">20.1</td><td align="center">7.2</td>
      <td align="center">7.9</td><td align="center">40.8</td><td align="center">10.9</td><td align="center">2.7</td>
    </tr>
    <tr>
      <td>MSCI</td><td align="center">IJCAI'25</td>
      <td align="center">63.0</td><td align="center">67.4</td><td align="center">53.2</td><td align="center">37.3</td>
      <td align="center">20.6</td><td align="center">49.2</td><td align="center">21.2</td><td align="center">7.9</td>
      <td align="center">10.6</td><td align="center">42.0</td><td align="center">13.7</td><td align="center">3.8</td>
    </tr>
    <tr>
      <td>Logic</td><td align="center">CVPR'25</td>
      <td align="center">63.7</td><td align="center">69.6</td><td align="center">50.8</td><td align="center">36.2</td>
      <td align="center">21.4</td><td align="center">50.7</td><td align="center">22.4</td><td align="center">8.7</td>
      <td align="center">9.3</td><td align="center">43.7</td><td align="center">12.6</td><td align="center">3.4</td>
    </tr>
    <tr>
      <td>CLUSPRO</td><td align="center">ICLR'25</td>
      <td align="center">66.2</td><td align="center">71.0</td><td align="center">54.1</td><td align="center">39.5</td>
      <td align="center">22.1</td><td align="center">51.2</td><td align="center">23.0</td><td align="center">9.3</td>
      <td align="center">8.3</td><td align="center">41.6</td><td align="center">11.6</td><td align="center">3.0</td>
    </tr>
    <tr>
      <td>VP-CMJL</td><td align="center">ICCV'25</td>
      <td align="center">66.6</td><td align="center">71.9</td><td align="center">54.5</td><td align="center">41.4</td>
      <td align="center">19.9</td><td align="center">51.8</td><td align="center">22.0</td><td align="center">8.3</td>
      <td align="center">11.5</td><td align="center">46.0</td><td align="center">15.5</td><td align="center">4.6</td>
    </tr>
    <tr>
      <td><strong>PCI (Ours)</strong></td><td align="center"><strong>ECCV'26</strong></td>
      <td align="center">68.2</td><td align="center">72.5</td><td align="center"><strong>56.1</strong></td><td align="center"><strong>42.1</strong></td>
      <td align="center">22.7</td><td align="center">52.5</td><td align="center"><strong>23.6</strong></td><td align="center"><strong>9.6</strong></td>
      <td align="center">12.0</td><td align="center">46.4</td><td align="center"><strong>15.6</strong></td><td align="center"><strong>4.8</strong></td>
    </tr>
  </tbody>
</table>
</div>

### 2. Clothing16K

<div align="center">
<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">Venue</th>
      <th colspan="4" align="center">Closed-World</th>
      <th colspan="4" align="center">Open-World</th>
    </tr>
    <tr>
      <th align="center">U &uarr;</th>
      <th align="center">S &uarr;</th>
      <th align="center">HM &uarr;</th>
      <th align="center">AUC &uarr;</th>
      <th align="center">U &uarr;</th>
      <th align="center">S &uarr;</th>
      <th align="center">HM &uarr;</th>
      <th align="center">AUC &uarr;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ADE</td><td align="center">CVPR'23</td>
      <td align="center">97.7</td><td align="center">98.2</td><td align="center">88.7</td><td align="center">92.4</td>
      <td align="center">73.1</td><td align="center">99.0</td><td align="center">74.2</td><td align="center">68.0</td>
    </tr>
    <tr>
      <td>CLPS</td><td align="center">TMM'25</td>
      <td align="center">98.9</td><td align="center">99.2</td><td align="center">91.7</td><td align="center">96.2</td>
      <td align="center">76.1</td><td align="center">99.2</td><td align="center">76.1</td><td align="center">71.5</td>
    </tr>
    <tr>
      <td>ATIF</td><td align="center">TMM'25</td>
      <td align="center">99.4</td><td align="center">99.0</td><td align="center">95.4</td><td align="center">96.6</td>
      <td align="center">93.9</td><td align="center">99.2</td><td align="center">92.0</td><td align="center">91.8</td>
    </tr>
    <tr>
      <td>AIF</td><td align="center">TMM'25</td>
      <td align="center">99.6</td><td align="center">99.5</td><td align="center">96.3</td><td align="center">98.2</td>
      <td align="center">92.2</td><td align="center">99.7</td><td align="center">90.3</td><td align="center">89.9</td>
    </tr>
    <tr>
      <td><strong>PCI (Ours)</strong></td><td align="center"><strong>ECCV'26</strong></td>
      <td align="center"><strong>99.9</strong></td><td align="center"><strong>99.7</strong></td><td align="center"><strong>98.6</strong></td><td align="center"><strong>99.2</strong></td>
      <td align="center"><strong>97.1</strong></td><td align="center"><strong>100.0</strong></td><td align="center"><strong>95.5</strong></td><td align="center"><strong>96.4</strong></td>
    </tr>
  </tbody>
</table>
</div>

### 3. Qualitative Case Studies

<div align="center">
  <img src="assets/qualitative.png" width="92%" alt="Qualitative Results">
  <p><sub><strong>Figure 2.</strong> Top-1 predictions comparing Stage-I BAD and the full PCI model on UT-Zappos and C-GQA. <span style="color:#4f8a10">Green</span> indicates correct predictions and <span style="color:#d8000c">red</span> marks errors.</sub></p>
</div>

---

## 📁 Project Structure

```text
PCI/
├── assets/                   # Figures used in README
├── clip_modules/             # CLIP backbone, tokenizer, and BPE vocabulary
├── config/
│   ├── BAD/                  # Stage-I (BAD) configs for Closed-World & Open-World
│   ├── PCM/                  # Stage-II (PCM) configs for Closed-World & Open-World
│   ├── BADSigLIP/            # SigLIP backbone configs
│   ├── PCI/                  # End-to-end ablation configs
│   └── TroikaPCM/            # PCM transferability configs
├── model/
│   ├── PCI/
│   │   ├── BAD.py            # Stage-I: Bidirectional Alignment & Disentanglement
│   │   ├── PCM.py            # Stage-II: Prototype-driven Compositional Modulation
│   │   └── OTAttention.py    # Entropic Optimal Transport Cross-Attention (Sinkhorn)
│   ├── ablation/             # Ablation variants (BADwoOT, PCIe2e)
│   ├── others/               # Baselines & transferability (Troika, MSCI, TroikaPCM)
│   ├── ThreeBranch.py        # Three-branch CLIP + AdaptFormer visual backbone
│   ├── common.py             # FiLM compositional modulation & shared layers
│   ├── losses.py             # OT JS-divergence, orthogonality & alignment losses
│   └── model_factory_final.py
├── tools/                    # Optimizers, schedules, and visualization helpers
├── dataset.py                # CompositionDataset loader
├── parameters.py             # CLI argument definitions
├── train.py                  # Training entry point
├── test.py                   # Closed-World & Open-World evaluation entry point
├── training_utils.py         # Step/epoch training loops and validation routines
└── utils.py                  # Seeding, logging, checkpoint loading, and utilities
```

---

## 🛠️ Installation

We recommend using **Python 3.10+**, **PyTorch >= 2.1**, and a CUDA-enabled GPU.

```bash
# 1. Clone the repository
git clone https://github.com/YFan-Z1/PCI.git
cd PCI

# 2. Create and activate a conda environment
conda create -n pci python=3.10 -y
conda activate pci

# 3. Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. Install dependencies
pip install -r requirements.txt
```

> **Note:** Pretrained OpenAI CLIP weights (`ViT-L-14`, `ViT-B/32`, etc.) are downloaded automatically to `~/.cache/clip` on the first run.

---

## 📦 Dataset Preparation

We follow the standard CZSL benchmarks and splits from [CSP](https://github.com/BatsResearch/csp) and [Troika](https://github.com/bighuang624/Troika):

| Dataset | $|\mathcal{A}|$ | $|\mathcal{O}|$ | Train Pairs / Images | Val Seen &amp; Unseen / Images | Test Seen &amp; Unseen / Images |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **UT-Zappos** | 16 | 12 | 83 / 22,998 | 15 + 15 / 3,214 | 18 + 18 / 2,914 |
| **MIT-States** | 115 | 245 | 1,262 / 30,338 | 300 + 300 / 10,420 | 400 + 400 / 12,995 |
| **C-GQA** | 413 | 674 | 5,592 / 26,920 | 1,252 + 1,040 / 7,280 | 888 + 923 / 5,098 |
| **Clothing16K** | 9 | 8 | 18 / 7,242 | 10 + 10 / 5,515 | 9 + 8 / 3,413 |

Organize the datasets and precomputed open-world feasibility scores under `data/` as follows:

```text
data/
├── ut-zappos/
│   ├── _images/
│   ├── compositional-split-natural/
│   │   ├── train_pairs.txt
│   │   ├── val_pairs.txt
│   │   └── test_pairs.txt
│   └── metadata_compositional-split-natural.t7
├── mit-states/
├── cgqa/
├── clothing16k/
├── feasibility_ut-zappos.pt      # Required for Open-World evaluation
├── feasibility_mit-states.pt     # Required for Open-World evaluation
└── feasibility_cgqa.pt           # Required for Open-World evaluation
```

> **Open-World Feasibility Calibration:** Following [CSP](https://github.com/BatsResearch/csp) and [Troika](https://github.com/bighuang624/Troika), Open-World evaluation filters infeasible attribute–object pairs using GloVe-based feasibility scores (`data/feasibility_<dataset>.pt`).

---

## 🚀 Training & Evaluation

PCI uses a clean **two-stage** training pipeline: first train **Stage-I (BAD)** to learn disentangled visual–textual primitive representations, then freeze BAD and train **Stage-II (PCM)** for prototype-conditioned compositional modulation.

### Stage I: Train BAD

```bash
# Example: C-GQA (Closed-World)
python train.py \
  --yml_path config/BAD/cgqa.yml \
  --num_workers 8 \
  --gpu_index 0
```

Other benchmarks:
```bash
python train.py --yml_path config/BAD/ut-zappos.yml   --num_workers 8 --gpu_index 0
python train.py --yml_path config/BAD/mit-states.yml  --num_workers 8 --gpu_index 0
python train.py --yml_path config/BAD/clothing16k.yml --num_workers 8 --gpu_index 0
```

### Stage II: Train PCM

Set `load_model` in `config/PCM/<dataset>.yml` to the best Stage-I BAD checkpoint (e.g., `results/cgqa/closed_world/BAD/best_model.pt`), then launch Stage-II training:

```bash
# Example: C-GQA (Closed-World)
python train.py \
  --yml_path config/PCM/cgqa.yml \
  --num_workers 8 \
  --gpu_index 0
```

> **Note:** In Stage II, `FT_Layer: ['proto']` automatically freezes all BAD parameters and only optimizes the PCM prototype bank, Q-Former, and FiLM modulation modules.

### Evaluation (Closed-World & Open-World)

```bash
# Closed-World evaluation
python test.py \
  --yml_path config/PCM/cgqa.yml \
  --load_model checkpoints/pci_cgqa.pt \
  --gpu_index 0

# Open-World evaluation (with feasibility calibration)
python test.py \
  --yml_path config/PCM/cgqa-ow.yml \
  --load_model checkpoints/pci_cgqa.pt \
  --gpu_index 0
```


---

## 🏆 Model Zoo

| Benchmark | Backbone | Closed-World (HM / AUC) | Open-World (HM / AUC) | Config | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **UT-Zappos** | CLIP ViT-L/14 | 60.4 / **49.0** | 56.1 / **42.1** | [`ut-zappos.yml`](config/PCM/ut-zappos.yml) | *Coming Soon* |
| **MIT-States** | CLIP ViT-L/14 | 40.8 / **24.1** | 23.6 / **9.6** | [`mit-states.yml`](config/PCM/mit-states.yml) | *Coming Soon* |
| **C-GQA** | CLIP ViT-L/14 | 36.4 / **17.6** | 15.6 / **4.8** | [`cgqa.yml`](config/PCM/cgqa.yml) | *Coming Soon* |
| **Clothing16K** | CLIP ViT-L/14 | 98.6 / **99.2** | 95.5 / **96.4** | [`clothing16k.yml`](config/PCM/clothing16k.yml) | *Coming Soon* |

---

## 📝 Citation

If you find this work helpful for your research, please consider starring ⭐ this repository and citing our paper:

```bibtex
@inproceedings{zhu2026pci,
  title     = {Prototype-Conditioned Imagination for Compositional Zero-Shot Learning},
  author    = {Zhu, Yifan and Zhang, Haofeng},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

---

## 🙏 Acknowledgements

Our codebase builds upon several excellent open-source projects, including [OpenAI CLIP](https://github.com/openai/CLIP), [CSP](https://github.com/BatsResearch/csp), [Troika](https://github.com/bighuang624/Troika), MSCI, and [POT (Python Optimal Transport)](https://pythonot.github.io/). We sincerely thank the authors for sharing their code and benchmarks.

