# 🚗 Autonomous Vehicle Sensor Fusion & Trajectory Prediction

> Predicting real-world vehicle trajectories using deep learning — LSTM, GRU, and Transformer models trained on 11.8 million highway records.

[![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square&logo=tensorflow)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?style=flat-square&logo=keras)](https://keras.io)
[![Dataset](https://img.shields.io/badge/Dataset-NGSIM%20(1.4GB)-green?style=flat-square)](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj)
[![Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange?style=flat-square&logo=jupyter)](code.ipynb)

---

## 🌐 Live Project Page

**[View the interactive project showcase →](https://yourusername.github.io/autonomous-vehicle-trajectory-prediction)**

---

## 📌 Overview

This project builds and benchmarks three deep learning architectures for **vehicle trajectory prediction** using the real-world NGSIM (Next Generation Simulation) highway dataset. The goal is to accurately predict the next position (Local_X, Local_Y) of a vehicle given its last 10 timesteps of sensor data — a core challenge in autonomous driving systems.

**What makes this project valuable:**
- Trained on a massive, real-world dataset with 11.85 million records
- Compared 3 architectures: recurrent (GRU, LSTM) vs attention-based (Transformer)
- Used industry-standard AV metrics: ADE (Average Displacement Error) and FDE (Final Displacement Error)
- End-to-end pipeline from raw data to evaluated predictions

---

## 📊 Results at a Glance

| Model | MAE | RMSE | ADE | FDE |
|-------|-----|------|-----|-----|
| GRU | 0.0088 | 0.0261 | 0.0130 | 0.0130 |
| **LSTM** ⭐ | **0.0061** | **0.0251** | **0.0102** | **0.0102** |
| Transformer | 0.0148 | 0.0285 | 0.0222 | 0.0222 |

**LSTM achieved the best performance** across all four metrics, with the lowest MAE of 0.0061 — a ~31% improvement over GRU and ~59% over the Transformer.

---

## 🗂️ Dataset

**[NGSIM — Next Generation Simulation Vehicle Trajectories](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj)**

| Property | Value |
|----------|-------|
| Total Records | 11,850,526 rows |
| Total Features | 25 columns |
| File Size | ~1.4 GB |
| Locations | US-101 Highway, I-80 Freeway |
| Sampling | 100ms per frame |

> ⚠️ **Note:** Due to the 1.4 GB file size, the dataset is not included in this repository. Download it from the link above and place it in the project directory as `Next_Generation_Simulation__NGSIM__Vehicle_Trajectories_and_Supporting_Data.csv`.

### Features Used for Modeling
From the 25 available columns, 8 trajectory-relevant features were selected:

```
Vehicle_ID | Global_Time | Local_X | Local_Y | v_length | v_Width | Space_Headway | Time_Headway
```

**Target variables:** `Local_X`, `Local_Y` (next position)

---

## 🏗️ Project Structure

```
autonomous-vehicle-trajectory-prediction/
│
├── code.ipynb              # Main Jupyter notebook (full pipeline)
├── index.html              # GitHub Pages project showcase
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## 🔬 Methodology

### 1. Data Loading & EDA
- Loaded 11.85M records across 25 columns
- Examined missing values, distributions, and data types
- Reduced to 9 relevant columns and filtered for modeling

### 2. Feature Engineering & Preprocessing
- Dropped non-numeric `Location` column
- Applied **MinMaxScaler** normalization across all 8 features
- Sampled 150,000 rows for computational feasibility

### 3. Sequence Construction
```python
# Sliding window: 10 timesteps in → predict next (Local_X, Local_Y)
# Per-vehicle to preserve temporal continuity
X shape: (149030, 10, 8)
y shape: (149030, 2)
```

### 4. Train/Test Split
- **Train:** 119,224 sequences (80%)
- **Test:** 29,806 sequences (20%)
- `shuffle=True, random_state=42`

### 5. Model Architectures

**GRU (14,338 params):**
```
GRU(64) → Dropout(0.2) → Dense(2)
```

**LSTM (18,818 params):**
```
LSTM(64) → Dropout(0.2) → Dense(2)
```

**Transformer (6,722 params):**
```
Input → MultiHeadAttention(4 heads, key_dim=32) → Add & Norm
     → FFN[Dense(128, relu) → Dense(8)] → Add & Norm
     → GlobalAveragePooling1D → Dense(2)
```

All models: `optimizer=Adam`, `loss=MSE`, `epochs=10`, `batch_size=64`, `validation_split=0.2`

### 6. Evaluation Metrics
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **ADE** — Average Displacement Error (Euclidean distance averaged over all predictions)
- **FDE** — Final Displacement Error

---

## 🚀 Getting Started

### Prerequisites
```bash
python >= 3.10
```

### Installation
```bash
git clone https://github.com/yourusername/autonomous-vehicle-trajectory-prediction.git
cd autonomous-vehicle-trajectory-prediction
pip install -r requirements.txt
```

### Download the Dataset
1. Go to the [NGSIM dataset page](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj)
2. Download the CSV file
3. Place it in the project root as:
```
Next_Generation_Simulation__NGSIM__Vehicle_Trajectories_and_Supporting_Data.csv
```

### Run the Notebook
```bash
jupyter notebook code.ipynb
```

Run all cells in order. The notebook is self-contained and walks through every step of the pipeline.

---

## 📈 Key Insights

- **LSTM outperformed GRU** despite both being recurrent architectures — likely due to its gating mechanism retaining more long-range temporal dependencies in vehicle motion
- **Transformer underperformed** on this task — attention-based models benefit from larger sequence lengths and datasets; with a sequence of only 10 timesteps, the recurrent models had an advantage
- **Training was stable** for all three models, with validation loss converging smoothly by epoch 6–10
- **ADE/FDE < 0.015** for the best model on normalized data — strong trajectory prediction accuracy for highway driving scenarios

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.12 |
| Deep Learning | TensorFlow 2.x, Keras |
| Models | LSTM, GRU, Transformer (MultiHeadAttention) |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Environment | Jupyter Notebook |

---

## 📚 References

- [NGSIM Dataset — US DOT](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj)
- [Attention Is All You Need — Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)
- [LSTM — Hochreiter & Schmidhuber, 1997](https://www.bioinf.jku.at/publications/older/2604.pdf)

---

## 📄 License

This project is open source under the [MIT License](LICENSE).

---

<p align="center">Built with 🧠 for autonomous driving research</p>
