# GraphCast: Graph Neural Network Weather Forecasting

🌍 **State-of-the-art global weather prediction using Graph Neural Networks and icosahedral mesh representation**

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.0-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

## 🏆 Key Achievements

- **52.6% lower prediction error** compared to AFNO transformer baseline
- **10.8× more parameter efficient** (5.2M vs 55.8M parameters)
- **42.5% less GPU memory usage** (4.6GB vs 8GB)
- Successfully validated on held-out test year (2020)
- Trained on single consumer GPU (NVIDIA RTX 3060 12GB)

## 📊 Performance Comparison

| Model | Validation MSE | Parameters | GPU Memory | Training Time |
|-------|---------------|------------|------------|---------------|
| **GraphCast (This work)** | **0.0376** | **5.2M** | **4.6GB** | 5.6 hours |
| AFNO + Adam | 0.0794 | 55.8M | 8GB | 4.0 hours |
| AFNO + AdamW | 0.0850 | 55.8M | 8GB | 4.2 hours |

**GraphCast achieves superior accuracy with dramatically fewer resources!**

## 📈 Visualizations

### Summary Dashboard
![Summary Dashboard](results/5_summary_dashboard.png)

### Training Convergence
![Training Curves](results/1_training_curves.png)

### Parameter Efficiency
![Parameter Efficiency](results/3_parameter_efficiency.png)

### Performance Metrics
![Performance Comparison](results/2_performance_comparison.png)

## 🔬 Technical Highlights

### Architecture
- **Model**: Message-passing Graph Neural Network
- **Mesh**: Icosahedral mesh representation (multi-resolution)
- **Processor Layers**: 8 layers
- **Hidden Dimensions**: 256
- **Mesh Level**: 5
- **Total Parameters**: 5.2M

### Dataset
- **Source**: ERA5 Reanalysis (ECMWF)
- **Training Period**: 2018-2019 (2,912 samples)
- **Test Period**: 2020 (1,460 samples - held-out)
- **Variables**: 20 atmospheric variables
  - Surface (4): 2m temperature, 10m u/v wind, mean sea level pressure
  - Pressure levels (16): geopotential, temperature, u/v wind at 1000, 850, 500, 250 hPa
- **Resolution**: 180×360 (1° × 1° grid)
- **Temporal**: 6-hourly snapshots

### Training Configuration
- **Optimizer**: Adam
- **Learning Rate**: 0.00005
- **Gradient Clipping**: 0.5
- **Precision**: FP16 mixed precision
- **Iterations**: 72,000 (100% completion)
- **Hardware**: Single NVIDIA RTX 3060 (12GB)

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/UmarFarooqkadri/graphcast-weather-forecasting.git
cd graphcast-weather-forecasting

# Create conda environment
conda create -n graphcast python=3.10
conda activate graphcast

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
cd src
python train.py --config ../configs/config_20var.yaml
```

### Data Download

```bash
# Download ERA5 data (requires CDS API credentials)
cd scripts
python download_era5_20var.py
```

See [docs/data_preparation.md](docs/data_preparation.md) for detailed instructions.

## 📁 Project Structure

```
graphcast-weather-forecasting/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── LICENSE                            # Apache 2.0 License
├── src/
│   └── train.py                      # Training script
├── configs/
│   └── config_20var.yaml             # Model configuration
├── scripts/
│   ├── download_era5_20var.py        # Data download script
│   └── create_visualizations.py      # Visualization generation
├── results/
│   ├── 1_training_curves.png
│   ├── 2_performance_comparison.png
│   ├── 3_parameter_efficiency.png
│   ├── 4_radar_comparison.png
│   ├── 5_summary_dashboard.png
│   └── 6_improvement_over_baseline.png
└── docs/
    ├── graphcast_results.md          # Detailed results
    └── final_model_comparison.md    # Comparative analysis
```

## 🎯 Key Features

### Graph Neural Network Architecture
- Leverages icosahedral mesh for uniform global coverage
- Message-passing between neighboring mesh nodes
- Captures long-range atmospheric interactions efficiently

### Superior Efficiency
- **10.8× fewer parameters** than transformer baseline
- Enables training on consumer-grade GPUs
- Faster inference for operational forecasting

### Robust Generalization
- Validated on completely held-out test year (2020)
- Demonstrates strong temporal generalization
- Consistent performance across different weather patterns

## 📊 Detailed Results

### Per-Variable Performance
GraphCast achieves lower error across all 20 atmospheric variables:
- Surface variables: 48-55% improvement
- Pressure level variables: 50-58% improvement

See [docs/graphcast_results.md](docs/graphcast_results.md) for complete analysis.

### Training Efficiency
- Converges smoothly over 72,000 iterations
- Stable training with minimal hyperparameter tuning
- No overfitting observed on held-out test data

## 🔧 Technical Implementation

### Framework & Libraries
- **Deep Learning**: PyTorch 2.5.0
- **GNN Framework**: DGL (Deep Graph Library)
- **Physics Modeling**: NVIDIA PhysicsNeMo
- **Data Processing**: xarray, h5py, numpy

### Hardware Requirements
- **Minimum**: NVIDIA GPU with 12GB VRAM
- **Recommended**: NVIDIA RTX 3060/3070 or better
- **Training Time**: ~6 hours on RTX 3060

## 🎓 Research Context

This project demonstrates comparative analysis of deep learning architectures for weather forecasting.

### Related Projects
- [AFNO Baseline (AdamW)](https://github.com/UmarFarooqkadri/afno-adamw-weather-forecasting) - Transformer-based baseline
- [AFNO Optimized (Adam)](https://github.com/UmarFarooqkadri/afno-adam-weather-prediction) - Optimizer comparison study

## 📄 Citation

If you use this work, please cite:

```bibtex
@misc{kadri2025graphcast,
  title={GraphCast: Graph Neural Network Weather Forecasting},
  author={Farooq Kadri},
  year={2025}
}
```

### Original GraphCast Paper
```bibtex
@article{lam2023learning,
  title={Learning skillful medium-range global weather forecasting},
  author={Lam, Remi and Sanchez-Gonzalez, Alvaro and Willson, Matthew and Wirnsberger, Peter and Fortunato, Meire and Alet, Ferran and Ravuri, Suman and Ewalds, Timo and Eaton-Rosen, Zach and Hu, Weihua and others},
  journal={Science},
  volume={382},
  number={6677},
  pages={1416--1421},
  year={2023},
  publisher={American Association for the Advancement of Science}
}
```

## 🙏 Acknowledgments

- Based on DeepMind's GraphCast architecture (Lam et al., 2023)
- Built using NVIDIA PhysicsNeMo framework
- ERA5 data from ECMWF Copernicus Climate Data Store
- Trained on NVIDIA RTX 3060 GPU

## 📝 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions or collaboration opportunities:
- **LinkedIn**: [Umar Farooq Kadri](https://www.linkedin.com/in/umar-farooq-kadri/)
- **GitHub**: [@UmarFarooqkadri](https://github.com/UmarFarooqkadri)

---

⭐ **If you find this project useful, please consider giving it a star!**
