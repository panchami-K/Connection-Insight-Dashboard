# Connection Insight Dashboard

## 📖 Overview
The **Connection Insight Dashboard** is a comprehensive analytics pipeline for mapping and analyzing social and professional networks.  
It processes connection data to uncover relationship structures, group dynamics, power hierarchies, and behavioral patterns — combining preprocessing, exploratory data analysis, advanced feature engineering, machine learning, graph neural networks (GNNs), and interactive visualization into a single framework.

---

## 🚀 Features
- **Automated preprocessing**:
  - Missing value imputation
  - Categorical encoding
  - Indicator column generation
- **Directory management**: Auto-creates raw/processed data folders.
- **Exploratory Data Analysis (EDA)**:
  - Network size & density
  - Centrality rankings (degree, betweenness, closeness)
  - Community detection
  - Anomaly identification
- **Advanced Feature Engineering**:
  - Graph-based metrics
  - Temporal interaction patterns
  - Rolling sentiment scores
  - Interaction diversity
  - Dimensionality reduction via PCA
- **Modeling Pipelines**:
  - Classical ML models
  - Imbalanced data handling
  - Graph Neural Network (GNN) node classification
- **Visualization**:
  - Static plots
  - Interactive network graphs saved to HTML

---

## 📂 Project Structure
connection-insight-dashboard/
│
├── data/
│ ├── raw/ # Original raw datasets (user-provided)
│ │ ├── connection.csv
│ │ └── connection1.csv
│ └── processed/ # Generated outputs
│ ├── processed_connections.csv
│ └── engineered_features.csv
│
├── src/
│ ├── data/ # Data prep & feature modules
│ │ ├── data_preprocessing.py
│ │ ├── eda.py
│ │ └── feature_engineering.py
│ ├── models/ # ML, imbalance, GNN
│ │ ├── modeling.py
│ │ ├── imbalance_handling.py
│ │ └── gnn_module.py
│ ├── analysis/ # Network analysis
│ │ └── network_analysis.py
│ └── visuals/ # Visualization utilities
│ └── visualize.py
│
├── main.py # Pipeline entrypoint
├── requirements.txt # Python dependencies
├── LICENSE # MIT License file
└── README.md # This file


---

## ⚙️ Setup & Installation

### 1️⃣ Clone the repository

git clone https://github.com/panchami-K/Connection-Insight-Dashboard

cd connection-insight-dashboard


### 2️⃣ Create and activate a virtual environment

python -m venv venv

On macOS/Linux:
source venv/bin/activate

On Windows PowerShell:
.\venv\Scripts\Activate.ps1


### 3️⃣ Install dependencies

pip install -r requirements.txt


### 4️⃣ Add your raw CSV files  
Place them in:

data/raw/connection.csv
data/raw/connection1.csv


---

## ▶️ Usage

### Run selected modules

python main.py

## 📜 License
This project is licensed under the **MIT License**.  
See the [LICENSE](LICENSE) file for full details.

---

## 👤 Author
**Panchami K**  
📧 Email: panchamik12345@gmail.com  
🔗 GitHub: [panchami-K](https://s.com/panchami-K)

# Connection-Insight-Dashboard
A fine-tuned model that processes user-described connections—friends, family, colleagues—to map relationships, identify group dynamics, uncover power structures, and detect behavioral patterns, delivering insights into social networks for better understanding and decision-making.
