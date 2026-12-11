# BESTEM 2023 — SAP Challenge

> **2nd Place Winner** — Team **77777**

An AI-powered retail intelligence prototype built for the **SAP Challenge** at **BESTEM 2023** (BEST Engineering Marathon). The project combines time-series demand forecasting, inventory optimization, collaborative filtering, and Large Language Models (LLMs) to automate two core retail workflows:

1. **Smart Restock & Inventory Management** — Forecasting product demand, computing optimal reorder quantities and safety stock, and generating actionable resupply alerts for stock managers.
2. **Personalized Customer Recommendations** — Predicting product affinity from historical transactions and crafting tailored outreach messages for individual customers.

---

## Features

### 1. Demand Forecasting & Inventory Optimization (`mesaj_restock.py`)
- **Data Cleaning & Anomaly Detection**: Filters out inactive or low-volume SKUs, flags stock discrepancies (stagnant end-of-day stock or stock lower than recorded daily sales), and removes extreme sales outliers per product using iterative Z-score filtering.
- **Time-Series Forecasting**: Trains per-product **Prophet** models with daily seasonality and 95% confidence intervals, evaluating forecast accuracy on an 80/20 train–test split via **MAPE** (Mean Absolute Percentage Error).
- **Inventory Metrics**: Applies Newsvendor-based inventory formulas (configurable lead time, 95% target service level, and holding cost) to compute:
  - **Optimal Order Quantity**
  - **Reorder Point**
  - **Safety Stock**
  - **Estimated Holding Cost**
- **Automated Manager Briefings**: Ranks the top 10 highest-priority restock items (`0% < MAPE < 100%`) and uses **OpenAI (`gpt-3.5-turbo`)** to draft clear resupply recommendations for stock managers.

### 2. Collaborative Filtering & Customer Outreach (`recomandari.py`)
- **Matrix Factorization**: Builds a customer–product interaction dataset from purchase quantities and trains a **Singular Value Decomposition (SVD)** model using `scikit-surprise`.
- **Batch Recommendations**: Generates top product recommendations across customers and exports them to `customer_recommendations.txt`.
- **Personalized Messaging**: Accepts a `Customer ID` interactively, resolves the recommended product's catalog description, and uses **OpenAI (`gpt-3.5-turbo`)** to generate a customized recommendation message saved to `enhanced_customer.txt`.

---

## Workflow Overview

```mermaid
flowchart TD
    A[sales_and_eodStocksSheet1.csv] --> B[Anomaly & Z-Score Outlier Filtering]
    B --> C[Prophet Demand Forecasting]
    C --> D[Newsvendor Inventory Optimization]
    D --> E[OpenAI GPT-3.5 Stock Manager Alerts]

    F[tr11.xlsx] --> G[Customer-Product Matrix & SVD Training]
    G --> H[customer_recommendations.txt]
    G --> I[Interactive Customer Lookup]
    I --> J[OpenAI GPT-3.5 Personalized Pitch]
    J --> K[enhanced_customer.txt]
```

---

## Repository Structure

```text
bestem-hack/
├── mesaj_restock.py   # End-to-end restock forecasting + recommendation pipeline
├── recomandari.py     # Standalone collaborative filtering & customer outreach script
└── README.md          # Project documentation
```

---

## Prerequisites & Installation

- **Python** 3.9 – 3.11 (recommended for `scikit-surprise` and `prophet` wheel compatibility)
- An **OpenAI API key**

Install the required dependencies:

```bash
pip install numpy pandas scipy prophet scikit-surprise openpyxl "openai<1.0.0"
```

> **Note:** Both scripts use the `openai.ChatCompletion.create` interface from `openai<1.0.0` (e.g., `openai==0.28.1`). Make sure to configure a valid `openai.api_key` in the scripts before running them.

---

## Input Data Format

The competition datasets are not tracked in Git. Place the following files in the project root directory before running the scripts:

### 1. `sales_and_eodStocksSheet1.csv`
Used by `mesaj_restock.py` for inventory forecasting.

| Column | Type | Description |
| :--- | :--- | :--- |
| `Date` | `datetime` / `string` | Daily record date |
| `Product_ID` | `string` / `int` | Unique product identifier |
| `Sales` | `numeric` | Units sold on `Date` |
| `EndOfDayStock` | `numeric` | Remaining inventory at the end of `Date` |

### 2. `tr11.xlsx`
Used by `recomandari.py` (and the second stage of `mesaj_restock.py`) for customer recommendations.

| Column | Type | Description |
| :--- | :--- | :--- |
| `Date` | `datetime` (`YYYY-MM-DD HH:MM:SS`) | Transaction timestamp |
| `Customer ID` | `int` | Unique customer identifier |
| `Product_ID` | `string` / `int` | Purchased product identifier |
| `Quantity` | `numeric` | Quantity purchased |
| `Description` | `string` | Human-readable product name/description |

---

## Usage

### Run Customer Recommendations Only
Trains the SVD recommender, writes `customer_recommendations.txt`, and prompts for a `Customer ID` to generate a personalized pitch in `enhanced_customer.txt`:

```bash
python recomandari.py
```

### Run Full Restock + Recommendation Pipeline
Runs anomaly detection, Prophet forecasting, Newsvendor restock calculations, and stock manager alert generation, followed by the customer recommendation workflow:

```bash
python mesaj_restock.py
```

### Generated Outputs
- **Console output**: AI-generated restock advisories for the top 10 products requiring replenishment, plus the interactive customer message.
- `customer_recommendations.txt`: Batch list of top recommended `Product_ID`s per `Customer ID`.
- `enhanced_customer.txt`: Personalized product recommendation message for the queried customer.

---

## Team

Developed by **Team 77777** — **2nd Prize**, SAP Challenge @ **BESTEM 2023**.
