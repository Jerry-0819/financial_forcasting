# 📈 Financial Stock Forecasting (Shiny)

An interactive **Shiny application** for stock price prediction using machine learning models, with a focus on **LSTM neural networks**.  
The app allows users to train models, load saved models, make predictions, and optimize hyperparameters through a web interface.

---

## 🚀 Features

- Interactive Shiny dashboard
- Stock data retrieval using `tidyquant`
- Technical indicators (TTR)
- LSTM-based time series forecasting
- Hyperparameter optimization (Bayesian Optimization)
- Model evaluation with multiple metrics

---

## 📂 Project Structure

```text
financial_forcasting/
├── app.R            # Main Shiny application
├── rsconnect/       # Shiny deployment metadata
├── README.md        # Project documentation
└── .gitignore
```

---

## 📦 Requirements

- **R >= 4.0**
- **Python** (required for TensorFlow backend)

---

## 🛠️ Install Required R Packages

Run the following in **R** before launching the app:

```r
pkgs <- c(
  "shiny","bslib","tidyverse","lubridate","jsonlite","zip","DT","plotly",
  "tidyquant","TTR","keras","tensorflow","rsample","yardstick","recipes",
  "ParBayesianOptimization","withr"
)

to_install <- pkgs[!pkgs %in% installed.packages()[,1]]
if (length(to_install)) install.packages(to_install, quiet = TRUE)

suppressPackageStartupMessages({
  library(shiny); library(bslib); library(tidyverse); library(lubridate)
  library(jsonlite); library(zip); library(DT); library(plotly)
  library(tidyquant); library(TTR); library(keras); library(tensorflow)
  library(rsample); library(yardstick); library(recipes)
  library(ParBayesianOptimization); library(withr)
})
```

---

## 🧠 TensorFlow Setup (First Time Only)

```r
keras::install_keras()
```

---

## 🖥️ Application Interface & Usage

![Shiny App Interface](images/app_overview.png)

The Shiny application provides an interactive interface for configuring, training, and evaluating stock price prediction models.

---

### 🔧 Key Controls

#### 📈 Stock Symbol
- Enter a valid stock ticker (e.g. `AAPL`, `MSFT`, `TSLA`)
- The app automatically fetches historical price data for the selected symbol

---

#### ⏱️ Interval
- Select the data frequency (e.g. `1d`)
- In this demo, **intraday intervals are mapped to daily data** for consistency

---

#### 📊 Data Size
- Controls the number of historical observations used for training
- Larger values provide more historical context but increase training time
- Smaller values train faster but may reduce predictive performance

---

#### ⚙️ Model Hyperparameters
Users can adjust:
- **Epochs**: number of training iterations
- **Batch Size**: number of samples per gradient update
- **Time Steps**: length of input sequences for the LSTM
- **Learning Rate**: optimization step size

These parameters directly affect model convergence and generalization.

---

### ▶️ Training the Model

When the **Train Model** button is clicked:

1. Historical stock data is downloaded and preprocessed
2. Technical indicators are computed
3. The dataset is split into **training**, **validation**, and **test** sets
4. An **LSTM neural network** is trained using the selected parameters
5. Model performance is evaluated and displayed in real time

---

### 📊 Output Metrics

After training completes, the app displays:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R²
- Hit Rate
- Directional Accuracy

Metrics are reported separately for:
- **Validation dataset**
- **Test dataset**

This allows users to assess both model fit and generalization performance.

---

## 💼 Project Motivation

This project was inspired by my previous professional experience as a **Data Scientist**, where a core responsibility involved **iteratively adjusting model parameters** to improve predictive performance under real-world constraints.

In practice, effective forecasting is not achieved through a fixed model configuration, but through **systematic experimentation with data size, time windows, learning rates, and training dynamics**. This application was designed to reflect that workflow by allowing users to interactively modify model hyperparameters and immediately observe their impact on performance metrics.

The Shiny interface bridges theoretical modeling and applied decision-making, mirroring how machine learning models are tuned and evaluated in industry settings.

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**.  
It does **not** constitute financial advice.

---

## 👤 Author

**Yanzhi (Jerry) Cui**  
UC Berkeley, Applied Mathematics
