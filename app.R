
# ----------------------------
# 1) Install Packages
# ----------------------------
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

emd_available <- requireNamespace("EMD", quietly = TRUE)

deterministic_setup <- function(seed = 123L) {
  set.seed(seed)
  tensorflow::tf$random$set_seed(seed)
  if (requireNamespace("reticulate", quietly = TRUE)) {
    np <- reticulate::import("numpy", delay_load = TRUE)
    np$random$seed(as.integer(seed))
    
    pyrand <- reticulate::import("random", delay_load = TRUE)
    pyrand$seed(as.integer(seed))
  }
  Sys.setenv("TF_DETERMINISTIC_OPS" = "1")
}

# ----------------------------
# 2) Utilities: Indicators
# ----------------------------
compute_indicators <- function(df) {
  # df: columns date, open, high, low, close, volume
  o <- df$open; h <- df$high; l <- df$low; c <- df$close; v <- df$volume
  kc  <- TTR::keltnerChannels(HLC = cbind(h, l, c), n = 20)
  dch <- TTR::DonchianChannel(HL = cbind(h, l), n = 20)
  
  out <- tibble::tibble(
    date = df$date,
    Close  = c,
    High   = h,
    Low    = l,
    Volume = v,
    RA_5   = TTR::runSD(c, n = 5),
    RA_10  = TTR::runSD(c, n = 10),
    MACD   = TTR::MACD(c, 12, 26, 9)[, 1],
    CCI_20 = TTR::CCI(cbind(h, l, c), n = 20),
    ATR    = TTR::ATR(cbind(h, l, c), n = 14)[, "atr"],
    BollingerUpper = TTR::BBands(c, n = 5, sd = 2)[, "up"],
    BollingerLower = TTR::BBands(c, n = 5, sd = 2)[, "dn"],
    MA_5   = TTR::SMA(c, n = 5),
    MA_10  = TTR::SMA(c, n = 10),
    Momentum_30 = TTR::momentum(c, n = 30),
    Momentum_90 = TTR::momentum(c, n = 90),
    ROC        = TTR::ROC(c, n = 10),
    WPR_14     = TTR::WPR(HLC = cbind(h, l, c), n = 14),
    SOD_14     = TTR::stoch(cbind(h, l, c), nFastK = 14, nFastD = 3, nSlowD = 3)[, "fastK"],
    RSI_14     = TTR::RSI(c, n = 14),
    EMA_12     = TTR::EMA(c, n = 12),
    EMA_26     = TTR::EMA(c, n = 26),
    OBV        = TTR::OBV(c, v),
    StochRSIk_14 = TTR::stoch(TTR::RSI(c, n = 14))[, "fastK"],
    StochRSId_14 = TTR::stoch(TTR::RSI(c, n = 14))[, "fastD"],
    ADX_14     = TTR::ADX(cbind(h, l, c), n = 14)[, "ADX"],
    CMF        = TTR::CMF(cbind(h, l, c), volume = v),
    Vortex_14  = TTR::VHF(c, n = 14),
    TRIX_30    = TTR::TRIX(c, n = 30),
    WilliamsR  = TTR::WPR(HLC = cbind(h, l, c), n = 14),
    KCL_20 = kc[, "dn"],    
    KCB_20 = kc[, "mavg"],   
    KCU_20 = kc[, "up"],     
    DCL_20 = dch[, "low"],
    DCM_20 = dch[, "mid"],
    DCU_20 = dch[, "high"],
  ) %>%
    dplyr::arrange(date) %>%
    tidyr::fill(dplyr::everything(), .direction = "downup")

}

indicator_sets <- list(
  "Standard Indicators" = c(
    "Close","High","Low","Volume","MA_5","MA_10","EMA_12","EMA_26",
    "BollingerUpper","BollingerLower","RSI_14","MACD","ROC"
  ),
  "Standard Indicators with Stochastic Oscillator" = c(
    "Close","High","Low","Volume","MA_5","MA_10","EMA_12","EMA_26",
    "BollingerUpper","BollingerLower","RSI_14","MACD","ROC","SOD_14",
    "StochRSIk_14","StochRSId_14"
  ),
  "Advanced Indicators" = c(
    "Close","High","Low","Volume","RA_5","RA_10","CCI_20","ATR",
    "KCL_20","KCB_20","KCU_20","DCL_20","DCM_20","DCU_20",
    "TRIX_30","CMF","ADX_14","Momentum_30","Momentum_90"
  )
)

# ----------------------------
# 3) Data
# ----------------------------
fetch_data <- function(symbol, size = 2000, end_date = NULL) {
  end <- if (is.null(end_date)) Sys.Date() else as.Date(end_date)
  start <- end - max(size + 400, 800) # buffer for indicators
  tq <- tidyquant::tq_get(symbol, get = "stock.prices", from = start, to = end)
  if (nrow(tq) <= 60) stop("Not enough data returned.")
  tq %>%
    transmute(date = as.Date(date),
              open = open, high = high, low = low, close = adjusted, volume = volume) %>%
    arrange(date)
}

# ----------------------------
# 4) Feature generation
# ----------------------------
gen_features <- function(df_feats, n_components = NULL, use_emd = FALSE) {
  mat <- as.matrix(df_feats)
  mat_s <- scale(mat)
  if (use_emd && emd_available) {
    imf_list <- lapply(seq_len(ncol(mat_s)), function(i) {
      sig <- as.numeric(mat_s[, i])
      emd_res <- EMD::emd(sig) 
      if (!is.null(emd_res$imf)) emd_res$imf else matrix(sig, ncol = 1)
    })
    big <- do.call(cbind, imf_list)
    mat_pca <- prcomp(big, center = TRUE, scale. = TRUE)
  } else {
    mat_pca <- prcomp(mat_s, center = TRUE, scale. = TRUE)
  }
  
  if (is.null(n_components)) n_components <- ncol(df_feats)
  scores <- mat_pca$x[, seq_len(min(n_components, ncol(mat_pca$x))), drop = FALSE]
  
  list(
    x = scores,
    center = attr(mat_s, "scaled:center"),
    scale = attr(mat_s, "scaled:scale"),
    pca = mat_pca
  )
}

# ----------------------------
# 5) Windowing 
# ----------------------------
make_sequences <- function(x_mat, y_reg, y_cls, time_steps) {
  stopifnot(nrow(x_mat) == length(y_reg), nrow(x_mat) == length(y_cls))
  N <- nrow(x_mat)
  idx <- seq_len(N - time_steps)
  
  X <- array(NA_real_, dim = c(length(idx), time_steps, ncol(x_mat)))
  y_r <- numeric(length(idx))
  y_c <- numeric(length(idx))
  
  for (i in seq_along(idx)) {
    s <- idx[i]
    X[i,,] <- x_mat[s:(s + time_steps - 1), , drop = FALSE]
    y_r[i] <- y_reg[s + time_steps] 
    y_c[i] <- y_cls[s + time_steps]
  }
  
  list(X = X, y_reg = y_r, y_cls = y_c)
}

# ----------------------------
# 6) Models
# ----------------------------
build_model <- function(algorithm, input_timesteps, input_features, lr = 1e-3) {
  k_clear_session()
  optimizer <- optimizer_adam(learning_rate = lr)
  
  inp <- layer_input(shape = c(input_timesteps, input_features))
  
  if (algorithm == "LSTM") {
    base <- inp |> 
      layer_lstm(units = 200)
  } else if (algorithm == "BiLSTM") {
    base <- inp |> 
      bidirectional(layer_lstm(units = 200))
  } else if (algorithm == "CNN") {
    base <- inp |> 
      layer_conv_1d(filters = 128, kernel_size = 2, activation = "relu") |>
      layer_conv_1d(filters = 128, kernel_size = 2, activation = "relu") |>
      layer_max_pooling_1d(pool_size = 2) |>
      layer_flatten()
  } else { # ANN
    base <- inp |> 
      layer_flatten()
  }
  out_reg <- base |> layer_dense(units = 1, name = "reg")  
  out_cls <- base |> layer_dense(units = 1, activation = "sigmoid", name = "cls")
  
  model <- keras_model(inputs = inp, outputs = list(out_reg, out_cls))
  
  model |> compile(
    optimizer = optimizer,
    loss = list(reg = "mse", cls = "binary_crossentropy"),
    metrics = list(reg = list("mae"), cls = list("accuracy"))
  )
}

# ----------------------------
# 7) Metrics and eval
# ----------------------------
eval_metrics <- function(pred_reg, pred_cls, actual_reg, actual_cls) {
  pred_reg   <- as.numeric(pred_reg)
  actual_reg <- as.numeric(actual_reg)
  pred_cls   <- as.numeric(pred_cls)
  actual_cls <- as.numeric(actual_cls)
  mask_reg <- is.finite(pred_reg) & is.finite(actual_reg)
  mask_cls <- is.finite(pred_cls) & is.finite(actual_cls)
  
  if (!any(mask_reg)) {
    mse <- rmse <- mae <- r2 <- hit_rate <- NA_real_
  } else {
    pr <- pred_reg[mask_reg]
    ar <- actual_reg[mask_reg]
    mse  <- mean((pr - ar)^2)
    rmse <- sqrt(mse)
    mae  <- mean(abs(pr - ar))
    denom <- sum((ar - mean(ar))^2)
    r2 <- if (denom == 0) NA_real_ else 1 - sum((ar - pr)^2) / denom
    hit_rate <- mean(sign(pr) == sign(ar))
  }
  if (!any(mask_cls)) {
    accuracy <- NA_real_
  } else {
    pc <- pred_cls[mask_cls]
    ac <- actual_cls[mask_cls]
    accuracy <- mean((pc > 0.5) == (ac == 1))
  }
  
  list(
    mse       = mse,
    rmse      = rmse,
    mae       = mae,
    r2        = r2,
    hit_rate  = hit_rate,
    accuracy  = accuracy
  )
}

# ----------------------------
# 8) Train pipeline
# ----------------------------
train_pipeline <- function(df_all,
                           indicator_key = "Standard Indicators",
                           time_steps = 30, epochs = 50, batch_size = 32,
                           lr = 1e-3, algorithm = "LSTM",
                           use_emd = FALSE) {
  deterministic_setup(123L) 
  # indicators
  ind_df <- compute_indicators(df_all)
  
  # feature set
  feats <- indicator_sets[[indicator_key]]
  missing <- setdiff(feats, names(ind_df))
  if (length(missing)) stop("Missing indicators in set: ", paste(missing, collapse=", "))
  final_df <- ind_df |>
    dplyr::select(date, dplyr::all_of(feats)) |>
    tidyr::drop_na()
  ret <- log(final_df$Close) - dplyr::lag(log(final_df$Close))
  final_df <- final_df |>
    dplyr::mutate(ret = ret) |>
    tidyr::drop_na()
  y <- final_df$ret            
  y_cls <- ifelse(y > 0, 1, 0)
  X_raw <- final_df |> select(-date, -Close, -ret)
  fg <- gen_features(X_raw, n_components = ncol(X_raw), use_emd = use_emd)
  X <- fg$x
  n <- nrow(X)
  n_train <- floor(0.7 * n); n_dev <- floor(0.2 * n)
  
  seq_train <- make_sequences(
    X[1:n_train, , drop = FALSE],
    y[1:n_train],
    y_cls[1:n_train],
    time_steps
  )
  
  seq_dev <- make_sequences(
    X[(n_train+1):(n_train+n_dev), , drop = FALSE],
    y[(n_train+1):(n_train+n_dev)],
    y_cls[(n_train+1):(n_train+n_dev)],
    time_steps
  )
  
  seq_test <- make_sequences(
    X[(n_train+n_dev+1):n, , drop = FALSE],
    y[(n_train+n_dev+1):n],
    y_cls[(n_train+n_dev+1):n],
    time_steps
  )
  
  model <- build_model(algorithm, time_steps, ncol(X), lr)
  
  hist <- model |> fit(
    x = seq_train$X,
    y = list(reg = seq_train$y_reg, cls = seq_train$y_cls),
    validation_data = list(seq_dev$X,
                           list(reg = seq_dev$y_reg, cls = seq_dev$y_cls)),
    epochs = epochs,
    batch_size = batch_size,
    verbose = 0,
    callbacks = list(
      callback_early_stopping(patience = 8, restore_best_weights = TRUE)
    )
  )
  pred_dev  <- model |> predict(seq_dev$X)
  pred_test <- model |> predict(seq_test$X)
  
  pred_dev_reg  <- pred_dev[[1]]
  pred_dev_cls  <- pred_dev[[2]]
  pred_test_reg <- pred_test[[1]]
  pred_test_cls <- pred_test[[2]]
  
  m_dev <- eval_metrics(pred_dev_reg,  pred_dev_cls,
                        seq_dev$y_reg, seq_dev$y_cls)
  
  m_test <- eval_metrics(pred_test_reg, pred_test_cls,
                         seq_test$y_reg, seq_test$y_cls)
  list(
    model = model,
    history = hist,
    metrics = list(val = m_dev, test = m_test),
    splits = list(train = seq_train, dev = seq_dev, test = seq_test),
    y_cls = y_cls,
    recipe = list(center = fg$center, scale = fg$scale, pca = fg$pca,
                  feats = feats, time_steps = time_steps, use_emd = use_emd),
    splits = list(train = seq_train, dev = seq_dev, test = seq_test),
    dates = final_df$date 
  )
}

# ----------------------------
# 9) Save model and load
# ----------------------------
save_bundle <- function(obj, symbol, out_dir = "output") {
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  ts <- as.integer(Sys.time())
  base <- file.path(out_dir, sprintf("%s_%s", symbol, ts))
  h5 <- paste0(base, ".h5")
  info <- paste0(base, ".json")
  hist <- paste0(base, "_history.json")
  zip_path <- paste0(base, ".zip")
  save_model_hdf5(obj$model, h5)
  
  meta <- list(
    symbol = symbol,
    timestamp = ts,
    algorithm = obj$history$params$optimizer,
    indicator = obj$recipe$feats,
    time_steps = obj$recipe$time_steps,
    use_emd = obj$recipe$use_emd
  )
  
  write_json(meta, info, auto_unbox = TRUE, pretty = TRUE)
  write_json(list(
    evaluation_metrics = obj$metrics,
    training = list(loss = as.numeric(obj$history$metrics$loss),
                    val_loss = as.numeric(obj$history$metrics$val_loss))
  ), hist, auto_unbox = TRUE, pretty = TRUE)
  
  zip::zip(zip_path, files = c(h5, info, hist))
  file.remove(h5); file.remove(info); file.remove(hist)
  zip_path
}

load_bundle <- function(zip_path, out_dir = "output") {
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  unzip(zip_path, exdir = out_dir)
  stem <- tools::file_path_sans_ext(basename(zip_path))
  h5   <- file.path(out_dir, paste0(stem, ".h5"))
  info <- file.path(out_dir, paste0(stem, ".json"))
  hist <- file.path(out_dir, paste0(stem, "_history.json"))
  model <- load_model_hdf5(h5, compile = TRUE)
  meta <- read_json(info, simplifyVector = TRUE)
  history <- read_json(hist, simplifyVector = TRUE)
  file.remove(h5); file.remove(info); file.remove(hist)
  list(model = model, meta = meta, history = history)
}

# ----------------------------
# 10) Predict
# ----------------------------
predict_next <- function(symbol, date_str, bundle_or_obj, indicator_key, size,
                         use_emd = FALSE) {
  date_in <- as.Date(date_str)
  df <- fetch_data(symbol, size = size, end_date = date_in + 1)
  ind_df <- compute_indicators(df)
  feats <- indicator_sets[[indicator_key]]
  fd <- ind_df |> select(date, all_of(feats)) |> drop_na()
  fd_sub <- fd |> filter(date <= date_in)
  stopifnot(nrow(fd_sub) >= 60)
  y <- fd_sub$Close
  X_raw <- fd_sub |> select(-date, -Close)
  fg <- gen_features(X_raw, n_components = ncol(X_raw), use_emd = use_emd)
  X <- fg$x
  time_steps <- if (is.list(bundle_or_obj) && !is.null(bundle_or_obj$recipe$time_steps))
    bundle_or_obj$recipe$time_steps else 30
  seqX <- make_sequences(X, y, time_steps)
  actual <- tail(y, time_steps) 
  model <- if (!is.null(bundle_or_obj$model)) bundle_or_obj$model else bundle_or_obj
  preds <- as.numeric(model |> predict(seqX$X))
  
  # take the last window
  last_window <- X[(nrow(X) - time_steps + 1):nrow(X), , drop = FALSE]
  last_window_arr <- array(last_window, dim = c(1, time_steps, ncol(X)))
  next_pred <- as.numeric(model |> predict(last_window_arr))
  
  list(
    actual_tail = actual,
    predicted_tail = tail(preds, time_steps), 
    next_pred = next_pred,
    dates_tail = tail(fd_sub$date, time_steps + 1)
  )
}

# ----------------------------
# 11) UI page
# ----------------------------
ui <- fluidPage(
  theme = bslib::bs_theme(version = 5, bootswatch = "cosmo"),
  titlePanel("Stock Forecasting"),
  tabsetPanel(
    tabPanel("Train Model",
             sidebarLayout(
               sidebarPanel(
                 textInput("tr_symbol", "Stock Symbol", value = "AAPL"),
                 selectInput("tr_interval", "Interval", c("1d","30m","15m","5m"), selected = "1d"),
                 selectInput("tr_indicator", "Indicator Set", names(indicator_sets)),
                 selectInput("tr_algo", "Algorithm", c("LSTM","BiLSTM","CNN","ANN")),
                 sliderInput("tr_size", "Data Size", min = 1000, max = 4000, value = 2000, step = 1),
                 sliderInput("tr_epochs", "Epochs", min = 10, max = 100, value = 50, step = 1),
                 sliderInput("tr_batch", "Batch Size", min = 16, max = 128, value = 32, step = 16),
                 sliderInput("tr_timesteps", "Time Steps", min = 10, max = 90, value = 30, step = 1),
                 numericInput("tr_lr", "Learning Rate", value = 0.001, step = 0.0005, min = 1e-5),
                 checkboxInput("tr_emd", "Use EMD before PCA (if available)", value = FALSE),
                 dateInput("tr_end", "End Date (optional)", value = NULL),
                 actionButton("btn_train", "Train")
               ),
               mainPanel(
                 tags$em("Intraday intervals are mapped to daily in this demo."),
                 hr(),
                 verbatimTextOutput("train_metrics"),
                 plotlyOutput("loss_plot"),
                 plotlyOutput("val_plot"),
                 downloadButton("btn_save", "Save Model Bundle (zip)")
               )
             )
    ),
    tabPanel("Load Model",
             sidebarLayout(
               sidebarPanel(
                 fileInput("load_zip", "Upload Model Bundle (.zip)", accept = ".zip"),
                 actionButton("btn_load", "Load Model")
               ),
               mainPanel(
                 verbatimTextOutput("load_status")
               )
             )
    ),
    tabPanel("Predict",
             sidebarLayout(
               sidebarPanel(
                 textInput("pr_symbol", "Stock Symbol", value = "AAPL"),
                 dateInput("pr_date", "Date (YYYY-MM-DD)", value = Sys.Date()),
                 actionButton("btn_predict", "Predict")
               ),
               mainPanel(
                 verbatimTextOutput("pred_value"),
                 plotlyOutput("pred_plot")
               )
             )
    ),
    tabPanel("Optimize Hyperparameters",
             sidebarLayout(
               sidebarPanel(
                 textInput("op_symbol", "Stock Symbol", value = "AAPL"),
                 selectInput("op_indicator", "Indicator Set", names(indicator_sets)),
                 numericInput("op_trials", "Number of Trials", value = 10, min = 5, step = 1)
               ),
               mainPanel(
                 verbatimTextOutput("opt_results")
               )
             )
    )
  )
)

# ----------------------------
# 12) Server
# ----------------------------
server <- function(input, output, session) {
  rv <- reactiveValues(
    train_obj = NULL,
    last_symbol = NULL,
    loaded = NULL
  )
  
  observeEvent(input$btn_train, {
    req(input$tr_symbol)
    withProgress(message = "Training...", value = 0, {
      incProgress(0.1, "Fetching data")
      df <- fetch_data(input$tr_symbol, size = input$tr_size,
                       end_date = if (!is.null(input$tr_end)) input$tr_end else NULL)
      
      incProgress(0.3, "Fitting model")
      tr <- train_pipeline(
        df_all = df,
        indicator_key = input$tr_indicator,
        time_steps = input$tr_timesteps,
        epochs = input$tr_epochs,
        batch_size = input$tr_batch,
        lr = input$tr_lr,
        algorithm = input$tr_algo,
        use_emd = isTRUE(input$tr_emd)
      )
      rv$train_obj <- tr
      rv$last_symbol <- input$tr_symbol
      incProgress(0.9, "Finalizing")
    })
    
    # show metrics
    out <- capture.output({
      cat("Validation metrics:\n"); print(rv$train_obj$metrics$val)
      cat("\nTest metrics:\n"); print(rv$train_obj$metrics$test)
    })
    output$train_metrics <- renderText(paste(out, collapse = "\n"))
    
    # loss curves
    output$loss_plot <- renderPlotly({
      df <- tibble(
        epoch = seq_along(rv$train_obj$history$metrics$loss),
        loss = as.numeric(rv$train_obj$history$metrics$loss)
      )
      plot_ly(df, x = ~epoch, y = ~loss, type = 'scatter', mode = 'lines') |>
        layout(title = "Training Loss", xaxis = list(title="Epoch"), yaxis = list(title="Loss"))
    })
    output$val_plot <- renderPlotly({
      df <- tibble(
        epoch = seq_along(rv$train_obj$history$metrics$val_loss),
        val_loss = as.numeric(rv$train_obj$history$metrics$val_loss)
      )
      plot_ly(df, x = ~epoch, y = ~val_loss, type = 'scatter', mode = 'lines') |>
        layout(title = "Validation Loss", xaxis = list(title="Epoch"), yaxis = list(title="Loss"))
    })
  })
  
  # Save bundle
  output$btn_save <- downloadHandler(
    filename = function() {
      paste0(rv$last_symbol %||% "model", "_bundle.zip")
    },
    content = function(file) {
      req(rv$train_obj, rv$last_symbol)
      path <- save_bundle(rv$train_obj, rv$last_symbol, out_dir = "output")
      file.copy(path, file, overwrite = TRUE)
    }
  )
  
  # Load bundle
  observeEvent(input$btn_load, {
    req(input$load_zip)
    tmp <- input$load_zip$datapath
    lb <- load_bundle(tmp, out_dir = tempdir())
    rv$loaded <- lb
    output$load_status <- renderText({
      paste("Loaded bundle. Keys:", paste(names(lb), collapse = ", "))
    })
  })
  
  # Predict
  observeEvent(input$btn_predict, {
    req(input$pr_symbol)
    # prefer trained object, else loaded model
    if (!is.null(rv$train_obj)) {
      bundle_like <- rv$train_obj
      indicator_key <- names(indicator_sets)[[1]]
      indicator_key <- rv$train_obj$recipe$feats %||% "Standard Indicators"
      ikey <- NULL
      for (nm in names(indicator_sets)) {
        if (setequal(indicator_sets[[nm]], rv$train_obj$recipe$feats)) { ikey <- nm; break }
      }
      if (is.null(ikey)) ikey <- "Standard Indicators"
      
      pred <- predict_next(
        symbol = input$pr_symbol,
        date_str = as.character(input$pr_date),
        bundle_or_obj = rv$train_obj,
        indicator_key = ikey,
        size = 2000,
        use_emd = isTRUE(rv$train_obj$recipe$use_emd)
      )
    } else if (!is.null(rv$loaded)) {
      pred <- predict_next(
        symbol = input$pr_symbol,
        date_str = as.character(input$pr_date),
        bundle_or_obj = rv$loaded$model,
        indicator_key = "Standard Indicators",
        size = 2000,
        use_emd = FALSE
      )
    } else {
      showNotification("Train or load a model first.", type = "error")
      return(NULL)
    }
    
    output$pred_value <- renderText({
      paste0("Predicted price for ", input$pr_symbol, " on ",
             as.character(input$pr_date), ": ", round(pred$next_pred, 4))
    })
    
    output$pred_plot <- renderPlotly({
      df <- tibble(
        date = pred$dates_tail[1:length(pred$actual_tail)],
        Actual = as.numeric(pred$actual_tail),
        Predicted = as.numeric(pred$predicted_tail)
      )
      p <- plot_ly(df, x = ~date) |>
        add_lines(y = ~Actual, name = "Actual") |>
        add_lines(y = ~Predicted, name = "Predicted") |>
        add_markers(x = tail(pred$dates_tail, 1), y = pred$next_pred, name = "Next Pred", marker = list(size = 10)) |>
        layout(title = paste("Actual vs Predicted -", input$pr_symbol),
               xaxis = list(title = "Date"), yaxis = list(title = "Price"))
      p
    })
  })

  observeEvent(input$op_trials, ignoreInit = TRUE, {
    output$opt_results <- renderText("Ready to optimize. Click the button when implemented.")
  })
  
  observeEvent(input$op_trials, ignoreInit = TRUE, { })
  observeEvent(input$op_symbol, ignoreInit = TRUE, { })
}

shinyApp(ui, server)

