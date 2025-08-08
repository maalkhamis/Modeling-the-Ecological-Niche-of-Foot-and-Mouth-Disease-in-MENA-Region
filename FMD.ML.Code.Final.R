#Step 1: Load Required Libraries
rm(list = ls())

# Load all packages
library(pacman)
pacman::p_load('MRFcov', 'mrIML', 'tidyverse', 'future.apply','tidymodels', 'finetune',
               'themis', 'vip', 'flashlight', 'iml', 'vivid', 'igraph', 'ggnetwork', 'network',
               'gridExtra', 'xgboost', 'brulee', 'fastshap', 'tabnet', 'bonsai',
               'parsnip', 'cowplot', 'progress', 'hstats', 'geosphere', 'spdep', 'sp','doParallel','ncdf4','gridExtra','viridis')

library(randomForest)
library(caret)
library(pROC)
library(ROCR)
library(dplyr)
library(missForest)
library(tidyverse)
library(gbm)
library(pdp)
library(ggplot2)
library(iml)
library(maps) 
library(raster)
library(kernlab)
library(spatstat)
library(mapdata)
library(doParallel)
library(xgboost)
library(ncdf4)
library(gridExtra)


# for parallel model training
registerDoParallel(cores = 18)

#Step 2: Set Working Directory and Load Data
setwd("/Users/malkhamis/Desktop/OneDrive2/FMD ENM/FMD_ENM/")
source("functions.R")
source("functionsCV.R")
# Load shapefile
aeao <- shapefile("AEAO1.shp")

# Load FMD presence points
fmd <- read.csv("FMD25.csv")
head(fmd)
dim(fmd)
fmd<- unique(fmd) ### remove duplicate occurancces
dim(fmd)


coordinates(fmd) <- ~long + lat
proj4string(fmd) <- CRS("+proj=longlat +datum=WGS84")


#Step 3: Load and Crop Rasters
# Define extent
e <- extent(-27.16835, 68.72683, 11.58756, 44.85507)
param <- raster(nrow = 1440, ncol = 2400, ext = e)

# Load, crop, aggregate, and resample a raster
prepare_raster <- function(path, fact = 4) {
  r <- raster(path)
  r_crop <- crop(r, e)
  r_agg <- aggregate(r_crop, fact = fact, fun = max)
  resample(x = r_agg, y = param, method = "bilinear")  # Corrected line
}

# List of rasters with filenames and variable names
rasters_list <- list(
  "Bioclime/wc2.1_2.5m_bio_1.tif", "Bioclime/wc2.1_2.5m_bio_2.tif",
  "Bioclime/wc2.1_2.5m_bio_3.tif", "Bioclime/wc2.1_2.5m_bio_4.tif",
  "Bioclime/wc2.1_2.5m_bio_5.tif", "Bioclime/wc2.1_2.5m_bio_6.tif",
  "Bioclime/wc2.1_2.5m_bio_7.tif", "Bioclime/wc2.1_2.5m_bio_10.tif",
  "Bioclime/wc2.1_2.5m_bio_11.tif", "Bioclime/wc2.1_2.5m_bio_12.tif",
  "Bioclime/wc2.1_2.5m_bio_13.tif", "Bioclime/wc2.1_2.5m_bio_14.tif",
  "Bioclime/wc2.1_2.5m_bio_15.tif", "Bioclime/wc2.1_2.5m_bio_16.tif",
  "Bioclime/wc2.1_2.5m_bio_17.tif", "ndvifinal.tif", "Grass land/glc_shv10_03.Tif",
   "Crop land/glc_shv10_02.Tif", "Artificial surfaces/glc_shv10_01.Tif","wc2.1_5m_elev.tif",
  "Cattle.density/5_Ct_2010_Da.tif", "Goat.density/5_Gt_2010_Da.tif",
  "Sheep.density/5_Sh_2010_Da.tif","Wind.Speed/meanwind.tif",
  "Buffalo.density/6_Bf_2010_Aw.tif", "GRIP4_density_total/grip4_total_dens_m_km2.asc",
  "livestock production system/glps_gleam_61113_10km.tif",
  "Population_Density/pop_dens2015/w001001.adf"
)

raster_names <- c(
  "Annual Mean Temperature", "Mean Diurnal Range", "Isothermality", 
  "Temperature Seasonality", "Maximum Temperature of Warmest Month", 
  "Minimum Temperature of Coldest Month", "Temperature Annual Range", 
  "Mean Temperature of Warmest Quarter", "Mean Temperature of Coldest Quarter", 
  "Annual Precipitation", "Precipitation of Wettest Month", 
  "Precipitation of Driest Month", "Precipitation Seasonality", 
  "Precipitation of Wettest Quarter", "Precipitation of Driest Quarter", 
  "NDVI", "Grass Land", "Crop Land", "Artificial Surfaces", "Elevation", 
   "Cattle Density", "Goat Density", 
  "Sheep Density", "Wind Speed", "Buffalo Density", "Road Density", 
  "Livestock Production Systems", "Population Density"
)

# Process rasters
#this command takes around 5 mins on a 16-core PC!!!
raster_layers <- lapply(rasters_list, prepare_raster)
predictors <- stack(raster_layers)
names(predictors) <- raster_names

#Step 4: Prepare Modeling Data
# Extract values at presence points
presence_data <- raster::extract(predictors, fmd)
presence_data <- data.frame(presence_data)
#presence_data[is.na(presence_data)] <- 999
presence_data$Class <- 1

# Generate background points
bg <- data.frame(sampleRandom(predictors, 1833))
bg$Class <- 0

# Combine and clean
data_all <- rbind(presence_data, bg)
data_all <- data_all[complete.cases(data_all), ]
data_all$Class <- factor(data_all$Class, labels = c("Negative", "Positive"))

# --- Step 4.1: Remove Highly Correlated Variables ---
CorData <- data_all[, -which(names(data_all) == "Class")]
CorDataNum <- dplyr::select_if(CorData, is.numeric)

correlationMatrix <- cor(CorDataNum)
library(ggcorrplot)
ggcorrplot(correlationMatrix, hc.order = TRUE, type = "lower", lab = TRUE)

hc <- findCorrelation(correlationMatrix, cutoff = 0.7)
hc <- sort(hc)
reduced_Data <- CorDataNum[, -hc]
data_filtered <- cbind(Class = data_all$Class, reduced_Data)

# --- Step 4.2: Boruta Feature Selection ---
library(Boruta)
X <- data_filtered[, -which(names(data_filtered) == "Class")]
Y <- data_filtered$Class

set.seed(124)
boruta_result <- Boruta(X, Y, doTrace = 0, maxRuns = 500)
boruta_result #No attributes deemed unimportant
plot(boruta_result, xlab = "", xaxt = "n")
lz<-lapply(1:ncol(boruta_result$ImpHistory),function(i)
  boruta_result$ImpHistory[is.finite(boruta_result$ImpHistory[,i]),i])
names(lz) <- colnames(boruta_result$ImpHistory)
Labels <- sort(sapply(lz,median))
axis(side = 1,las=2,labels = names(Labels),
     at = 1:ncol(boruta_result$ImpHistory), cex.axis = 0.7)

final_vars <- getSelectedAttributes(boruta_result, withTentative = FALSE)
data_boruta <- data_filtered[, c("Class", final_vars)]

# Step 5: Random Forest Model
# Train/Test Split
set.seed(123)
inTrain <- createDataPartition(data_filtered$Class, p = .8, list = FALSE)
train_data <- data_filtered[inTrain, ]
test_data <- data_filtered[-inTrain, ]
test_data <- data_all[-inTrain, ]

# Cross-validation setup
ctrl <- trainControl(
  method = "repeatedcv", number = 10, repeats = 10,
  savePredictions = TRUE, classProbs = TRUE, summaryFunction = twoClassSummary
)

# Tune grid
rf_grid <- expand.grid(mtry = 3:6)

# Train model
set.seed(456)

rf_model <- caret::train(
  Class ~ ., 
  data = train_data, 
  method = "rf",
  trControl = ctrl, 
  tuneGrid = rf_grid, 
  metric = "ROC"
)

# Evaluate model
rf_model

#Step 6: Visualize Random Forest Predictions
rf_prediction <- raster::predict(predictors, rf_model, type = "prob", index = 2)
plot(rf_prediction, col = colorRampPalette(c("white", "orange", "red"))(255),
     main = "Predicted FMD Risk (Random Forest)")
plot(aeao, add = TRUE)
#points(fmd, col = "black", pch = 16, cex = 0.6)

# estimate model performance in terms of a confusion matrix from repeated cross-validation
oof <- rf_model$pred #01 fold cross validation -check if worked
head(oof)
tail(oof)#mtry = covariates used
# consider only the best tuned model - this checks performance
oof <- oof[oof$mtry==rf_model$bestTune[,'mtry'],]
repeats<-rf_model$control$repeats
caret::confusionMatrix(data = oof$pred, reference = oof$obs, positive = "Positive")
# estimate error rates from repeated cross-validation
EstimateErrorRateCV <- function(oof, repeats) {
  errors <- vector("numeric", repeats)
  for (i in 1:repeats) {
    fold_data <- oof[oof$Resample == paste0("Fold", ((i - 1) %% 10 + 1), ".Rep", ceiling(i / 10)), ]
    
    # Use caret's confusionMatrix without positive argument
    cm <- caret::confusionMatrix(fold_data$pred, fold_data$obs)
    
    errors[i] <- 1 - sum(diag(cm$table)) / sum(cm$table)
  }
  return(errors)
}
rm(oof,repeats)

## #------------------------------------------------------------------

## #------------------------------------------------------------------
## ################# Interpreting the best model #################
## #------------------------------------------------------------------

# Prepare data
# Prepare data
X <- data_filtered[, setdiff(names(data_filtered), "Class")]
Y <- data_filtered$Class

# Ensure Y is in correct format for iml
Y <- as.character(Y)

# create the iml object
#create predictor object. Add your model object name here (GLM, RF, GBM or SVM)
mod <- Predictor$new(rf_model, data = X, y = Y) #create predictor object
set.seed(123)
imp <-FeatureImp$new(mod, loss = "ce", compare='ratio', n.repetitions = 1) 
imp.dat<- imp$results
plot(imp)+ theme_bw()#plot results

#Partial Dependence
top <- imp$results$feature[1:6]
ice_curves <- lapply(top, FUN = function(x) {
  cice <- partial(rf_model, pred.var = x, center = TRUE, ice = TRUE, which.class="Positive",
                  prob = T) #note that we center values in the plotso these are centered ICE plots (cICE)
  autoplot(cice, rug = TRUE, train = data_filtered, alpha = 0.1) +
    theme_bw() +
    ylab("c-ICE")
})
#put them together
library(gridExtra)
grid.arrange(grobs = c(ice_curves), ncol = 3)

#' ###4.3 Interactions using Friedman's H index
#' 
#' Calculating Friedman's H index provides a robust way to assess the importance of interactions in shaping risk across models. The interactions identified can then be visualized using PD plots.
#' 
## ------------------------------------------------------------------------
library(iml)
set.seed(345)
mod <- Predictor$new(rf_model, data = X, y=Y, type='prob', class='Positive') #we just want  positive class results now


## ===========================
## XGBoost
## ===========================
set.seed(123)
xgb.grid <- expand.grid(nrounds = c(100, 200),
                        max_depth = c(10, 15),
                        eta = 0.1,
                        gamma = 0,
                        colsample_bytree = seq(0.5, 0.9, length.out = 3),
                        min_child_weight = 1,
                        subsample = 1)

xgb.fit <- caret::train(Class ~ ., 
                 data = train_data,
                 method = "xgbTree",
                 metric = "ROC",
                 trControl = ctrl,
                 tuneGrid = xgb.grid)


print(xgb.fit)

# Predict raster map
xgb_risk <- raster::predict(predictors, xgb.fit, type = "prob", index = 2)
plot(xgb_risk, col = colorRampPalette(c("white", "orange", "red"))(255),
     main = "Predicted FMD Risk (XGBoost)")
plot(aeao, add = TRUE)
#points(fmd, col = "black", pch = 16, cex = 0.6)
# estimate model performance in terms of a confusion matrix from repeated cross-validation
best <- xgb.fit$bestTune
oof <- xof <- xgb.fit$pred

oof <- oof[
  oof$nrounds == best$nrounds &
    oof$max_depth == best$max_depth &
    oof$eta == best$eta &
    oof$gamma == best$gamma &
    oof$colsample_bytree == best$colsample_bytree &
    oof$min_child_weight == best$min_child_weight &
    oof$subsample == best$subsample,
]
repeats <- xgb.fit$control$repeats
caret::confusionMatrix(data = oof$pred, reference = oof$obs, positive = "Positive")
xgb.error.cv <- EstimateErrorRateCV(oof = oof, repeats = repeats)

# Interpretation
mod <- Predictor$new(xgb.fit, data = X, y = Y) #create predictor object
set.seed(123)
imp <-FeatureImp$new(mod, loss = "ce", compare='ratio', n.repetitions = 1) 
imp.dat<- imp$results
plot(imp)+ theme_bw()#plot results

#Partial Dependence
top <- imp$results$feature[1:6]
ice_curves <- lapply(top, FUN = function(x) {
  cice <- partial(xgb.fit, pred.var = x, center = TRUE, ice = TRUE, which.class="Positive",
                  prob = T) #note that we center values in the plotso these are centered ICE plots (cICE)
  autoplot(cice, rug = TRUE, train = data_filtered, alpha = 0.1) +
    theme_bw() +
    ylab("c-ICE")
})
#put them together
library(gridExtra)
grid.arrange(grobs = c(ice_curves), ncol = 3)

#' ###4.3 Interactions using Friedman's H index
#' 
#' Calculating Friedman's H index provides a robust way to assess the importance of interactions in shaping risk across models. The interactions identified can then be visualized using PD plots.
#' 
## ------------------------------------------------------------------------
library(iml)
set.seed(345)
mod <- Predictor$new(xgb.fit, data = X, y=Y, type='prob', class='Positive') #we just want  positive class results now


## ===========================
## Support Vector Machine (SVM)
## ===========================
set.seed(123)
svm.fit <- caret::train(Class ~ ., 
                 data = train_data,
                 method = "svmRadial",
                 tuneLength = 10,
                 metric = "ROC",
                 trControl = ctrl)


print(svm.fit)

# Predict raster map
svm_risk <- raster::predict(predictors, svm.fit, type = "prob", index = 2)
plot(svm_risk, col = colorRampPalette(c("white", "orange", "red"))(255),
     main = "Predicted FMD Risk (SVM)")
plot(aeao, add = TRUE)
#points(fmd, col = "black", pch = 16, cex = 0.6)
# Get best tuning parameters
best <- svm.fit$bestTune
oof <- svm.fit$pred

# Filter for best sigma and C
oof <- oof[
  oof$sigma == best$sigma &
    oof$C == best$C,
]

# Estimate confusion matrix
repeats <- svm.fit$control$repeats
caret::confusionMatrix(data = oof$pred, reference = oof$obs, positive = "Positive")

# Estimate error rate
svm.error.cv <- EstimateErrorRateCV(oof = oof, repeats = repeats)
svm.error.cv 

# Interpretation
mod <- Predictor$new(svm.fit, data = X, y = Y) #create predictor object
set.seed(123)
imp <-FeatureImp$new(mod, loss = "ce", compare='ratio', n.repetitions = 1) 
imp.dat<- imp$results
plot(imp)+ theme_bw()#plot results

#Partial Dependence
top <- imp$results$feature[1:6]
ice_curves <- lapply(top, FUN = function(x) {
  cice <- partial(svm.fit, pred.var = x, center = TRUE, ice = TRUE, which.class="Positive",
                  prob = T) #note that we center values in the plotso these are centered ICE plots (cICE)
  autoplot(cice, rug = TRUE, train = data_filtered, alpha = 0.1) +
    theme_bw() +
    ylab("c-ICE")
})
#put them together
library(gridExtra)
grid.arrange(grobs = c(ice_curves), ncol = 3)

#' ###4.3 Interactions using Friedman's H index
#' 
#' Calculating Friedman's H index provides a robust way to assess the importance of interactions in shaping risk across models. The interactions identified can then be visualized using PD plots.
#' 
## ------------------------------------------------------------------------
library(iml)
set.seed(345)
mod <- Predictor$new(svm.fit, data = X, y=Y, type='prob', class='Positive') #we just want  positive class results now

## ===========================
## Logistic Regression (GLM)
## ===========================
set.seed(123)
glm.fit <- caret::train(Class ~ ., 
                 data = train_data,
                 method = "glm",
                 family = "binomial",
                 metric = "ROC",
                 trControl = ctrl)


print(glm.fit)

# Predict raster map
glm_risk <- raster::predict(predictors, glm.fit, type = "prob", index = 2)
plot(glm_risk, col = colorRampPalette(c("white", "orange", "red"))(255),
     main = "Predicted FMD Risk (Logistic Regression)")
plot(aeao, add = TRUE)
#points(fmd, col = "black", pch = 16, cex = 0.6)
# Out-of-fold predictions (no filtering needed)
oof <- glm.fit$pred
repeats <- glm.fit$control$repeats

# Confusion matrix
caret::confusionMatrix(data = oof$pred, reference = oof$obs, positive = "Positive")

# Error rate
glm.error.cv <- EstimateErrorRateCV(oof = oof, repeats = repeats)
glm.error.cv 

# Interpretation with IML
mod <- Predictor$new(glm.fit, data = X, y = Y) #create predictor object
set.seed(123)
imp <-FeatureImp$new(mod, loss = "ce", compare='ratio', n.repetitions = 1) 
imp.dat<- imp$results
plot(imp)+ theme_bw()#plot results

#Partial Dependence
top <- imp$results$feature[1:6]
ice_curves <- lapply(top, FUN = function(x) {
  cice <- partial(glm.fit, pred.var = x, center = TRUE, ice = TRUE, which.class="Positive",
                  prob = T) #note that we center values in the plotso these are centered ICE plots (cICE)
  autoplot(cice, rug = TRUE, train = data_filtered, alpha = 0.1) +
    theme_bw() +
    ylab("c-ICE")
})
#put them together
library(gridExtra)
grid.arrange(grobs = c(ice_curves), ncol = 3)

#' ###4.3 Interactions using Friedman's H index
#' 
#' Calculating Friedman's H index provides a robust way to assess the importance of interactions in shaping risk across models. The interactions identified can then be visualized using PD plots.
#' 
## ------------------------------------------------------------------------
library(iml)
set.seed(345)
mod <- Predictor$new(glm.fit, data = X, y=Y, type='prob', class='Positive') #we just want  positive class results now

################################################
## Exploring Interactions with H-Statistics ###
###############################################
set.seed(123)
hs <- hstats(
  object = xgb.fit,
  X = X_train_clean,
  type = "prob",
  class = "Positive"
)

plot(hs)                    # Barplot of H^2 for each variable
summary(hs)      
plot(h2_pairwise(hs, normalize = FALSE, squared = FALSE))

##individual Interactions###
# Define a custom prediction function for the 'Positive' class
rf_pred_fun <- function(model, newdata) {
  predict(model, newdata = newdata, type = "prob")[, "Positive"]
}

set.seed(123)
pd <- partial_dep(
  object = xgb.fit,
  v = c("Population.Density","Livestock.Production.Systems"),
  X = X_train_clean,
  grid_size = 1000,
  pred_fun = rf_pred_fun
)

plot(pd)

### categorical interactions ###
plot(pd, d2_geom = "line", show_points = FALSE)

#### Exploring Shaply values

##################################################
######### Exploring shapley values ###############
##################################################

# Pick a representative observation (e.g., the 10th row)
instance <- X[100, , drop = FALSE] ###Positive Site for All FMD
instance <- X[3100, , drop = FALSE] ###Negative Site for All FMD

instance <- X[100, , drop = FALSE] ###Positive Site for Serotype O
instance <- X[1900, , drop = FALSE] ###Negative Site for Serotype O

instance <- X[10, , drop = FALSE] ###Positive Site for Serotype A
instance <- X[243, , drop = FALSE] ###Negative Site for Serotype A

# Compute Shapley values
set.seed(123)
shap <- Shapley$new(mod, x.interest = instance)
plot(shap) + theme_minimal()
