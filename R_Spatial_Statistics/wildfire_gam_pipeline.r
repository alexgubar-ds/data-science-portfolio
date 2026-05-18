# K-Means Clustering and Tweedie GAMs from MMath Capstone Project

library(dplyr)
library(ggplot2)
library(mgcv)

# ===================
# 1. Data Preparation
# ===================

prepare_spatial_data <- function(burn_area_matrix, meteorology_array, coordinates) {

  # Calculate square root of total burn area to help combat extreme right-skewness
  total_burn_area <- colSums(replace(burn_area_matrix, burn_area_matrix < 0, NA), na.rm = TRUE)
  sqrt_burn_area <- sqrt(total_burn_area)
  
  # Extract meteorological predictors; dimensions aligned with burn area observations
  met_features <- apply(meteorology_array[, , 6:10], 3, colSums, na.rm = TRUE)
  
  # Construct analysis dataframe
  df <- data.frame(
    sqrt_burn_area = sqrt_burn_area,
    latitude       = coordinates[, 1],
    longitude      = coordinates[, 2],
    evaporation    = met_features[, 1],
    precipitation  = met_features[, 2],
    temperature    = met_features[, 3],
    wind_east      = met_features[, 4],
    wind_north     = met_features[, 5]
  )
  
  return(na.omit(df))
}

# ========================
# 2. Geospatial Clustering
# ========================

cluster_spatial_regions <- function(df, n_clusters = 3, seed = 42) {
  set.seed(seed)
  
  # Isolate coordinates and burn area for clustering
  cluster_features <- df %>% select(sqrt_burn_area, latitude, longitude)
  
  # Apply K-Means
  km_model <- kmeans(scale(cluster_features), centers = n_clusters)
  df$cluster <- as.factor(km_model$cluster)
  
  return(df)
}

# ================
# 3. Model Fitting
# ================

fit_tweedie_gam <- function(cluster_df, tweedie_p = 1.2) {
  # Tweedie distribution selected to handle zero-mass and positive continuous skew
  formula <- sqrt_burn_area ~ s(evaporation) + 
                              s(precipitation) + 
                              s(temperature) + 
                              s(wind_east) + 
                              s(wind_north) + 
                              s(latitude) + 
                              s(longitude)
  
  model <- gam(
    formula,
    family = Tweedie(p = tweedie_p),
    data = cluster_df,
    method = "REML"
  )
  
  return(model)
}

# =========================
# Execution (Example Usage)
# =========================

# df <- prepare_spatial_data(BA, X.met, coords)
# df_clustered <- cluster_spatial_regions(df, n_clusters = 3)
 
#   # Fit models per cluster with region-specific Tweedie power parameters

# models <- lapply(1:3, function(i) {
#   cluster_data <- df_clustered %>% filter(cluster == i)
#
#   # Power parameter varied between 1.05 and 1.3 based on regional patterns
#   fit_tweedie_gam(cluster_data, tweedie_p = 1.2) 
#
# })