# Spatial Modeling of Environmental Data

This directory contains R scripts developed to model and predict the burn area of wildfires across Australia. The main challenge was creating a hybrid methodology which would be able to extract some significance from data which is highly zero-inflated and skewed. 

## Methodology

The core pipeline processes localised meteorological and topographical data over a two-decade observation period. The analysis is structured in two primary stages:

1. **Spatial Clustering:** A K-Means clustering algorithm partitions the geographical coordinates and historical response variables into distinct spatial clusters. This segmentation isolates coastal and inland weather dynamics, preventing global models from heavily smoothing local climatic extremes. This is an essential step that resulted in a substantial jump in model performance. 

2. **Generalized Additive Models (GAM):** Non-linear relationships between meteorological predictors (e.g., evaporation, precipitation, temperature, wind vectors) and the response variable are captured using Generlised Additive Models. To appropriately model the discrete mass at zero and the continuous, positively skewed non-zero values, the models utilise a Tweedie distribution as the link function. 

The `wildfire_gam_pipeline.R` demonstrates standard data transformation, procedural clustering, and the fitting of the Tweedie GAMs using the `mgcv` package.

## Data Description

| Variable (Role) | Units | Description |
| :--- | :--- | :--- |
| **Burn Area** (Response) | km² | Monthly burned area per polygon. Analysis uses the square root of aggregate values to handle extreme skewness and zero-inflation. |
| **Evaporation** (Predictor) | m | Mean monthly evaporation (water equivalent). |
| **Precipitation** (Predictor) | m | Mean monthly precipitation. |
| **Temperature** (Predictor) | K | Average monthly temperature measured at 2m altitude (Kelvin). |
| **Wind (E/N)** (Predictor) | m/s | Eastern and Northern components of wind velocity at 10m altitude. |
| **Coords** (Spatial) | Degrees | Longitude and Latitude for the centroid of each spatial polygon. |
| **Time** (Temporal) | Month/Year | Discrete indicator for the 235-month study period. |
