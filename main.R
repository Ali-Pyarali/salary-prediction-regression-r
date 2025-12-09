# ================================================
# Salary Prediction Using Linear Regression and Decision Tree in R
# ================================================

# ---------------------------------
# Loading in the necessary packages
# ---------------------------------

library(dplyr)       # Data wrangling
library(ggplot2)     # Plotting
library(readr)       # Reading data
library(caret)       # Splitting, modeling, normalization, evaluation
library(rpart)       # Decision Tree Regression
library(rpart.plot)  # Visualizing trees (optional)
library(Metrics)     # For RMSE (alternative to caret)

# ---------------------------------
# Loading Dataset
# ---------------------------------
data <- read.csv("salary_dataset.csv")


# ---------------------------------
# Data Cleaning
# ---------------------------------
head(data)
tail(data)

# Check for nulls and duplicates
sum(is.null(data))
sum(duplicated(data))

# Dropping duplicates
data <- distinct(data)
sum(duplicated(data))

# Inspect column names and structure
colnames(data)
str(data)

# Converting certain columns to required data types
data$Gender <- as.factor(data$Gender)
data$Education.Level <- as.factor(data$Education.Level)
data$Job.Title <- as.factor(data$Job.Title)

# Checking for blank in columns
sum(data$Gender == "")
sum(data$Education.Level == "")
sum(data$Job.Title == "")

# Converting blanks to NA
data$Gender[data$Gender == ""] <- NA
data$Education.Level[data$Education.Level == ""] <- NA
data$Job.Title[data$Job.Title == ""] <- NA

data <- na.omit(data) # Dropping Rows with NA Values

# Confirm structure again
str(data)

# Summary statistics
summary(data)
nrow(data)


# ================================================
# Data Manipulation
# ================================================

str(data)

# -- Performing One Hot Encoding
# Creating one-hot encoding for all three columns
one_hot_dummies <- dummyVars(~ Gender + Education.Level + Job.Title, data = data)

# Applying encoding to the columns
one_hot_columns <- predict(one_hot_dummies, newdata = data)

# Converting the results into a data frame
one_hot_columns <- data.frame(one_hot_columns)

# Removing the original categorical columns
data$Gender <- NULL
data$Education.Level <- NULL
data$Job.Title <- NULL

# Adding the encoded columns back into the main data frame
data <- cbind(data, one_hot_columns)

str(data)
colnames(data)


# -- Normalizing Feature Variables
# Dropping salary column temporarily
features <- data[, colnames(data) != "Salary"]

# Creating Normalization
norm_obj <- preProcess(features, method = c("range"))

# Applying normalization 
normalized_features <- predict(norm_obj, newdata = features)

# Adding Salary back into the dataframe
normalized_data <- cbind(normalized_features, Salary = data$Salary)


# -- Splitting Data into Training and Test with 80/20 Proportion

# Using Salary column to create the split
trainIndex <- createDataPartition(normalized_data$Salary, p = .8, list = FALSE)

# Creating the training and testing dataset
train_data <- normalized_data[trainIndex, ]
test_data <- normalized_data[-trainIndex, ]


# ================================================
# Building Models
# ================================================

# a) Multiple Linear Regression 

salary_lin_model <- lm(formula = Salary ~ ., data = train_data)
summary(salary_lin_model)


# b) Decision Trees Regression 
salary_dec_tree_model <- rpart(formula = Salary ~ ., 
                               data = train_data, method = "anova")
summary(salary_dec_tree_model)
rpart.plot(salary_dec_tree_model)

# ================================================
# Computing Coefficient and Mean Squared Error
# ================================================

# -- Coefficient of Determination for Multiple Linear Regression 
# Train Set
coeff_det_mlr_train <- summary(salary_lin_model)$r.squared
coeff_det_mlr_train

# Test Set
pred_mlr_test <- predict(salary_lin_model, newdata = test_data) 
actual_mlr_test <- test_data$Salary # Actual salaries from the test set

# Calculating SSE and SST
SSE_mlr_test <- sum((actual_mlr_test - pred_mlr_test)^2)
SST_mlr_test <- sum((actual_mlr_test - mean(actual_mlr_test))^2)

# Coefficient of Determination (R^2)
coeff_det_mlr_test <- 1 - (SSE_mlr_test / SST_mlr_test)
coeff_det_mlr_test



# -- Coefficient of Determination for Decision Trees Regression
# Train set
pred_tree_train <- predict(salary_dec_tree_model, newdata = train_data)
actual_tree_train <- train_data$Salary

# Calculating SSE and SST
SSE_tree_train <- sum((actual_tree_train - pred_tree_train)^2)
SST_tree_train <- sum((actual_tree_train - mean(actual_tree_train))^2)

# Coefficient of Determination
coeff_det_tree_train <- 1 - (SSE_tree_train / SST_tree_train)
coeff_det_tree_train


# Test set
pred_tree_test <- predict(salary_dec_tree_model, newdata = test_data)
actual_tree_test <- test_data$Salary # Actual Salaries from the test set

# Calculating SSE and SST
SSE_tree_test <- sum((actual_tree_test - pred_tree_test)^2)
SST_tree_test <- sum((actual_tree_test - mean(actual_tree_test))^2)

# Coefficient of Determination (R^2)
coeff_det_tree_test <- 1 - (SSE_tree_test / SST_tree_test)
coeff_det_tree_test


# -- RMSE for Multiple Linear Regression 
# Train set
pred_mlr_train <- predict(salary_lin_model, newdata = train_data)
rmse_actual_mlr_train <- train_data$Salary # Actual salaries
rmse_mlr_train <- sqrt(mean((rmse_actual_mlr_train - pred_mlr_train)^2)) # RMSE calculation
rmse_mlr_train


# Test set
pred_mlr_test <- predict(salary_lin_model, newdata = test_data)
rmse_actual_mlr_test <- test_data$Salary # Actual Salaries
rmse_mlr_test <- sqrt(mean((rmse_actual_mlr_test - pred_mlr_test)^2)) # RMSE Calculation
rmse_mlr_test

# -- RMSE for Decision Trees Regression 
# Train set
pred_tree_train <- predict(salary_dec_tree_model, newdata = train_data)
rmse_actual_tree_train <- train_data$Salary
rmse_tree_train <- sqrt(mean((rmse_actual_tree_train - pred_tree_train)^2)) # RMSE Calculation
rmse_tree_train

# Test set
pred_tree_test <- predict(salary_dec_tree_model, newdata = test_data)
rmse_actual_tree_test <- test_data$Salary
rmse_tree_test <- sqrt(mean((rmse_actual_tree_test - pred_tree_test)^2)) # RMSE Calculation
rmse_tree_test

# ================================================
# Goodness of Fit Scatter Plot on test set for both models
# ================================================

# -- Plot for For MLR
mlr_df <- data.frame(Actual = actual_mlr_test, Predicted = pred_mlr_test)
ggplot(mlr_df, aes(x = Actual, y = Predicted))+
  geom_point(color="blue")+
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed")+
  ggtitle("Goodness of Fit: Multiple Linear Regression")+
  xlab("Actual Salary") + 
  ylab("Predicted Salary")


# -- Plot for Decision Trees
tree_df <- data.frame(Actual = actual_tree_test, Predicted = pred_tree_test)
ggplot(tree_df, aes(x = Actual, y = Predicted))+
  geom_point(color="green")+
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed")+
  ggtitle("Goodness of Fit: Decision Tree Regression")+
  xlab("Actual Salary")+
  ylab("Predicted Salary")

# ================================================
# End of Analysis
# ================================================