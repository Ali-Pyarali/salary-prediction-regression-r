# Salary Prediction Using Regression Models in R

This project explores salary prediction using a dataset containing employee demographic and job-related features. Two models were developed and evaluated: **Multiple Linear Regression** and **Decision Tree Regression**. The project includes preprocessing, one-hot encoding, normalization, model training, evaluation, and visualization.

---

## Objective
Identify key demographic and professional factors that influence salary and compare the predictive accuracy of linear vs. tree-based regression models.

---

## Dataset
The dataset includes employee records with the following features:
- **Gender**
- **Education Level**
- **Job Title**
- **Salary**

---

## Methodology
1. **Data Cleaning**  
   - Removed duplicates  
   - Handled blank values  
   - Converted relevant columns to factors  

2. **Feature Engineering**  
   - One-hot encoding for categorical features  
   - Normalization of numerical variables  

3. **Modeling**  
   - Built and trained two models:  
     - Multiple Linear Regression  
     - Decision Tree Regression  

4. **Model Evaluation**  
   - Performance assessed using:  
     - Coefficient of Determination (R²)  
     - Root Mean Squared Error (RMSE)  
   - Visualized model performance using goodness-of-fit scatter plots  

---

## Results
- **Multiple Linear Regression**  
  - High R² and low RMSE on both train and test sets  
  - Predictions closely aligned with actual salaries  

- **Decision Tree Regression**  
  - Greater variance in prediction accuracy  
  - Performs well on lower salary ranges but tends to oversimplify at higher levels  

---

## Visualizations
- Goodness-of-fit scatter plots for both models  

---

## Technologies Used
- **R Programming**  
- Libraries: `dplyr`, `ggplot2`, `caret`, `rpart`, `rpart.plot`, `Metrics`  

---

## Future Improvements
- Experiment with Random Forest and Gradient Boosting for improved performance.  
- Tune hyperparameters of Decision Trees for better generalization.  
- Incorporate additional features (experience, skills) if available.  
