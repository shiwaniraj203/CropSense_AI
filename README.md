# 🌱 CropSense AI - Intelligent Crop Recommendation System

A machine learning project that recommends optimal crops based on soil and environmental conditions using Random Forest algorithm.

## 🎯 Project Overview

**CropSense AI** analyzes soil nutrients (NPK), climate conditions (temperature, humidity, rainfall), and pH levels to recommend the most suitable crop for farmers. This helps optimize agricultural productivity and reduce crop failures.

## 📊 Dataset Information

- **Source**: Kaggle Crop Recommendation Dataset
- **Size**: 2,200+ samples
- **Crops**: 22 different crops (Rice, Wheat, Cotton, Sugarcane, etc.)
- **Features**: 7 parameters (N, P, K, Temperature, Humidity, pH, Rainfall)

## 🚀 Quick Setup

### 1. Prerequisites
- Python 3.11 (recommended for compatibility)
- VS Code

### 2. Installation Steps

```bash
# Clone or download the project
# Create virtual environment
py -3.11 -m venv cropsense_env

# Activate environment (Windows)
cropsense_env\Scripts\activate

# Activate environment (Mac/Linux)
source cropsense_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Download Dataset
1. Visit: [Kaggle Crop Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)
2. Download `Crop_recommendation.csv`
3. Place in project root folder

### 4. Run the Project
```bash
python cropsense_ai.py
```

## 📁 Project Structure

```
CropSense_AI/
├── cropsense_ai.py           # Main Python script
├── requirements.txt          # Dependencies
├── README.md                 # Project documentation
├── Crop_recommendation.csv   # Dataset (download separately)
├── cropsense_analysis.png    # Generated visualizations
└── feature_importance.png    # Feature analysis chart
```

## 🔬 Technical Details

### Algorithm: Random Forest Classifier
- **Why chosen**: Excellent for agricultural data, interpretable results, robust performance
- **Parameters**: 100 trees, max depth 10, min samples split 5
- **Accuracy**: Typically achieves 95-99% accuracy

### Key Features:
1. **Data Analysis**: Comprehensive exploration of agricultural data
2. **Visualizations**: 6 different charts showing data insights  
3. **Model Training**: Random Forest with optimal parameters
4. **Performance Evaluation**: Detailed accuracy and classification reports
5. **Feature Importance**: Analysis of which factors matter most
6. **Interactive System**: Real-time crop recommendations
7. **Professional Output**: Saves charts and provides detailed summaries

## 📈 Model Performance

- **Accuracy**: ~99% (typical for this dataset)
- **Most Important Features**: Usually K (Potassium), N (Nitrogen), P (Phosphorus)
- **Crops Supported**: 22 different crop types
- **Real-time Predictions**: Interactive input system included

## 🎓 Interview Preparation

### Key Talking Points:
- **Problem Solved**: Helping farmers optimize crop selection
- **Algorithm Choice**: Random Forest for interpretability and robustness  
- **Real Dataset**: Agricultural research data with 2200+ samples
- **Business Impact**: Potential 15-20% yield improvement
- **Feature Engineering**: Analysis of soil nutrients and climate factors

### Sample Questions & Answers:
**Q: Why Random Forest?**
A: "Random Forest is ideal for agricultural data because it handles mixed data types well, provides feature importance rankings, and doesn't require extensive parameter tuning. It's also interpretable - I can explain to farmers which soil factors matter most."

**Q: How does your model work?**
A: "The model analyzes 7 key parameters - soil nutrients (NPK), climate conditions (temperature, humidity, rainfall), and pH level. It then uses 100 decision trees voting together to recommend the optimal crop with confidence scores."

## 🔧 Troubleshooting

### Common Issues:

1. **Dataset not found**: Download CSV from Kaggle link
2. **Python version issues**: Use Python 3.11 for best compatibility
3. **Package installation fails**: Upgrade pip first: `pip install --upgrade pip`
4. **Plots not showing**: May need to install tkinter: `pip install tk`

## 📊 Output Files

The project generates:
- `cropsense_analysis.png`: Data exploration visualizations
- `feature_importance.png`: Feature importance ranking chart
- Console output with model performance metrics

## 🌟 Features

✅ **Beginner-Friendly**: Well-commented, easy to understand
✅ **Professional Quality**: Publication-ready visualizations  
✅ **Interactive System**: Real-time crop recommendations
✅ **High Accuracy**: 95-99% prediction accuracy
✅ **Real Dataset**: Authentic agricultural research data
✅ **Interview-Ready**: Complete documentation and explanations

## 📝 License

This project is for educational purposes. Dataset credit goes to the original Kaggle contributors.

## 🤝 Contributing

This project is for educational purposes. Dataset credit goes to the original Kaggle contributors.  
Contributions and suggestions are welcome to improve the project.

## 👩‍💻 Author

**Shiwani Raj**  
📧 Email: shiwaniraj203@gmail.com  
💼 LinkedIn: [Shiwani Raj](https://www.linkedin.com/in/shiwani-raj-1430761b8)

