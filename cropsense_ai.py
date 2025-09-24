# CropSense AI - Crop Recommendation System

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("🌱 Welcome to CropSense AI - Intelligent Crop Recommendation System")
print("="*60)

# Step 1: Load the Dataset
print("\n📊 Step 1: Loading Dataset...")
try:
    # You'll need to download crop recommendation dataset from Kaggle
    # Place the CSV file in your project folder
    df = pd.read_csv('Crop_recommendation.csv')
    print("✅ Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
except FileNotFoundError:
    print("❌ Dataset not found! Please download 'Crop_recommendation.csv' from Kaggle")
    print("Link: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset")
    exit()

# Step 2: Explore the Dataset
print("\n🔍 Step 2: Exploring the Dataset...")
print("\nDataset Info:")
print(df.info())

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Statistics:")
print(df.describe())

print("\nCrops in our dataset:")
print(df['label'].value_counts())

# Step 3: Data Visualization
print("\n📈 Step 3: Creating Visualizations...")

# Set up the plotting style
plt.style.use('seaborn-v0_8')
fig = plt.figure(figsize=(15, 12))

# Plot 1: Distribution of crops
plt.subplot(2, 3, 1)
df['label'].value_counts().plot(kind='bar', color='skyblue')
plt.title('Distribution of Crops in Dataset')
plt.xlabel('Crops')
plt.ylabel('Count')
plt.xticks(rotation=45)

# Plot 2: Average NPK values by crop
plt.subplot(2, 3, 2)
crop_nutrients = df.groupby('label')[['N', 'P', 'K']].mean()
crop_nutrients.plot(kind='bar', ax=plt.gca())
plt.title('Average NPK Values by Crop')
plt.xlabel('Crops')
plt.ylabel('NPK Values')
plt.xticks(rotation=45)
plt.legend(['Nitrogen', 'Phosphorus', 'Potassium'])

# Plot 3: Temperature vs Humidity
plt.subplot(2, 3, 3)
plt.scatter(df['temperature'], df['humidity'], c=pd.factorize(df['label'])[0], alpha=0.6)
plt.title('Temperature vs Humidity')
plt.xlabel('Temperature (°C)')
plt.ylabel('Humidity (%)')

# Plot 4: pH distribution
plt.subplot(2, 3, 4)
plt.hist(df['ph'], bins=20, color='lightgreen', alpha=0.7)
plt.title('pH Distribution')
plt.xlabel('pH Value')
plt.ylabel('Frequency')

# Plot 5: Rainfall distribution
plt.subplot(2, 3, 5)
plt.hist(df['rainfall'], bins=20, color='lightcoral', alpha=0.7)
plt.title('Rainfall Distribution')
plt.xlabel('Rainfall (mm)')
plt.ylabel('Frequency')

# Plot 6: Correlation heatmap
plt.subplot(2, 3, 6)
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Feature Correlation Heatmap')

plt.tight_layout()
plt.savefig('cropsense_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Visualizations created and saved as 'cropsense_analysis.png'")

# Step 4: Data Preprocessing
print("\n🔧 Step 4: Preparing Data for Machine Learning...")

# Separate features (X) and target (y)
X = df.drop('label', axis=1)  # All columns except 'label'
y = df['label']  # Only the 'label' column

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

print("\nFeatures we're using:")
for i, feature in enumerate(X.columns, 1):
    print(f"{i}. {feature}")

# Step 5: Split the data
print("\n✂️ Step 5: Splitting Data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,  # 20% for testing
    random_state=42,  # For reproducible results
    stratify=y  # Ensure equal distribution of crops
)

print(f"Training data: {X_train.shape}")
print(f"Testing data: {X_test.shape}")

# Step 6: Train the Random Forest Model
print("\n🌳 Step 6: Training Random Forest Model...")

# Create and train the model
rf_model = RandomForestClassifier(
    n_estimators=100,  # Number of trees
    random_state=42,   # For reproducible results
    max_depth=10,      # Prevent overfitting
    min_samples_split=5
)

print("Training in progress...")
rf_model.fit(X_train, y_train)
print("✅ Model training completed!")

# Step 7: Make Predictions and Evaluate
print("\n🎯 Step 7: Evaluating Model Performance...")

# Predict on test data
y_pred = rf_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Detailed classification report
print("\nDetailed Performance Report:")
print(classification_report(y_test, y_pred))

# Step 8: Feature Importance Analysis
print("\n🔍 Step 8: Analyzing Feature Importance...")

# Get feature importances
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importance Ranking:")
for i, row in feature_importance.iterrows():
    print(f"{row['feature']:12} : {row['importance']:.4f}")

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.title('Feature Importance in Crop Recommendation')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# Step 9: Create Prediction Function
print("\n🤖 Step 9: Creating Crop Recommendation Function...")

def recommend_crop(N, P, K, temperature, humidity, ph, rainfall):
    """
    Recommend crop based on soil and environmental conditions
    
    Parameters:
    N, P, K: Soil nutrient levels
    temperature: Temperature in Celsius
    humidity: Humidity percentage
    ph: Soil pH level
    rainfall: Rainfall in mm
    """
    # Create input array
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    
    # Make prediction
    prediction = rf_model.predict(input_data)[0]
    
    # Get prediction probability
    probabilities = rf_model.predict_proba(input_data)[0]
    confidence = max(probabilities) * 100
    
    return prediction, confidence

# Step 10: Test the Recommendation System
print("\n🧪 Step 10: Testing Crop Recommendation...")

# Test with sample data
print("\nTesting with sample soil conditions:")
sample_conditions = {
    'N': 90, 'P': 42, 'K': 43, 
    'temperature': 20.87, 'humidity': 82.00, 
    'ph': 6.50, 'rainfall': 202.93
}

print("Input conditions:")
for key, value in sample_conditions.items():
    print(f"{key:12}: {value}")

recommended_crop, confidence = recommend_crop(**sample_conditions)
print(f"\n🌾 Recommended Crop: {recommended_crop}")
print(f"🎯 Confidence: {confidence:.2f}%")

# Interactive prediction function
def interactive_prediction():
    """Interactive function for users to input their own data"""
    print("\n" + "="*50)
    print("🌱 CropSense AI - Get Your Crop Recommendation")
    print("="*50)
    print("Please enter your soil and environmental conditions:")
    print("(If you're not sure about values, typical ranges are shown)")
    
    try:
        N = float(input("Nitrogen (N) - typically 0-140: "))
        P = float(input("Phosphorus (P) - typically 5-145: "))
        K = float(input("Potassium (K) - typically 5-205: "))
        temperature = float(input("Temperature (°C) - typically 8-45: "))
        humidity = float(input("Humidity (%) - typically 14-100: "))
        ph = float(input("pH level - typically 3.5-10: "))
        rainfall = float(input("Rainfall (mm) - typically 20-300: "))
        
        crop, confidence = recommend_crop(N, P, K, temperature, humidity, ph, rainfall)
        
        print("\n" + "="*50)
        print("🌾 CROP RECOMMENDATION RESULT")
        print("="*50)
        print(f"🎯 Recommended Crop: {crop.upper()}")
        print(f"📊 Confidence Level: {confidence:.1f}%")
        
        if confidence > 85:
            print("✅ EXCELLENT - Highly recommended for your conditions!")
        elif confidence > 70:
            print("✅ GOOD - Suitable crop for your soil conditions!")
        elif confidence > 50:
            print("⚠️ MODERATE - Consider soil testing for better accuracy")
        else:
            print("❌ LOW CONFIDENCE - Please verify your input values")
            
        print(f"\n💡 Why {crop}? Your soil conditions closely match successful {crop} farms in our database!")
            
    except ValueError:
        print("❌ Please enter valid numbers only!")

# Step 11: Model Summary
print("\n📋 Step 11: Model Summary")
print("="*50)
print(f"Algorithm Used: Random Forest")
print(f"Number of Trees: {rf_model.n_estimators}")
print(f"Features Used: {len(X.columns)}")
print(f"Crops Predicted: {len(rf_model.classes_)}")
print(f"Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Most Important Feature: {feature_importance.iloc[0]['feature']}")

print("\n🎉 CropSense AI Project Completed Successfully!")
print("="*60)

# Offer interactive prediction
user_choice = input("\nWould you like to try interactive prediction? (y/n): ")
if user_choice.lower() == 'y':
    interactive_prediction()

print("\n📁 Files created:")
print("- cropsense_analysis.png (Data visualizations)")
print("- feature_importance.png (Feature importance chart)")
print("\n💡 Your CropSense AI model is ready for deployment!")