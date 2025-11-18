# Credit Card Fraud Detection System
# Complete implementation with data preprocessing, feature engineering, 
# model training, evaluation, and deployment-ready code

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_auc_score, roc_curve, precision_recall_curve,
                             f1_score, precision_score, recall_score)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')

class FraudDetectionPipeline:
    """
    Complete fraud detection pipeline with preprocessing, feature engineering,
    model training, and evaluation capabilities.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.feature_names = []
        
    def load_data(self, filepath):
        """Load transaction data from CSV file"""
        print("📂 Loading data...")
        self.data = pd.read_csv(filepath)
        print(f"✓ Loaded {len(self.data)} transactions")
        print(f"✓ Fraud cases: {self.data['Class'].sum()} ({self.data['Class'].mean()*100:.2f}%)")
        return self.data
    
    def explore_data(self):
        """Basic exploratory data analysis"""
        print("\n📊 Data Overview:")
        print(self.data.info())
        print("\n" + "="*50)
        print("Statistical Summary:")
        print(self.data.describe())
        
        missing = self.data.isnull().sum()
        if missing.any():
            print(f"\n⚠️ Missing values found:\n{missing[missing > 0]}")
        else:
            print("\n✓ No missing values")
            
    def create_features(self, df):
        """Advanced feature engineering to improve fraud detection"""
        print("\n🔧 Creating advanced features...")
        df = df.copy()
        
        if 'Time' in df.columns:
            df['Hour'] = (df['Time'] / 3600) % 24
            df['Day'] = (df['Time'] / 86400).astype(int)
            df['TransactionVelocity'] = df.groupby('Day')['Time'].transform('count')
        
        if 'Amount' in df.columns:
            df['LogAmount'] = np.log1p(df['Amount'])
            df['AmountDeviation'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()
            df['AmountBin'] = pd.cut(df['Amount'], bins=[0, 50, 200, 500, float('inf')],
                                     labels=['tiny', 'small', 'medium', 'large'])
            df['AmountBin'] = df['AmountBin'].cat.codes
        
        v_cols = [col for col in df.columns if col.startswith('V')]
        if len(v_cols) > 0:
            df['V_sum'] = df[v_cols].abs().sum(axis=1)
            df['V_std'] = df[v_cols].std(axis=1)
            df['V_max'] = df[v_cols].abs().max(axis=1)
        
        print(f"✓ Created {len(df.columns) - len(self.data.columns)} new features")
        return df
    
    def preprocess_data(self, apply_smote=True):
        """Complete preprocessing pipeline"""
        print("\n🔄 Preprocessing data...")
        
        self.data = self.create_features(self.data)
        
        X = self.data.drop(['Class'], axis=1, errors='ignore')
        y = self.data['Class'] if 'Class' in self.data.columns else None
        
        X = X.select_dtypes(include=[np.number])
        self.feature_names = X.columns.tolist()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        if apply_smote:
            print("⚖️ Balancing classes with SMOTE...")
            smote = SMOTE(random_state=42)
            X_train_scaled, y_train = smote.fit_resample(X_train_scaled, y_train)
            print(f"✓ After SMOTE - Fraud cases: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
        
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train
        self.y_test = y_test
        
        print("✓ Preprocessing complete")
        
    def train_models(self):
        """Train multiple models and compare performance"""
        print("\n🤖 Training models...")
        
        models_to_train = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        results = {}
        
        for name, model in models_to_train.items():
            print(f"\n  Training {name}...")
            model.fit(self.X_train, self.y_train)
            
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            results[name] = {
                'model': model,
                'accuracy': model.score(self.X_test, self.y_test),
                'precision': precision_score(self.y_test, y_pred),
                'recall': recall_score(self.y_test, y_pred),
                'f1': f1_score(self.y_test, y_pred),
                'roc_auc': roc_auc_score(self.y_test, y_pred_proba),
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"    ✓ ROC-AUC: {results[name]['roc_auc']:.4f}")
            print(f"    ✓ F1-Score: {results[name]['f1']:.4f}")
        
        self.models = results
        
        best_model_name = max(results, key=lambda x: results[x]['roc_auc'])
        self.best_model = results[best_model_name]['model']
        self.best_model_name = best_model_name
        
        print(f"\n🏆 Best Model: {best_model_name}")
        
    def visualize_results(self):
        """Create comprehensive visualizations"""
        print("\n📈 Creating visualizations...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Credit Card Fraud Detection - Model Analysis', fontsize=16, fontweight='bold')
        
        # Model Comparison
        ax = axes[0, 0]
        metrics_df = pd.DataFrame({
            name: [results['precision'], results['recall'], 
                   results['f1'], results['roc_auc']]
            for name, results in self.models.items()
        }, index=['Precision', 'Recall', 'F1-Score', 'ROC-AUC'])
        
        metrics_df.T.plot(kind='bar', ax=ax, rot=45)
        ax.set_title('Model Performance Comparison')
        ax.set_ylabel('Score')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        # Confusion Matrix
        ax = axes[0, 1]
        best_results = self.models[self.best_model_name]
        cm = confusion_matrix(self.y_test, best_results['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'Confusion Matrix - {self.best_model_name}')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
        # ROC Curves
        ax = axes[0, 2]
        for name, results in self.models.items():
            fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
            ax.plot(fpr, tpr, label=f"{name} (AUC={results['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], 'k--', label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Precision-Recall Curve
        ax = axes[1, 0]
        precision, recall, _ = precision_recall_curve(
            self.y_test, best_results['probabilities']
        )
        ax.plot(recall, precision, marker='.')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'Precision-Recall Curve - {self.best_model_name}')
        ax.grid(True, alpha=0.3)
        
        # Feature Importance
        ax = axes[1, 1]
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            indices = np.argsort(importances)[-15:]
            
            feature_names = np.array(self.feature_names)[indices]
            ax.barh(range(len(indices)), importances[indices])
            ax.set_yticks(range(len(indices)))
            ax.set_yticklabels(feature_names, fontsize=8)
            ax.set_xlabel('Importance')
            ax.set_title('Top 15 Feature Importances')
        else:
            ax.text(0.5, 0.5, 'Feature importance\nnot available\nfor this model', 
                   ha='center', va='center', fontsize=12)
            ax.axis('off')
        
        # Fraud Amount Distribution
        ax = axes[1, 2]
        fraud_data = self.data[self.data['Class'] == 1]['Amount']
        legit_data = self.data[self.data['Class'] == 0]['Amount']
        
        ax.hist(legit_data, bins=50, alpha=0.5, label='Legitimate', color='green')
        ax.hist(fraud_data, bins=50, alpha=0.5, label='Fraud', color='red')
        ax.set_xlabel('Transaction Amount')
        ax.set_ylabel('Frequency')
        ax.set_title('Transaction Amount Distribution')
        ax.legend()
        ax.set_xlim([0, fraud_data.quantile(0.99)])
        
        plt.tight_layout()
        plt.savefig('fraud_detection_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ Visualization saved as 'fraud_detection_analysis.png'")
        plt.show()
        
    def print_detailed_report(self):
        """Print comprehensive classification report"""
        print("\n" + "="*70)
        print("📊 DETAILED PERFORMANCE REPORT")
        print("="*70)
        
        best_results = self.models[self.best_model_name]
        
        print(f"\nBest Model: {self.best_model_name}")
        print(f"ROC-AUC Score: {best_results['roc_auc']:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(self.y_test, best_results['predictions'], 
                                   target_names=['Legitimate', 'Fraud']))
        
    def save_model(self, filename='fraud_detection_model.pkl'):
        """Save the trained model and scaler"""
        model_data = {
            'model': self.best_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_name': self.best_model_name
        }
        joblib.dump(model_data, filename)
        print(f"\n💾 Model saved as '{filename}'")

# Usage Example
if __name__ == "__main__":
    print("="*70)
    print("🔒 CREDIT CARD FRAUD DETECTION SYSTEM")
    print("="*70)
    
    pipeline = FraudDetectionPipeline()
    
    # Load your data
    pipeline.load_data('data/creditcard.csv')
    pipeline.explore_data()
    pipeline.preprocess_data(apply_smote=True)
    pipeline.train_models()
    pipeline.visualize_results()
    pipeline.print_detailed_report()
    pipeline.save_model()