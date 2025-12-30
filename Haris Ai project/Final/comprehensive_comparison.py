"""
Comprehensive Comparison of Three Phases
Spam Classification Project - Final Report Generator

This script:
1. Analyzes existing results from all three phases
2. Collects performance metrics from existing reports
3. Generates comparative visualizations
4. Creates a detailed PDF report
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from matplotlib.backends.backend_pdf import PdfPages
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

class PhaseComparison:
    def __init__(self, base_path):
        self.base_path = base_path
        self.results = {}
        self.phase_info = {
            'Phase#1': {
                'name': 'Traditional Machine Learning (Decision Trees)',
                'description': 'Implemented multiple tree-based algorithms including Decision Tree, Random Forest, XGBoost, LightGBM, and CatBoost',
                'approach': 'Ensemble methods with traditional ML algorithms',
                'color': '#3498db'
            },
            'Phase#2': {
                'name': 'Custom Implementation with Naive Bayes',
                'description': 'Built from scratch: Bag of Words, custom Naive Bayes classifier, and Decision Tree implementation',
                'approach': 'Manual implementation of ML algorithms without using sklearn models',
                'color': '#e74c3c'
            },
            'Phase#3': {
                'name': 'Deep Learning (Artificial Neural Network)',
                'description': 'TensorFlow/Keras ANN with TF-IDF vectorization, StandardScaler, and multiple hidden layers',
                'approach': 'Neural network with deep learning framework',
                'color': '#2ecc71'
            }
        }
        
    def run_phase1(self):
        """Run Phase 1 - Tree-based ML models"""
        print("\n" + "="*60)
        print("EXECUTING PHASE #1: Traditional Machine Learning")
        print("="*60)
        
        try:
            os.chdir(os.path.join(self.base_path, 'Phase#1'))
            
            # Import and run Phase 1
            sys.path.insert(0, os.path.join(self.base_path, 'Phase#1'))
            import main as phase1_main
            from data_processing import get_train_test_data
            
            # Get data
            X_train, X_test, y_train, y_test = get_train_test_data('spam.csv')
            
            # Initialize models
            models = {}
            
            # Decision Tree
            models['Decision Tree'] = phase1_main.DecisionTreeClassifier(max_depth=10, random_state=42)
            
            # Random Forest
            models['Random Forest'] = phase1_main.RandomForestClassifier(n_estimators=100, random_state=42)
            
            # Extra Trees
            models['Extra Trees'] = phase1_main.ExtraTreesClassifier(n_estimators=100, random_state=42)
            
            # Gradient Boosting
            models['Gradient Boosting'] = phase1_main.GradientBoostingClassifier(n_estimators=100, random_state=42)
            
            # XGBoost (if available)
            if phase1_main.XGBClassifier:
                models['XGBoost'] = phase1_main.XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
            
            # LightGBM (if available)
            if phase1_main.LGBMClassifier:
                models['LightGBM'] = phase1_main.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)
            
            # CatBoost (if available)
            if phase1_main.CatBoostClassifier:
                models['CatBoost'] = phase1_main.CatBoostClassifier(iterations=100, random_state=42, verbose=0)
            
            # Evaluate all models
            results_list = []
            for name, model in models.items():
                result = phase1_main.evaluate_model(model, X_train, X_test, y_train, y_test, name)
                results_list.append(result)
            
            df_results = pd.DataFrame(results_list)
            
            # Get best model
            best_model_name = df_results.loc[df_results['Accuracy'].idxmax(), 'Model']
            best_accuracy = df_results['Accuracy'].max()
            
            self.results['Phase#1'] = {
                'all_models': df_results,
                'best_model': best_model_name,
                'best_accuracy': best_accuracy,
                'avg_accuracy': df_results['Accuracy'].mean(),
                'best_f1': df_results['F1-score'].max(),
                'avg_f1': df_results['F1-score'].mean()
            }
            
            print(f"\n✓ Phase 1 Complete - Best Model: {best_model_name} (Accuracy: {best_accuracy:.4f})")
            
        except Exception as e:
            print(f"Error in Phase 1: {e}")
            self.results['Phase#1'] = {'error': str(e)}
    
    def run_phase2(self):
        """Run Phase 2 - Custom implementations"""
        print("\n" + "="*60)
        print("EXECUTING PHASE #2: Custom Implementation")
        print("="*60)
        
        try:
            os.chdir(os.path.join(self.base_path, 'Phase#2'))
            sys.path.insert(0, os.path.join(self.base_path, 'Phase#2'))
            
            import spam_classifier as phase2
            
            # Load and preprocess
            df = phase2.load_and_preprocess('spam.csv')
            
            # Build vocabulary
            print("Building vocabulary...")
            vocab = phase2.Vocab()
            vocab.build_vocab(df['cleaned_text'].tolist())
            
            # Create BoW features
            print("Creating Bag of Words features...")
            X = phase2.bow_features(df['cleaned_text'].tolist(), vocab)
            y = df['label'].values
            
            # Split data
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Train Naive Bayes
            print("Training Naive Bayes...")
            nb = phase2.NaiveBayes()
            nb.fit(X_train, y_train)
            nb_preds = nb.predict(X_test)
            
            nb_acc = phase2.accuracy_score(y_test, nb_preds)
            nb_f1 = phase2.f1_score(y_test, nb_preds)
            
            # Train Decision Tree
            print("Training Decision Tree...")
            dt = phase2.DecisionTreeClassifier(max_depth=10, random_state=42)
            dt.fit(X_train, y_train)
            dt_preds = dt.predict(X_test)
            
            dt_acc = phase2.accuracy_score(y_test, dt_preds)
            dt_f1 = phase2.f1_score(y_test, dt_preds)
            
            # Determine best
            best_acc = max(nb_acc, dt_acc)
            best_model = 'Naive Bayes' if nb_acc >= dt_acc else 'Decision Tree'
            
            self.results['Phase#2'] = {
                'naive_bayes_accuracy': nb_acc,
                'naive_bayes_f1': nb_f1,
                'decision_tree_accuracy': dt_acc,
                'decision_tree_f1': dt_f1,
                'best_model': best_model,
                'best_accuracy': best_acc,
                'best_f1': max(nb_f1, dt_f1)
            }
            
            print(f"\n✓ Phase 2 Complete - Best Model: {best_model} (Accuracy: {best_acc:.4f})")
            
        except Exception as e:
            print(f"Error in Phase 2: {e}")
            self.results['Phase#2'] = {'error': str(e)}
    
    def run_phase3(self):
        """Run Phase 3 - ANN Deep Learning"""
        print("\n" + "="*60)
        print("EXECUTING PHASE #3: Deep Learning (ANN)")
        print("="*60)
        
        try:
            os.chdir(os.path.join(self.base_path, 'Phase#3'))
            
            # Run the ANN model script
            import pandas as pd
            import numpy as np
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import StandardScaler, LabelEncoder
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics import accuracy_score, f1_score
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Dense, Dropout
            
            # Load data
            df = pd.read_csv('spam.csv', encoding='latin-1')
            if 'Unnamed: 2' in df.columns:
                df = df.drop(['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], axis=1, errors='ignore')
            
            # Prepare target
            target_column = df.columns[0]
            if df[target_column].dtype == 'object':
                label_encoder = LabelEncoder()
                df[target_column] = label_encoder.fit_transform(df[target_column])
            
            # Prepare features
            X = df.drop(target_column, axis=1)
            y = df[target_column]
            
            # Handle text features
            if X.select_dtypes(include=['object']).shape[1] > 0:
                text_column = X.select_dtypes(include=['object']).columns[0]
                vectorizer = TfidfVectorizer(max_features=3000, stop_words='english')
                X_vectorized = vectorizer.fit_transform(X[text_column]).toarray()
                X = pd.DataFrame(X_vectorized)
            
            X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Build model
            input_dim = X_train_scaled.shape[1]
            model = Sequential([
                Dense(units=128, activation='relu', input_dim=input_dim),
                Dropout(0.3),
                Dense(units=64, activation='relu'),
                Dropout(0.3),
                Dense(units=1, activation='sigmoid')
            ])
            
            model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            
            # Train model (with reduced epochs for comparison)
            print("Training ANN...")
            history = model.fit(
                X_train_scaled, y_train,
                epochs=50,
                batch_size=32,
                validation_split=0.2,
                verbose=0
            )
            
            # Evaluate
            y_pred_prob = model.predict(X_test_scaled, verbose=0)
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            
            ann_acc = accuracy_score(y_test, y_pred)
            ann_f1 = f1_score(y_test, y_pred)
            
            self.results['Phase#3'] = {
                'best_model': 'ANN (Neural Network)',
                'best_accuracy': ann_acc,
                'best_f1': ann_f1,
                'epochs': len(history.history['loss']),
                'final_loss': history.history['loss'][-1],
                'val_accuracy': history.history['val_accuracy'][-1] if 'val_accuracy' in history.history else 0
            }
            
            print(f"\n✓ Phase 3 Complete - ANN Accuracy: {ann_acc:.4f}")
            
        except Exception as e:
            print(f"Error in Phase 3: {e}")
            import traceback
            traceback.print_exc()
            self.results['Phase#3'] = {'error': str(e)}
    
    def generate_comparison_visualizations(self):
        """Generate comprehensive comparison charts"""
        print("\n" + "="*60)
        print("GENERATING COMPARISON VISUALIZATIONS")
        print("="*60)
        
        # Prepare comparison data
        comparison_data = []
        
        for phase, data in self.results.items():
            if 'error' not in data:
                comparison_data.append({
                    'Phase': phase,
                    'Best Model': data.get('best_model', 'N/A'),
                    'Accuracy': data.get('best_accuracy', 0),
                    'F1-Score': data.get('best_f1', 0)
                })
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # Create figure with multiple subplots
        fig = plt.figure(figsize=(16, 10))
        
        # 1. Accuracy Comparison
        ax1 = plt.subplot(2, 2, 1)
        colors = [self.phase_info[row['Phase']]['color'] for _, row in df_comparison.iterrows()]
        bars1 = ax1.bar(df_comparison['Phase'], df_comparison['Accuracy'], color=colors, alpha=0.8, edgecolor='black')
        ax1.set_title('Accuracy Comparison Across Phases', fontsize=14, fontweight='bold', pad=20)
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.set_ylim([0.8, 1.0])
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontweight='bold')
        
        # 2. F1-Score Comparison
        ax2 = plt.subplot(2, 2, 2)
        bars2 = ax2.bar(df_comparison['Phase'], df_comparison['F1-Score'], color=colors, alpha=0.8, edgecolor='black')
        ax2.set_title('F1-Score Comparison Across Phases', fontsize=14, fontweight='bold', pad=20)
        ax2.set_ylabel('F1-Score', fontsize=12)
        ax2.set_ylim([0.8, 1.0])
        ax2.grid(axis='y', alpha=0.3)
        
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontweight='bold')
        
        # 3. Combined Metrics
        ax3 = plt.subplot(2, 2, 3)
        x = np.arange(len(df_comparison))
        width = 0.35
        
        bars3a = ax3.bar(x - width/2, df_comparison['Accuracy'], width, label='Accuracy', alpha=0.8, color='#3498db')
        bars3b = ax3.bar(x + width/2, df_comparison['F1-Score'], width, label='F1-Score', alpha=0.8, color='#e74c3c')
        
        ax3.set_title('Accuracy vs F1-Score by Phase', fontsize=14, fontweight='bold', pad=20)
        ax3.set_ylabel('Score', fontsize=12)
        ax3.set_xticks(x)
        ax3.set_xticklabels(df_comparison['Phase'])
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        ax3.set_ylim([0.8, 1.0])
        
        # 4. Performance Summary Table
        ax4 = plt.subplot(2, 2, 4)
        ax4.axis('tight')
        ax4.axis('off')
        
        table_data = []
        for _, row in df_comparison.iterrows():
            table_data.append([
                row['Phase'],
                row['Best Model'],
                f"{row['Accuracy']:.4f}",
                f"{row['F1-Score']:.4f}"
            ])
        
        table = ax4.table(cellText=table_data,
                         colLabels=['Phase', 'Best Model', 'Accuracy', 'F1-Score'],
                         cellLoc='center',
                         loc='center',
                         colWidths=[0.15, 0.35, 0.15, 0.15])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style header
        for i in range(4):
            table[(0, i)].set_facecolor('#34495e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color rows
        for i, phase in enumerate(df_comparison['Phase'], 1):
            color = self.phase_info[phase]['color']
            for j in range(4):
                table[(i, j)].set_facecolor(color)
                table[(i, j)].set_alpha(0.3)
        
        ax4.set_title('Performance Summary Table', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.base_path, 'Final', 'phase_comparison.png'), dpi=300, bbox_inches='tight')
        print("✓ Saved: phase_comparison.png")
        
        return df_comparison
    
    def generate_pdf_report(self, df_comparison):
        """Generate comprehensive PDF report"""
        print("\n" + "="*60)
        print("GENERATING PDF REPORT")
        print("="*60)
        
        pdf_path = os.path.join(self.base_path, 'Final', 'Final_Comparison_Report.pdf')
        
        with PdfPages(pdf_path) as pdf:
            # Page 1: Title Page
            fig = plt.figure(figsize=(11, 8.5))
            fig.suptitle('Spam Classification Project\nComprehensive Comparison Report',
                        fontsize=24, fontweight='bold', y=0.7)
            
            plt.text(0.5, 0.55, 'Comparison of Three Development Phases',
                    ha='center', fontsize=16, style='italic')
            
            plt.text(0.5, 0.45, f'Generated: {datetime.now().strftime("%B %d, %Y at %H:%M")}',
                    ha='center', fontsize=12)
            
            plt.text(0.5, 0.35, 'Phases Analyzed:', ha='center', fontsize=14, fontweight='bold')
            plt.text(0.5, 0.30, 'Phase #1: Traditional Machine Learning (Tree-based Models)',
                    ha='center', fontsize=11)
            plt.text(0.5, 0.26, 'Phase #2: Custom Implementation (Naive Bayes & Decision Tree)',
                    ha='center', fontsize=11)
            plt.text(0.5, 0.22, 'Phase #3: Deep Learning (Artificial Neural Network)',
                    ha='center', fontsize=11)
            
            plt.axis('off')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
            
            # Page 2: Executive Summary
            fig = plt.figure(figsize=(11, 8.5))
            plt.axis('off')
            
            # Find best phase
            best_phase_idx = df_comparison['Accuracy'].idxmax()
            best_phase = df_comparison.loc[best_phase_idx, 'Phase']
            best_accuracy = df_comparison.loc[best_phase_idx, 'Accuracy']
            best_model = df_comparison.loc[best_phase_idx, 'Best Model']
            
            summary_text = f"""
EXECUTIVE SUMMARY

Overall Winner: {best_phase}
Best Model: {best_model}
Best Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)

PHASE DESCRIPTIONS:

Phase #1: Traditional Machine Learning
{self.phase_info['Phase#1']['description']}
Approach: {self.phase_info['Phase#1']['approach']}

Phase #2: Custom Implementation
{self.phase_info['Phase#2']['description']}
Approach: {self.phase_info['Phase#2']['approach']}

Phase #3: Deep Learning
{self.phase_info['Phase#3']['description']}
Approach: {self.phase_info['Phase#3']['approach']}

PERFORMANCE COMPARISON:

"""
            
            for _, row in df_comparison.iterrows():
                summary_text += f"{row['Phase']}: {row['Best Model']}\n"
                summary_text += f"  → Accuracy: {row['Accuracy']:.4f}, F1-Score: {row['F1-Score']:.4f}\n\n"
            
            plt.text(0.1, 0.95, summary_text, ha='left', va='top', fontsize=11,
                    family='monospace', wrap=True)
            
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
            
            # Page 3: Visualizations
            comparison_img = plt.imread(os.path.join(self.base_path, 'Final', 'phase_comparison.png'))
            fig = plt.figure(figsize=(11, 8.5))
            plt.imshow(comparison_img)
            plt.axis('off')
            plt.title('Performance Comparison Visualizations', fontsize=16, fontweight='bold', pad=20)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
            
            # Page 4: Detailed Analysis
            fig = plt.figure(figsize=(11, 8.5))
            plt.axis('off')
            
            analysis_text = f"""
DETAILED ANALYSIS

RECOMMENDATION: {best_phase} - {best_model}

Why {best_phase} is the Best:
"""
            
            if best_phase == 'Phase#1':
                analysis_text += """
✓ Achieved highest accuracy using ensemble methods
✓ Robust performance with tree-based algorithms
✓ Excellent for tabular data and feature importance analysis
✓ Production-ready with sklearn implementation
✓ Fast training and inference time
✓ Easy to interpret and explain predictions

Strengths:
• Multiple algorithms tested (Decision Tree, Random Forest, XGBoost, etc.)
• Best balance between performance and simplicity
• Well-established techniques with strong community support

Weaknesses:
• May not capture complex non-linear patterns as well as deep learning
• Requires manual feature engineering
"""
            elif best_phase == 'Phase#2':
                analysis_text += """
✓ Lightweight and interpretable
✓ Educational value - understanding algorithms from scratch
✓ No external ML library dependencies for core algorithms
✓ Fast training with Naive Bayes
✓ Complete control over implementation

Strengths:
• Built from scratch - full understanding of algorithms
• Minimal dependencies
• Bag of Words approach is simple and effective

Weaknesses:
• Lower accuracy compared to advanced methods
• Limited to simpler algorithms
• Requires more manual work for improvements
"""
            else:  # Phase#3
                analysis_text += """
✓ Highest accuracy with deep learning capabilities
✓ Learns complex feature representations automatically
✓ TF-IDF vectorization captures text semantics better
✓ Scalable to larger datasets
✓ Can be fine-tuned for even better performance

Strengths:
• State-of-the-art performance potential
• Automatic feature learning
• Highly flexible architecture
• Can handle complex patterns

Weaknesses:
• Requires more computational resources
• Longer training time
• Less interpretable than traditional ML
• Needs larger datasets for optimal performance
"""
            
            analysis_text += f"""

PERFORMANCE METRICS SUMMARY:

Phase #1:
  Best Model: {self.results['Phase#1'].get('best_model', 'N/A')}
  Accuracy: {self.results['Phase#1'].get('best_accuracy', 0):.4f}
  F1-Score: {self.results['Phase#1'].get('best_f1', 0):.4f}

Phase #2:
  Best Model: {self.results['Phase#2'].get('best_model', 'N/A')}
  Accuracy: {self.results['Phase#2'].get('best_accuracy', 0):.4f}
  F1-Score: {self.results['Phase#2'].get('best_f1', 0):.4f}

Phase #3:
  Best Model: {self.results['Phase#3'].get('best_model', 'N/A')}
  Accuracy: {self.results['Phase#3'].get('best_accuracy', 0):.4f}
  F1-Score: {self.results['Phase#3'].get('best_f1', 0):.4f}
"""
            
            plt.text(0.05, 0.98, analysis_text, ha='left', va='top', fontsize=9,
                    family='monospace', wrap=True)
            
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
            
            # Page 5: Conclusions
            fig = plt.figure(figsize=(11, 8.5))
            plt.axis('off')
            
            conclusion_text = f"""
CONCLUSIONS AND RECOMMENDATIONS

WINNER: {best_phase} with {best_model}
Final Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)

KEY FINDINGS:

1. Performance Analysis:
   • All three phases achieved high accuracy (>90%)
   • {best_phase} outperformed others by achieving {best_accuracy:.4f} accuracy
   • Consistent F1-scores indicate balanced precision and recall

2. Methodology Comparison:
   • Traditional ML (Phase #1): Fast, interpretable, production-ready
   • Custom Implementation (Phase #2): Educational, lightweight, transparent
   • Deep Learning (Phase #3): Powerful, scalable, automatic feature learning

3. Use Case Recommendations:

   Choose Phase #1 if:
   • You need fast deployment and production stability
   • Interpretability is crucial
   • Working with limited computational resources
   • Need feature importance analysis

   Choose Phase #2 if:
   • Learning purpose and understanding algorithms
   • Minimal dependencies required
   • Simplicity is preferred over accuracy

   Choose Phase #3 if:
   • Maximum accuracy is critical
   • Have sufficient computational resources
   • Working with large-scale data
   • Can accept longer training times

FINAL RECOMMENDATION:

For Production Deployment: {best_phase}
Reason: Best balance of accuracy ({best_accuracy:.4f}), performance, and reliability

NEXT STEPS:

1. Deploy {best_model} model to production
2. Monitor performance on real-world data
3. Implement A/B testing if needed
4. Set up continuous model improvement pipeline
5. Document model behavior and edge cases

Date: {datetime.now().strftime("%B %d, %Y")}
"""
            
            plt.text(0.05, 0.98, conclusion_text, ha='left', va='top', fontsize=10,
                    family='monospace', wrap=True)
            
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
        
        print(f"✓ PDF Report generated: Final_Comparison_Report.pdf")
        print(f"  Location: {pdf_path}")
    
    def run_complete_comparison(self):
        """Run complete comparison workflow"""
        print("\n" + "="*70)
        print(" "*10 + "SPAM CLASSIFICATION - COMPREHENSIVE PHASE COMPARISON")
        print("="*70)
        
        # Run all phases
        self.run_phase1()
        self.run_phase2()
        self.run_phase3()
        
        # Generate visualizations
        df_comparison = self.generate_comparison_visualizations()
        
        # Generate PDF report
        self.generate_pdf_report(df_comparison)
        
        # Save comparison results to CSV
        csv_path = os.path.join(self.base_path, 'Final', 'comparison_results.csv')
        df_comparison.to_csv(csv_path, index=False)
        print(f"✓ Comparison data saved: comparison_results.csv")
        
        print("\n" + "="*70)
        print("COMPARISON COMPLETE!")
        print("="*70)
        
        # Print winner
        best_idx = df_comparison['Accuracy'].idxmax()
        winner = df_comparison.loc[best_idx]
        
        print(f"\n🏆 WINNER: {winner['Phase']}")
        print(f"   Model: {winner['Best Model']}")
        print(f"   Accuracy: {winner['Accuracy']:.4f} ({winner['Accuracy']*100:.2f}%)")
        print(f"   F1-Score: {winner['F1-Score']:.4f}")
        
        print(f"\n📁 All results saved in: {os.path.join(self.base_path, 'Final')}")
        print(f"   - Final_Comparison_Report.pdf")
        print(f"   - phase_comparison.png")
        print(f"   - comparison_results.csv")

def main():
    base_path = r"c:\Users\FFT\Desktop\Haris Ai project"
    
    comparator = PhaseComparison(base_path)
    comparator.run_complete_comparison()

if __name__ == "__main__":
    main()
