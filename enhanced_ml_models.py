import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import warnings
import logging

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedStockMLModels:
    """Enhanced ML models for stock prediction with sentiment integration"""
    
    def __init__(self):
        self.models = {}
        self.trained_models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_importance = {}
        
    def initialize_models(self, n_classes=2):
        """Initialize state-of-the-art ML models"""
        xgb_params = dict(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        if n_classes > 2:
            xgb_params['num_class'] = n_classes
        self.models = {
            'XGBoost': xgb.XGBClassifier(**xgb_params),
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42
            ),
            'Neural Network': MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                alpha=0.001,
                batch_size='auto',
                learning_rate='adaptive',
                max_iter=300,
                random_state=42,
                early_stopping=True
            ),
            'SVM': SVC(
                C=1.0,
                kernel='rbf',
                gamma='scale',
                probability=True,
                random_state=42
            ),
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=42,
                n_jobs=-1
            )
        }
        logger.info(f"Initialized {len(self.models)} enhanced ML models")
    
    def train_enhanced_models(self, X, y, target_name):
        """Train enhanced models with proper time series validation and robust data checks"""
        n_classes = len(np.unique(y))
        if not self.models:
            self.initialize_models(n_classes=n_classes)
        # Remove any non-numeric features
        X = X.select_dtypes(include=[np.number])
        # Remove missing values
        mask = y.notnull()
        X = X[mask]
        y = y[mask]
        # Check for empty data
        if X.empty or y.empty:
            logger.error(f"Training data for {target_name} is empty after cleaning! X shape={X.shape}, y shape={y.shape}")
            return {}
        # Check for all NaN or single class
        if len(np.unique(y)) < 2:
            logger.error(f"Target {target_name} has less than 2 classes after cleaning! Classes: {np.unique(y)}")
            return {}
        # Check for NaNs in features
        if X.isnull().any().any():
            logger.error(f"Training features for {target_name} contain NaNs after cleaning!")
            return {}
        # Prepare label encoder if needed
        if target_name not in self.label_encoders:
            self.label_encoders[target_name] = LabelEncoder()
        # Encode labels (always do this)
        if y.dtype == 'object' or not pd.api.types.is_numeric_dtype(y):
            y_encoded = self.label_encoders[target_name].fit_transform(y.astype(str))
        else:
            y_encoded = y.values
        # Scale features
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        self.scalers[target_name] = scaler
        # Time series cross-validation
        n_samples = len(X)
        n_splits = min(5, max(2, n_samples // 50))
        tscv = TimeSeriesSplit(n_splits=n_splits)
        results = {}
        logger.info(f"🚀 Training models for {target_name} target... X shape={X.shape}, y shape={y.shape}, classes={np.unique(y)}")
        for model_name, model in self.models.items():
            logger.info(f"Training {model_name}...")
            try:
                # Use scaled features for models that need it
                if model_name in ['Neural Network', 'SVM', 'Logistic Regression']:
                    X_train = X_scaled
                else:
                    X_train = X
                # Cross-validation with time series splits
                cv_scores = cross_val_score(
                    model, X_train, y_encoded, 
                    cv=tscv, 
                    scoring='accuracy',
                    n_jobs=1
                )
                logger.info(f"{model_name} CV scores: {cv_scores}")
                # If all scores are nan, skip this model
                if np.isnan(cv_scores).all():
                    logger.error(f"All CV scores are nan for {model_name} on {target_name}. Skipping.")
                    continue
                # Train final model
                model.fit(X_train, y_encoded)
                results[model_name] = {
                    'model': model,
                    'cv_scores': cv_scores,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'accuracy': cv_scores.mean()
                }
                # Feature importance
                if hasattr(model, 'feature_importances_'):
                    self.feature_importance[f"{target_name}_{model_name}"] = dict(
                        zip(X.columns, model.feature_importances_)
                    )
                logger.info(f"✅ {model_name}: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
            except Exception as e:
                logger.error(f"❌ {model_name} training failed: {e}")
                continue
        # Create ensemble
        if len(results) >= 2:
            ensemble_model = self._create_ensemble_model(X, y_encoded, results, target_name)
            if ensemble_model:
                results['Ensemble'] = ensemble_model
                self.trained_models[target_name] = results
        return results

    def _create_ensemble_model(self, X, y, models_results, target_name):
        """Create ensemble model from trained models"""
        top_models = sorted(
            models_results.items(), 
            key=lambda x: x[1]['cv_mean'], 
            reverse=True
        )[:3]
        try:
            ensemble_estimators = [(name, data['model']) for name, data in top_models]
            ensemble = VotingClassifier(
                estimators=ensemble_estimators,
                voting='soft'
            )
            scaler = self.scalers.get(target_name)
            if scaler:
                X_scaled = pd.DataFrame(
                    scaler.transform(X),
                    columns=X.columns,
                    index=X.index
                )
                ensemble.fit(X_scaled, y)
            else:
                ensemble.fit(X, y)
            ensemble_accuracy = np.mean([data['cv_mean'] for _, data in top_models])
            logger.info(f"🎯 Created ensemble for {target_name} using: {[name for name, _ in top_models]}")
            return {
                'model': ensemble,
                'cv_mean': ensemble_accuracy,
                'accuracy': ensemble_accuracy,
                'component_models': [name for name, _ in top_models]
            }
        except Exception as e:
            logger.error(f"❌ Ensemble creation failed: {e}")
            return None

    def generate_comprehensive_predictions(self, X_latest, symbol, model_results):
        """Generate comprehensive predictions for a stock with sentiment integration"""
        predictions = {'symbol': symbol}
        try:
            for target_name, models in model_results.items():
                if not models:
                    continue
                if 'Ensemble' in models:
                    best_model_name = 'Ensemble'
                    best_model_data = models['Ensemble']
                else:
                    best_model_name = max(models.keys(), key=lambda k: models[k].get('accuracy', 0))
                    best_model_data = models[best_model_name]
                best_model = best_model_data['model']
                scaler = self.scalers.get(target_name)
                # Ensure columns match
                train_cols = scaler.feature_names_in_ if scaler else X_latest.columns
                X_pred = X_latest.copy()
                X_pred = X_pred.reindex(columns=train_cols, fill_value=0)
                if scaler and best_model_name in ['Neural Network', 'SVM', 'Logistic Regression', 'Ensemble']:
                    X_pred = scaler.transform(X_pred)
                else:
                    X_pred = X_pred.values
                # Make prediction
                pred_class = int(best_model.predict(X_pred)[0])
                if hasattr(best_model, 'predict_proba'):
                    pred_proba = best_model.predict_proba(X_pred)[0]
                    confidence = pred_proba.max() * 100
                else:
                    confidence = 70
                if target_name == 'recommendation':
                    rec_labels = ['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy']
                    if 0 <= pred_class < len(rec_labels):
                        predictions['recommendation'] = rec_labels[pred_class]
                    else:
                        predictions['recommendation'] = 'Hold'
                    predictions['confidence'] = confidence
                elif target_name == 'direction':
                    predictions['direction'] = 'Up' if pred_class == 1 else 'Down'
                    predictions['direction_confidence'] = confidence
                elif target_name == 'return':
                    return_map = {0: -7.5, 1: -3.5, 2: 0, 3: 3.5, 4: 7.5}
                    expected_return = return_map.get(pred_class, 0)
                    predictions['expected_return'] = expected_return
            # Calculate predicted price
            current_price = X_latest.get('current_price', pd.Series([0])).iloc[0]
            expected_return = predictions.get('expected_return', 0)
            predictions['current_price'] = current_price
            predictions['predicted_price'] = current_price * (1 + expected_return / 100)
            confidences = [
                predictions.get('confidence', 50),
                predictions.get('direction_confidence', 50)
            ]
            predictions['confidence'] = np.mean([c for c in confidences if c > 0])
            if 'sentiment_score' in X_latest.columns:
                sentiment_score = X_latest['sentiment_score'].iloc[0]
                predictions['sentiment_influence'] = abs(sentiment_score) > 0.1
        except Exception as e:
            logger.error(f"❌ Prediction failed for {symbol}: {e}")
            predictions.update({
                'current_price': X_latest.get('current_price', pd.Series([0])).iloc[0],
                'predicted_price': X_latest.get('current_price', pd.Series([0])).iloc[0],
                'expected_return': 0,
                'recommendation': 'Hold',
                'direction': 'Hold',
                'confidence': 50
            })
        return predictions

    def get_feature_importance_analysis(self):
        """Get feature importance analysis across all models"""
        if not self.feature_importance:
            return []
        feature_scores = {}
        for model_key, importances in self.feature_importance.items():
            for feature_name, importance in importances.items():
                if feature_name not in feature_scores:
                    feature_scores[feature_name] = []
                feature_scores[feature_name].append(importance)
        feature_importance_list = []
        for feature_name, scores in feature_scores.items():
            mean_importance = np.mean(scores)
            feature_importance_list.append((feature_name, mean_importance))
        feature_importance_list.sort(key=lambda x: x[1], reverse=True)
        return feature_importance_list

    def get_sentiment_feature_importance(self):
        """Get importance of sentiment-related features"""
        all_importance = self.get_feature_importance_analysis()
        sentiment_features = []
        for feature_name, importance in all_importance:
            if 'sentiment' in feature_name.lower():
                sentiment_features.append((feature_name, importance))
        return sentiment_features

    def evaluate_model_performance(self, X_test, y_test, target_name):
        """Evaluate trained model performance"""
        if target_name not in self.trained_models:
            logger.error(f"No trained models found for {target_name}")
            return {}
        models = self.trained_models[target_name]
        results = {}
        scaler = self.scalers.get(target_name)
        label_encoder = self.label_encoders.get(target_name)
        if label_encoder:
            y_test_encoded = label_encoder.transform(y_test.astype(str))
        else:
            y_test_encoded = y_test.values
        for model_name, model_data in models.items():
            try:
                model = model_data['model']
                if scaler and model_name in ['Neural Network', 'SVM', 'Logistic Regression', 'Ensemble']:
                    X_test_prepared = scaler.transform(X_test)
                else:
                    X_test_prepared = X_test.values
                y_pred = model.predict(X_test_prepared)
                accuracy = accuracy_score(y_test_encoded, y_pred)
                results[model_name] = {
                    'accuracy': accuracy,
                    'predictions': y_pred
                }
            except Exception as e:
                logger.error(f"Evaluation failed for {model_name}: {e}")
        return results
