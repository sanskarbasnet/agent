import pandas as pd
import json
import os
import math
from typing import Optional, Dict, Any, List, Callable, TypedDict
import hashlib
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.io import arff
import re
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import ParameterGrid
import time
import matplotlib.pyplot as plt
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig
import numpy as np
import boto3
from botocore.exceptions import ClientError

# Load environment variables from .env file
load_dotenv()

class DetectionAgent:
    def __init__(self, model="anthropic.claude-3-sonnet-20240229-v1:0", heuristic_model=None, region="eu-west-2"):
        try:
            base_path = os.path.dirname(__file__)
        except NameError:
            base_path = os.getcwd()
            
        self.hyperparam_memory_path = os.path.join(base_path, "memory", "hyperparam_memory.json")
        
        # AWS Bedrock setup
        self.region = region
        self.model = model
        self.heuristic_model = heuristic_model or model
        
        # Initialize Bedrock client
        try:
            self.bedrock_client = boto3.client(
                service_name='bedrock-runtime',
                region_name=self.region,
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
            )
            print(f"[detection_agent] AWS Bedrock client initialized with model: {self.model}")
        except Exception as e:
            print(f"[detection_agent] Error initializing Bedrock client: {e}")
            raise
        
        # Load memory (same as before)
        self.hyperparam_memory = self._load_memory(self.hyperparam_memory_path)

    def _call_bedrock_model(self, prompt, system_message=None, max_tokens=4000, temperature=0):
        """
        Helper method to call AWS Bedrock Claude 3 Sonnet with consistent interface
        """
        try:
            # Claude 3 Sonnet format
            messages = []
            messages.append({
                "role": "user",
                "content": prompt
            })
            
            body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": messages
            }
            
            if system_message:
                body["system"] = system_message
            
            # Make the API call
            response = self.bedrock_client.invoke_model(
                modelId=self.model,
                body=json.dumps(body),
                contentType='application/json',
                accept='application/json'
            )
            
            # Parse the response
            response_body = json.loads(response['body'].read())
            
            # Extract text from Claude response
            return response_body['content'][0]['text']
                
        except ClientError as e:
            print(f"[BEDROCK:ERROR] AWS Bedrock API error: {e}")
            raise
        except Exception as e:
            print(f"[BEDROCK:ERROR] Unexpected error calling Bedrock: {e}")
            raise

    def _count_tokens(self, text: str) -> int:
        return len(text) // 4
    
    def _load_memory(self, path: str) -> dict:
        if os.path.exists(path):
            with open(path, 'r') as f:
                return json.load(f)
        return {}

    def _save_memory(self, memory: dict, memory_type: str):
        if memory_type == "hyperparam":
            self.hyperparam_memory = memory
            path = self.hyperparam_memory_path
        else:
            raise ValueError("Invalid memory type.")

        with open(path, 'w') as f:
            json.dump(memory, f, indent=2)

    def llm_validate_predictions(self, df: pd.DataFrame, batch_size=10, max_retries=3, retry_delay=2) -> pd.DataFrame:
        validated_flags = []

        for i in range(0, len(df), batch_size):
            batch = df.iloc[i:i+batch_size].copy()
            batch = batch.drop(columns=[col for col in batch.columns if col.startswith("llm_")], errors="ignore")
            columns = batch.columns.tolist()
            csv_text = batch.to_csv(index=False, header=True)

            prompt = (
                "You are a log analysis expert. Below is a CSV with columns: "
                + ", ".join(columns)
                + ".\n"
                "Each line represents a single log entry. Your task is to detect any indication of an error, fault, or abnormal event "
                "that a human operator would flag (e.g., exceptions, failed operations, warnings, stack traces, unusual codes). "
                "Do not rely on column names alone—interpret the content as a normal sysadmin would.\n"
                f"Return EXACTLY {len(batch)} tokens separated by commas, each either "0" (this entry indicates an error/abnormality) "
                "or "1" (this entry appears normal). No JSON, no list brackets, no extra text.\n\n"
                f"{csv_text}"
            )

            tokens = self._count_tokens(prompt)

            for attempt in range(max_retries):
                try:
                    res = self._call_bedrock_model(
                        prompt=prompt,
                        max_tokens=1000,
                        temperature=0
                    )

                    bits = [int(x.strip()) for x in res.split(",") if x.strip() in {"0", "1"}]

                    if len(bits) != len(batch):
                        raise ValueError(f"Expected {len(batch)} bits, got {len(bits)}")

                    validated_flags.extend(bits)
                    break  # Success, exit retry loop

                except Exception as e:
                    print(f"[validate_rows_with_llm] Error (attempt {attempt+1}/{max_retries}): {e}")
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                    else:
                        validated_flags.extend([-1] * len(batch))

        print(f"[detection_agent] LLM validation completed for {len(validated_flags)} rows")
        df["llm_validated"] = validated_flags
        return df

    def tune_isolation_forest_by_llm(self, df, schema_id, llm_pred_col="llm_validated"):
        param_grid = {
            "contamination": [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
            "n_estimators": [10, 25, 50, 100, 200, 500],
            "max_samples": ["auto", 0.5, 0.75, 1.0],
            "max_features": [0.5, 0.75, 1.0],
            "random_state": [42]
        }
        best_agreement = -1
        best_params = None

        # Drop LLM column for features
        X = df.drop(columns=[llm_pred_col])
        # Encode categorical columns
        cat_cols = X.select_dtypes(include=["object", "category"]).columns
        num_cols = X.select_dtypes(include=["number"]).columns
        X_encoded = pd.get_dummies(X[cat_cols])
        X_final = pd.concat([X[num_cols], X_encoded], axis=1)

        y_llm = df[llm_pred_col]

        for params in ParameterGrid(param_grid):
            try:
                model = IsolationForest(**params)
                model.fit(X_final)
                y_pred = (model.predict(X_final) == 1).astype(int)
                agreement = (y_pred == y_llm).mean()
                if agreement > best_agreement:
                    best_agreement = agreement
                    best_params = params
            except Exception as e:
                print(f"[tune_isolation_forest_by_llm] Skipping params {params} due to error: {e}")

        # extarct param variables and print them nicely
        best_params = {k: v for k, v in best_params.items() if k != "random_state"}
        best_params_str = ", ".join([f"{k}={v}" for k, v in best_params.items()])
        print(f"[DETECTION_AGENT] Best Isolation Forest parameters: {best_params_str} with agreement {best_agreement:.2f}")

        self.hyperparam_memory[schema_id] = best_params
        self._save_memory(self.hyperparam_memory, "hyperparam")
        print(f"[DETECTION_AGENT] Saved best hyperparameters to memory")

        return best_params

    def save_results(self, df: pd.DataFrame, filename: str = "results.csv"):
        base_path = os.path.dirname(__file__)
        results_folder = os.path.join(base_path, "results")
        os.makedirs(results_folder, exist_ok=True)

        # Save the full results dataframe
        save_path = os.path.join(results_folder, filename)
        df.to_csv(save_path, index=False)
        print(f"[detection_agent] Saved full results to {save_path}")
        
        # Extract and save only the anomalies (errors) to a separate file
        anomalies_df = df[df["anomaly_label"] == 0].copy()
        
        # Create a more readable filename for the anomalies file
        anomalies_filename = filename.replace(".csv", "_errors.csv")
        anomalies_save_path = os.path.join(results_folder, anomalies_filename)
        
        # Save the errors to a separate file
        if len(anomalies_df) == 0:
            print(f"[detection_agent] No errors/anomalies detected!")
        else:
            anomalies_df.to_csv(anomalies_save_path, index=False)
            print(f"[detection_agent] Saved {len(anomalies_df)} errors/anomalies to {anomalies_save_path}")

    def load_data(self, filename: str) -> pd.DataFrame:
        """Load data from the results folder"""
        base_path = os.path.dirname(__file__)
        results_folder = os.path.join(base_path, "results")
        file_path = os.path.join(results_folder, filename)
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_path} not found")
        
        return pd.read_csv(file_path)

    def analyze_errors(self, anomalies_df: pd.DataFrame, full_df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze the detected anomalies for root cause analysis"""
        # This is a placeholder for the RCA functionality
        # The actual RCA logic would be implemented here
        return {
            "total_anomalies": len(anomalies_df),
            "anomaly_percentage": len(anomalies_df) / len(full_df) * 100,
            "analysis_complete": True
        }

    def detect_anomalies_pure_and_hybrid(self, df: pd.DataFrame, schema_id, label_col: Optional[str] = "y") -> pd.DataFrame:
        # Get base hyperparams
        hyperparams = self.hyperparam_memory.get(schema_id, {}).copy()
        
        # If no hyperparameters exist, run unsupervised tuning
        if not hyperparams:
            print("[TUNE:TRIGGER] No cached hyperparameters found - running unsupervised tuning")
            hyperparams = self.tune_isolation_forest_unsupervised(df, schema_id)
            print("[TUNE:COMPLETE] Unsupervised hyperparameter tuning completed")
        else:
            print("[TUNE:CACHED] Using cached hyperparameters from memory")
        
        # Prepare features
        df_features = df.drop(columns=[label_col]) if label_col in df.columns else df.copy()
        cat_cols = df_features.select_dtypes(include=["object", "category"]).columns
        num_cols = df_features.select_dtypes(include=["number"]).columns
        
        # Handle case where there are no categorical columns (purely numeric data)
        if len(cat_cols) > 0:
            df_encoded = pd.get_dummies(df_features[cat_cols])
            X = pd.concat([df_features[num_cols], df_encoded], axis=1)
        else:
            # Pure numeric data - no encoding needed
            X = df_features[num_cols].copy()
            print(f"[detection_agent] Pure numeric dataset detected - using {len(num_cols)} numeric features")
        
        # 1. Estimate contamination dynamically if possible
        est_contamination = hyperparams.get("contamination", 0.1)  # Default
        
        # 2. Run Isolation Forest with adjusted contamination
        model = IsolationForest(
            contamination=est_contamination,
            n_estimators=hyperparams.get("n_estimators", 100),
            max_samples=hyperparams.get("max_samples", "auto"),
            max_features=hyperparams.get("max_features", 1.0),
            random_state=hyperparams.get("random_state", 42),
        )
        model.fit(X)
        
        # 3. Generate scores and predictions
        df = df.copy()
        df["anomaly_score"] = model.decision_function(X)
        df["ml_anomaly_label"] = ((model.predict(X) + 1) / 2).astype(int)
        
        # 4. Apply heuristic as additional signal if we have one
        # Note: This would need access to the preprocessing agent's heuristic memory
        # For now, we'll use ML-only detection
        
        # 5. Fallback to ML-only result but still use our estimated contamination
        scores = df["anomaly_score"].sort_values()
        threshold_idx = int(len(scores) * est_contamination)
        threshold_idx = max(1, min(threshold_idx, len(scores)-1))
        dynamic_threshold = scores.iloc[threshold_idx]
        print(f"[detection_agent] Using ML-only with dynamic threshold {dynamic_threshold:.3f} (at {est_contamination:.1%} contamination)")
        df["anomaly_label"] = 1 - (df["anomaly_score"] <= dynamic_threshold).astype(int)
        return df

    def tune_isolation_forest_unsupervised(self, df: pd.DataFrame, schema_id: str) -> dict:
        """
        Tune Isolation Forest hyperparameters using unsupervised approach.
        Uses isolation scores to create pseudo-labels and optimize parameters.
        """
        print(f"[TUNE:UNSUPERVISED] Starting unsupervised hyperparameter tuning for schema {schema_id}")
        
        # Prepare feature matrix
        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        num_cols = df.select_dtypes(include=["number"]).columns
        
        # Handle case where there are no categorical columns (purely numeric data)
        if len(cat_cols) > 0:
            df_encoded = pd.get_dummies(df[cat_cols])
            X = pd.concat([df[num_cols], df_encoded], axis=1)
        else:
            X = df[num_cols].copy()
        
        print(f"[TUNE:UNSUPERVISED] Feature matrix: {X.shape}")
        
        # Parameter grid for tuning
        param_grid = {
            "contamination": [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
            "n_estimators": [50, 100, 200, 300],
            "max_samples": ["auto", 0.5, 0.75, 1.0],
            "max_features": [0.5, 0.75, 1.0],
            "random_state": [42]
        }
        
        best_score = -float('inf')
        best_params = None
        
        # Run initial model to get baseline scores for pseudo-labeling
        baseline_model = IsolationForest(contamination=0.1, random_state=42)
        baseline_model.fit(X)
        baseline_scores = baseline_model.decision_function(X)
        
        # Create pseudo-labels based on baseline scores
        # Use bottom 10% as anomalies (label=0), top 10% as normal (label=1)
        score_threshold_low = np.percentile(baseline_scores, 10)
        score_threshold_high = np.percentile(baseline_scores, 90)
        
        # Create conservative pseudo-labels (only very confident examples)
        pseudo_labels = []
        for score in baseline_scores:
            if score <= score_threshold_low:
                pseudo_labels.append(0)  # Very likely anomaly
            elif score >= score_threshold_high:
                pseudo_labels.append(1)  # Very likely normal
            else:
                pseudo_labels.append(-1)  # Uncertain, exclude from evaluation
        
        pseudo_labels = np.array(pseudo_labels)
        confident_mask = pseudo_labels != -1
        
        print(f"[TUNE:UNSUPERVISED] Created {np.sum(pseudo_labels == 0)} anomaly and {np.sum(pseudo_labels == 1)} normal pseudo-labels")
        print(f"[TUNE:UNSUPERVISED] Confident labels: {np.sum(confident_mask)}/{len(pseudo_labels)} ({np.sum(confident_mask)/len(pseudo_labels):.1%})")
        
        if np.sum(confident_mask) < 20:  # Need at least 20 confident examples
            print(f"[TUNE:UNSUPERVISED] Too few confident pseudo-labels, using default parameters")
            default_params = {
                "contamination": 0.1,
                "n_estimators": 100,
                "max_samples": "auto",
                "max_features": 1.0
            }
            self.hyperparam_memory[schema_id] = default_params
            self._save_memory(self.hyperparam_memory, "hyperparam")
            return default_params
        
        # Grid search with pseudo-labels
        from sklearn.model_selection import ParameterGrid
        from sklearn.metrics import f1_score
        
        for params in ParameterGrid(param_grid):
            try:
                model = IsolationForest(**params)
                model.fit(X)
                predictions = (model.predict(X) == -1).astype(int)  # 1=anomaly, 0=normal
                
                # Evaluate only on confident pseudo-labels
                if np.sum(confident_mask) > 0:
                    # Calculate F1 score on confident examples
                    y_true_confident = pseudo_labels[confident_mask]
                    y_pred_confident = predictions[confident_mask]
                    
                    # Also consider silhouette-like score based on isolation scores
                    scores = model.decision_function(X)
                    
                    # Score based on separation between anomaly and normal scores
                    anomaly_scores = scores[predictions == 1]
                    normal_scores = scores[predictions == 0]
                    
                    if len(anomaly_scores) > 0 and len(normal_scores) > 0:
                        separation_score = np.mean(normal_scores) - np.mean(anomaly_scores)
                    else:
                        separation_score = 0
                    
                    # Combined score: F1 on pseudo-labels + separation score
                    f1 = f1_score(y_true_confident, y_pred_confident, average='weighted', zero_division=0)
                    combined_score = 0.7 * f1 + 0.3 * separation_score
                    
                    if combined_score > best_score:
                        best_score = combined_score
                        best_params = params.copy()
                        
            except Exception as e:
                print(f"[TUNE:UNSUPERVISED] Skipping params {params} due to error: {e}")
                continue
        
        if best_params is None:
            print(f"[TUNE:UNSUPERVISED] No valid parameters found, using defaults")
            best_params = {
                "contamination": 0.1,
                "n_estimators": 100,
                "max_samples": "auto",
                "max_features": 1.0
            }
        else:
            # Remove random_state for storage
            best_params = {k: v for k, v in best_params.items() if k != "random_state"}
            best_params_str = ", ".join([f"{k}={v}" for k, v in best_params.items()])
            print(f"[TUNE:UNSUPERVISED] Best parameters: {best_params_str} (score: {best_score:.3f})")
        
        # Save to memory
        self.hyperparam_memory[schema_id] = best_params
        self._save_memory(self.hyperparam_memory, "hyperparam")
        print(f"[TUNE:UNSUPERVISED] Saved hyperparameters to memory")
        
        return best_params

    def plot_isolation_forest_results(self,df, score_col="anomaly_score", label_col="anomaly_label", ground_truth_col="Level", title="Isolation Forest Anomaly Scores"
        ):
            """
            Plots anomaly scores with anomalies highlighted.
            Correctly predicted anomalies are green, incorrectly predicted are red crosses.
            """
            try:
                # Check if ground_truth_col exists
                if ground_truth_col not in df.columns:
                    print(f"Warning: {ground_truth_col} column not found in dataframe. Skipping plot.")
                    return
                    
                # Compute ground truth: 1=normal, 0=anomaly
                y_true = df[ground_truth_col].apply(lambda lvl: 1 if lvl in {"INFO", "DEBUG"} else 0).astype(int)
                y_pred = df[label_col].astype(int)
            except Exception as e:
                print(f"Warning: Could not create plot - {str(e)}")
                return

            plt.figure(figsize=(14, 5))
            plt.plot(df[score_col], label="Anomaly Score", color="blue", alpha=0.7)

            # Correctly predicted anomalies (true anomaly and predicted anomaly)
            correct_anom = (y_true == 0) & (y_pred == 0)
            # Incorrectly predicted anomalies (predicted anomaly but not true anomaly)
            incorrect_anom = (y_true == 1) & (y_pred == 0)

            # Plot correctly predicted anomalies (green)
            plt.scatter(df.index[correct_anom], df[score_col][correct_anom], color="green", label="Correct Anomaly", marker="o")
            # Plot incorrectly predicted anomalies (red X)
            plt.scatter(df.index[incorrect_anom], df[score_col][incorrect_anom], color="red", label="Incorrect Anomaly", marker="x")

            plt.title(title)
            plt.xlabel("Row Index")
            plt.ylabel("Anomaly Score")
            plt.legend()
            plt.tight_layout()
            plt.show()

    def evaluate_and_print(self, df, ground_truth_col, ml_pred_col, llm_pred_col):

        if ground_truth_col is not None:
            # 1) Build y_true = 1 for normal, 0 for error
            y_true = df[ground_truth_col].apply(
                lambda lvl: 1 if lvl in {"INFO", "DEBUG"} else 0
            ).astype(int)

            # 2) Predictions (already 1=normal, 0=anomaly)
            y_ml  = df[ml_pred_col].fillna(1).astype(int)

            def print_metrics(name, y_pred, y_true_ref):
                total = len(y_true_ref)
                acc_norm = accuracy_score(y_true_ref, y_pred)
                prec_norm = precision_score(y_true_ref, y_pred, pos_label=1)
                rec_norm  = recall_score(y_true_ref, y_pred, pos_label=1)
                f1_norm   = f1_score(y_true_ref, y_pred, pos_label=1)
                cm = confusion_matrix(y_true_ref, y_pred, labels=[1, 0])
                prec_anom = precision_score(y_true_ref, y_pred, pos_label=0)
                rec_anom  = recall_score(y_true_ref, y_pred, pos_label=0)

                f1_anom   = f1_score(y_true_ref, y_pred, pos_label=0)
                total_anom = sum(y_true_ref == 0)
                found_anom = sum((y_true_ref == 0) & (y_pred == 0))

                print(f"\n{name} Metrics (class 1 = normal):")
                print(f"  Accuracy:  {acc_norm:.4f}")
                print(f"  Precision: {prec_norm:.4f} (of predicted normal, how many truly normal)")
                print(f"  Recall:    {rec_norm:.4f} (of true normal, how many predicted normal)")
                print(f"  F1-score:  {f1_norm:.4f}")
                print(f"  Confusion Matrix [[TP, FN],[FP, TN]] =\n{cm}")

                print(f"\n{name} Metrics (class 0 = anomaly):")
                print(f"  Precision (anom):  {prec_anom:.4f}")
                print(f"  Recall    (anom):  {rec_anom:.4f}")
                print(f"  F1-score  (anom):  {f1_anom:.4f}")
                print(f"  Anomalies in data: {total_anom}, Anomalies found: {found_anom}")

            print(f"Total rows: {len(df)}")
            print_metrics("ML",  y_ml, y_true)

            # Only print LLM metrics if column exists and has valid predictions
            if llm_pred_col in df.columns:
                y_llm = df[llm_pred_col].fillna(-1).astype(int)
                valid_mask = y_llm.isin([0, 1])
                if valid_mask.any():
                    print_metrics("LLM", y_llm[valid_mask], y_true[valid_mask])
                else:
                    print("\nNo valid LLM predictions to evaluate.")
            else:
                print("\nNo LLM predictions column found.")
        else:
            #output num of anomlies found
            print(f"[detection_agent] No ground truth column provided for evaluation.")
            print(f"Total rows: {len(df)}")
            print(f"Anomalies found by ML: {df['anomaly_label'].value_counts().get(0, 0)}")
            if llm_pred_col in df.columns:
                print(f"Anomalies found by LLM: {df[llm_pred_col].value_counts().get(0, 0)}")   
            else:
                print("No LLM predictions column found.") 