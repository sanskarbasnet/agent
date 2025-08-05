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

class PreprocessingAgent:
    def __init__(self, model="anthropic.claude-3-sonnet-20240229-v1:0", heuristic_model=None, region="eu-west-2"):
        try:
            base_path = os.path.dirname(__file__)
        except NameError:
            base_path = os.getcwd()
            
        self.preprocess_memory_path = os.path.join(base_path, "memory", "preprocess_memory.json")
        self.heuristic_memory_path = os.path.join(base_path, "memory", "heuristic_memory.json")
        self.log_structure_memory_path = os.path.join(base_path, "memory", "log_structure_memory.json")
        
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
            print(f"[preprocessing_agent] AWS Bedrock client initialized with model: {self.model}")
        except Exception as e:
            print(f"[preprocessing_agent] Error initializing Bedrock client: {e}")
            raise
        
        # Load memory (same as before)
        self.preprocess_memory = self._load_memory(self.preprocess_memory_path)
        self.heuristic_memory = self._load_memory(self.heuristic_memory_path)
        self.log_structure_memory = self._load_memory(self.log_structure_memory_path)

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
        if memory_type == "preprocess":
            self.preprocess_memory = memory
            path = self.preprocess_memory_path
        elif memory_type == "heuristic":
            self.heuristic_memory = memory
            path = self.heuristic_memory_path
        elif memory_type == "log_structure":
            self.log_structure_memory = memory
            path = self.log_structure_memory_path
        else:
            raise ValueError("Invalid memory type.")

        with open(path, 'w') as f:
            json.dump(memory, f, indent=2)

    def _get_confidence_increment(self, rule):
        """
        Get the confidence increment for a rule based on its type.
        Compound rules get a 1.5x multiplier (rounded up) to encourage their use.
        """
        if rule.get("type") == "compound":
            # Compound rules get 3 points for every 2 that normal rules get
            return 2  # This gives compound rules a 2x boost
        else:
            return 1  # Normal increment for regular rules
    
    def _get_schema_id(self, columns: list[str]) -> str:
        joined = "|".join(columns)
        return hashlib.sha256(joined.encode()).hexdigest()

    def _add_or_increment_heuristic(self, schema_id: str, new_rule: dict, confidence_increment: int = 1):
        """
        Add a new heuristic or increment confidence of existing identical heuristic.
        Returns True if rule was added/updated, False if it was a duplicate.
        """
        existing_heuristics = self.heuristic_memory.get(schema_id, [])
        
        # Check for duplicates by comparing key fields
        for i, entry in enumerate(existing_heuristics):
            existing_rule = entry.get("rule", {})
            
            # Compare the essential fields that make a rule unique
            if self._rules_are_identical(existing_rule, new_rule):
                # Found duplicate - increment confidence
                old_confidence = entry.get("confidence", 1)
                new_confidence = old_confidence + confidence_increment
                existing_heuristics[i]["confidence"] = new_confidence
                
                print(f"[HEURISTIC:DUPLICATE] Found identical rule - incrementing confidence: {old_confidence} → {new_confidence}")
                print(f"[HEURISTIC:DUPLICATE] Rule: {existing_rule.get('column')} {existing_rule.get('operator')} '{existing_rule.get('value')}'")
                
                # Save updated memory
                self.heuristic_memory[schema_id] = existing_heuristics
                self._save_memory(self.heuristic_memory, "heuristic")
                print(f"[HEURISTIC:UPDATED] Updated existing rule with new confidence {new_confidence}")
                return True
        
        # No duplicate found - add as new rule
        new_entry = {
            "rule": new_rule,
            "confidence": confidence_increment
        }
        print(f"[HEURISTIC:NEW] Adding new rule")
        existing_heuristics.append(new_entry)
        self.heuristic_memory[schema_id] = existing_heuristics
        self._save_memory(self.heuristic_memory, "heuristic")
        
        return False

    def _rules_are_identical(self, rule1: dict, rule2: dict) -> bool:
        """
        Check if two heuristic rules are functionally identical.
        Compares the essential fields that define rule behavior.
        """
        # Essential fields that make a rule unique
        essential_fields = ['column', 'operator', 'value', 'normal_label', 'anomaly_label']
        
        # For compound rules, also compare type and logic
        if rule1.get('type') == 'compound' or rule2.get('type') == 'compound':
            if rule1.get('type') != rule2.get('type'):
                return False
            if rule1.get('logic') != rule2.get('logic'):
                return False
            # Compare sub-rules for compound rules
            rules1 = rule1.get('rules', [])
            rules2 = rule2.get('rules', [])
            if len(rules1) != len(rules2):
                return False
            # Check if all sub-rules match (order matters for now)
            for r1, r2 in zip(rules1, rules2):
                if not all(r1.get(field) == r2.get(field) for field in ['column', 'operator', 'value']):
                    return False
            return True
        
        # For simple rules, compare essential fields
        return all(rule1.get(field) == rule2.get(field) for field in essential_fields)

    def _apply_rules(self, df: pd.DataFrame, rules: dict) -> pd.DataFrame:
        df = df.copy()

        if "drop_columns" in rules:
            df.drop(columns=[col for col in rules["drop_columns"] if col in df.columns], inplace=True)

        if "fillna" in rules:
            for col, method in rules["fillna"].items():
                if col not in df.columns:
                    continue
                
                # Handle null/None values properly
                if method is None or method == "null":
                    # For None/null values, skip filling or use appropriate defaults
                    if df[col].dtype == 'object':
                        # For text columns, we can leave NaN as is or use empty string
                        continue  # Skip filling - leave NaN values as they are
                    else:
                        # For numeric columns, use 0 as default
                        df[col] = df[col].fillna(0)
                elif method == "mean":
                    if df[col].dtype in ['int64', 'float64']:
                        df[col] = df[col].fillna(df[col].mean())
                    else:
                        # For non-numeric columns, skip mean calculation
                        continue
                elif method == "ffill":
                    df[col] = df[col].fillna(method="ffill")
                elif method == "bfill":
                    df[col] = df[col].fillna(method="bfill")
                else:
                    # For any other value, try to use it directly
                    try:
                        # Try to convert to appropriate type first
                        if df[col].dtype in ['int64', 'float64']:
                            fill_value = float(method) if method != "" else 0
                        else:
                            fill_value = str(method) if method != "" else ""
                        
                        df[col] = df[col].fillna(fill_value)
                    except (ValueError, TypeError):
                        # If conversion fails, use the value as-is (for strings)
                        df[col] = df[col].fillna(method)

        return df

    @staticmethod
    def safe_json_parse(text):
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON decoding failed:\n{e}")
            print(f"=== Raw response ===\n{text}")
            # Optionally, try to "repair" it (very basic way)
            try:
                repaired = text.strip()
                if repaired.endswith(','):
                    repaired = repaired[:-1]
                if not repaired.endswith('}'):
                    repaired += '}'
                return json.loads(repaired)
            except Exception:
                return None
            
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """ 
        Check if the dataframe has been processes before, 
        if not then provide LLM with columns and 5 row sample
        to generate preprocess rules like columns to keep or 
        drop, and fillna values.
        """
        schema_id = self._get_schema_id(list(df.columns))

        # print to say the schema id this agent is processing
        print(f"[preprocessing_agent] Processing schema_id: {schema_id}")

        if schema_id in self.preprocess_memory:
            print(f"[preprocessing_agent] Using cached preprocessing rules")
            return self._apply_rules(df, self.preprocess_memory[schema_id]["rules"]), schema_id

        print(f"[preprocessing_agent] No rules for schema_id: {schema_id}. Querying LLM...")

        sample = df.sample(min(len(df), 100)).to_dict(orient="records")
        schema = list(df.columns)

        prompt = (
            f"[[NO PROSE]][[JSON ONLY]]You are a data scientist. Here's a sample of the dataset (comma-separated):\n"
            f"{sample[:5]}\n\n"
            f"Column names: {schema}\n\n"
            f"Return JSON ONLY in this exact format:\n"
            f'{{"{schema_id}": {{"rules": {{"keep_columns": [...], "drop_columns": [...], "fillna": {{"col1": "value", "col2": "value", ...}}}}}}}}\n\n'
            f"- Keep only meaningful data columns.\n"
            f"- Drop index or metadata columns like 'LineId', 'Index', 'RowID', etc.\n"
            f"- Also drop time columns like 'Time' and 'Date\n"
            f"- For each column you KEEP, provide a default fillna value.\n"
            f"- Fill values must be strings, numbers, or nulls, depending on the column type.\n"
            f"- Do NOT add explanations or markdown. Valid JSON only."
        )

        system_msg = (
            "You are a JSON-only assistant. You must respond ONLY with parsable JSON.\n"
            "No text, no markdown, no explanations. No leading/trailing text or commas.\n"
            "All strings must use double quotes. Your JSON must follow this schema exactly:\n"
            '{ "SCHEMA_ID": { "rules": { "keep_columns": [...], "drop_columns": [...], "fillna": { ... } } } }\n'
            "Ensure columns like 'LineId', 'RowID', 'Index', etc., are dropped. Only return relevant data fields."
        )

        raw = self._call_bedrock_model(
            prompt=prompt,
            system_message=system_msg,
            max_tokens=2000,
            temperature=0
        )

        match = re.search(r'\{[\s\S]*?\}', raw)
        if not match:
            raise ValueError("No JSON object found in LLM response.")

        json_str = match.group(0).strip()

        # Auto-fix common LLM bug: unbalanced braces
        if json_str.count('{') > json_str.count('}'):
            json_str += "}" * (json_str.count('{') - json_str.count('}'))

        parsed = self.safe_json_parse(json_str)
        if parsed is None:
            raise ValueError("LLM returned invalid JSON.")

        rules = parsed.get(schema_id, {}).get("rules", {})
        self.preprocess_memory[schema_id] = {"rules": rules}
        self._save_memory(self.preprocess_memory, "preprocess")
        print(f"[preprocessing_agent] Preprocessing rules saved for schema_id: {schema_id}")

        return self._apply_rules(df, rules), schema_id

    def identify_log_structure(self, df, schema_id):
        """
        Ask LLM to analyze the dataset structure and identify key columns.
        Uses memory to avoid re-analyzing the same schema.
        """
        existed = False
        has_new_log_values = False
        
        # Check if we already have log structure for this schema
        if schema_id in self.log_structure_memory:
            existed = True
            cached_structure = self.log_structure_memory[schema_id]
            print(f"[STRUCTURE] Using cached analysis")
            
            # Update log level values if new ones are found
            log_level_column = cached_structure.get("log_level_column")
            if log_level_column and log_level_column in df.columns:
                cached_values = set(cached_structure.get("log_level_values", []))
                current_values = set(df[log_level_column].unique().tolist())
                
                if current_values != cached_values:
                    # Add any new values to the existing list
                    all_values = list(cached_values.union(current_values))
                    cached_structure["log_level_values"] = all_values
                    self.log_structure_memory[schema_id] = cached_structure
                    self._save_memory(self.log_structure_memory, "log_structure")
                    print(f"[STRUCTURE] Found new log level values ({len(all_values)} total)")
                    has_new_log_values = True
                    
            # Add flag to indicate if new log values were found
            cached_structure["has_new_log_values"] = has_new_log_values

            return cached_structure, existed
        
        # Sample a few rows for LLM analysis
        sample_rows = df.head(5).to_dict(orient='records')
        columns = df.columns.tolist()

        print(f"[ANALYZE] Analyzing log structure for {schema_id}")
        
        prompt = f"""Analyze this log data structure with the following columns: {columns}
        Sample log entries:
        {json.dumps(sample_rows, indent=2, default=str)}

        Please identify the following (respond with JSON only):
        1. Which column (if any) contains log levels like INFO, WARN, ERROR, DEBUG?
        2. Which column (if any) contains timestamp information?
        3. Which column (if any) contains the main message or content of the log?
        4. Which columns (if any) contain numerical metrics that might indicate anomalies?
        5. Are there any columns that appear to contain error codes or status information?

        Format your response strictly as JSON with the following structure:
        {{
        "log_level_column": "column_name or null if none exists",
        "timestamp_column": "column_name or null if none exists",
        "message_column": "column_name or null if none exists",
        "numerical_metric_columns": ["column1", "column2", ...],
        "error_status_columns": ["column1", "column2", ...]
        }}
        """
        
        system_message = "You are a log analysis expert. Respond with valid JSON only."


        # CHANGED: Query Claude 3 Sonnet via Bedrock instead of OpenAI
        try:
            response = self._call_bedrock_model(
                prompt=prompt,
                system_message=system_message,
                max_tokens=1000,
                temperature=0
            )
            
            print(f"[BEDROCK:RESPONSE] Raw response: {response[:200]}...")
            
            # Clean the response to extract JSON
            response = response.strip()
            
            # Remove any markdown code blocks if present
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()
            
            # Parse the JSON response
            structure = json.loads(response)
            
            # Add current log level values to the structure
            log_level_column = structure.get("log_level_column")
            if log_level_column and log_level_column in df.columns:
                structure["log_level_values"] = df[log_level_column].unique().tolist()
            
            # Save to memory
            self.log_structure_memory[schema_id] = structure
            self._save_memory(self.log_structure_memory, "log_structure")
            
            print(f"[BEDROCK:SUCCESS] Successfully analyzed log structure using Claude 3 Sonnet")
            return structure, existed
            
        except json.JSONDecodeError as e:
            print(f"[ANALYZE:ERROR] Failed to parse JSON response: {str(e)}")
            print(f"[ANALYZE:ERROR] Raw response: {response}")
            # Return a default structure that won't block processing
            return {
                "log_level_column": None,
                "timestamp_column": None,
                "message_column": None,
                "numerical_metric_columns": [],
                "error_status_columns": []
            }, existed
        except Exception as e:
            print(f"[ANALYZE:ERROR] Failed to analyze log structure: {str(e)}")
            # Return a default structure that won't block processing
            return {
                "log_level_column": None,
                "timestamp_column": None,
                "message_column": None,
                "numerical_metric_columns": [],
                "error_status_columns": []
            }, existed

    def generate_comprehensive_log_level_heuristics(self, df, log_structure):
        """
        Create a comprehensive compound heuristic from ALL unique values in the log level column.
        This is called the first time we see data with a log level column.
        """
        log_level_column = log_structure.get("log_level_column")
        if not log_level_column or log_level_column not in df.columns:
            print(f"[LOG_LEVEL] No log level column identified")
            return []

        # Get unique values in the log level column
        unique_values = df[log_level_column].unique().tolist()
        print(f"[LOG_LEVEL] Found {len(unique_values)} unique values: {unique_values}")

        prompt = f"""You are analyzing log data where the column '{log_level_column}' contains log severity levels.
        
        The unique values found in this column are: {unique_values}
        
        Please classify EVERY value as either:
        - ANOMALOUS: Indicates something went wrong (errors, failures, critical issues, warnings)
        - NORMAL: Indicates normal operation (info, debug, trace messages)
        
        Consider common log level conventions:
        - ERROR, FATAL, CRITICAL, WARN, WARNING typically indicate problems or potential issues
        - INFO, DEBUG, TRACE typically indicate normal operation
        
        Important: 
        1. WARN/WARNING should be classified as ANOMALOUS since warnings indicate potential problems
        2. ALL values must be classified (either anomalous or normal)
        3. Create a COMPREHENSIVE rule covering all possible log levels
        
        Respond with JSON only in this format:
        {{
            "anomalous_values": ["value1", "value2", ...],
            "normal_values": ["value1", "value2", ...],
            "confidence": "high|medium|low - your confidence in this classification"
        }}
        """

        system_message = "You are a log analysis expert. Respond with valid JSON only. Classify ALL provided log level values."


        try:
            # CHANGED: Use Bedrock instead of OpenAI
            response = self._call_bedrock_model(
                prompt=prompt,
                system_message=system_message,
                max_tokens=1000,
                temperature=0
            )
            
            # Clean the response to extract JSON
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()
            
            classification = json.loads(response)

            # Always create a single comprehensive compound rule
            anomalous_values = classification.get("anomalous_values", [])
            normal_values = classification.get("normal_values", [])
            
            print(f"[LOG_LEVEL] Anomalous: {anomalous_values}, Normal: {normal_values}")
            
            # Verify all values are classified
            all_classified = set(anomalous_values + normal_values)
            all_unique = set(unique_values)
            if all_classified != all_unique:
                missing = all_unique - all_classified
                print(f"[LOG_LEVEL] Warning: unclassified values {missing} - adding to normal")
                # Add missing values to normal by default
                normal_values.extend(list(missing))
            
            # Create comprehensive compound rule that handles all log levels
            if anomalous_values:
                comprehensive_rule = {
                    "type": "compound",
                    "logic": "OR",
                    "rules": [],
                    "normal_label": 0,  # Any anomalous value → normal_label=0 (anomaly)
                    "anomaly_label": 1,  # Non-anomalous values → anomaly_label=1 (normal)
                    "source": "comprehensive_log_level_analysis",
                    "confidence_boost": 0.95 if classification.get("confidence") == "high" else 0.85,
                    "comprehensive": True,  # Mark this as a comprehensive rule
                    "all_values": unique_values,  # Store all possible values
                    "anomalous_values": anomalous_values,
                    "normal_values": normal_values
                }
                
                for value in anomalous_values:
                    comprehensive_rule["rules"].append({
                        "column": log_level_column,
                        "operator": "==", 
                        "value": value
                    })
                print(f"[LOG_LEVEL] Created comprehensive rule with {len(anomalous_values)} anomalous values")
                return [comprehensive_rule]
            else:
                print(f"[LOG_LEVEL] Warning: no anomalous values identified")
                return []
            
        except Exception as e:
            print(f"[LOG_LEVEL] Error generating heuristics: {str(e)}")
            return []
        
    def derive_heuristics_from_anomaly_scores(self, df, schema_id, sample_size=10):
        """
        When no log level column is found, run anomaly detection and use extreme samples
        to derive heuristics via LLM analysis.
        """
        print(f"[HEURISTIC:ANOMALY_BASED] No log level column - deriving heuristics from anomaly patterns")
        
        try:
            # Run quick anomaly detection to get scores
            from sklearn.ensemble import IsolationForest
            
            # Prepare features more carefully
            cat_cols = df.select_dtypes(include=["object", "category"]).columns
            num_cols = df.select_dtypes(include=["number"]).columns
            
            #print(f"[HEURISTIC:DEBUG] Found {len(cat_cols)} categorical and {len(num_cols)} numeric columns")
            
            # Build feature matrix more carefully
            feature_dfs = []
            
            # Add numeric columns if any exist
            if len(num_cols) > 0:
                feature_dfs.append(df[num_cols])
                #print(f"[HEURISTIC:DEBUG] Added {len(num_cols)} numeric columns")
            
            # Add encoded categorical columns if any exist
            if len(cat_cols) > 0:
                df_encoded = pd.get_dummies(df[cat_cols])
                if not df_encoded.empty:
                    feature_dfs.append(df_encoded)
                    #print(f"[HEURISTIC:DEBUG] Added {len(df_encoded.columns)} encoded categorical columns")
            
            # Check if we have any features to work with
            if not feature_dfs:
                #print(f"[HEURISTIC:ERROR] No features available for anomaly detection")
                return []
            
            # Concatenate all feature DataFrames
            X = pd.concat(feature_dfs, axis=1)
            
            if X.empty:
                print(f"[HEURISTIC:ERROR] Feature matrix is empty after concatenation")
                return []
            
            #print(f"[HEURISTIC:DEBUG] Final feature matrix: {X.shape}")
            
            # Quick ML run to get anomaly scores
            model = IsolationForest(contamination=0.1, random_state=42)
            model.fit(X)
            anomaly_scores = model.decision_function(X)
            
            # Add scores to dataframe
            df_with_scores = df.copy()
            df_with_scores['anomaly_score'] = anomaly_scores
            df_with_scores['anomaly_label'] = (model.predict(X) == -1).astype(int)  # 1=anomaly, 0=normal
            
            # Get 10 most anomalous (lowest scores) and 10 least anomalous (highest scores)
            most_anomalous = df_with_scores.nsmallest(sample_size, 'anomaly_score')
            least_anomalous = df_with_scores.nlargest(sample_size, 'anomaly_score')
            
            print(f"[HEURISTIC:SAMPLES] Selected {len(most_anomalous)} most anomalous and {len(least_anomalous)} least anomalous samples")
            
            # Combine samples and prepare for LLM
            sample_df = pd.concat([most_anomalous, least_anomalous])
            
            # Create labels: most anomalous = 0 (anomaly), least anomalous = 1 (normal)
            sample_df.loc[most_anomalous.index, 'label'] = 0
            sample_df.loc[least_anomalous.index, 'label'] = 1
            
            # Clean up sample data for LLM (exclude score/label columns)
            cols_to_exclude = {'anomaly_score', 'anomaly_label'}
            cols_to_include = [col for col in sample_df.columns if col not in cols_to_exclude]
            llm_sample_df = sample_df[cols_to_include]
            
            # Convert to CSV for LLM
            csv_text = llm_sample_df.to_csv(index=False)
            
            # Create LLM prompt - EMPHASIZE ANOMALY DETECTION
            system_msg = (
                "You are an expert log analysis system. Based on extreme anomaly examples, "
                "identify patterns that distinguish anomalous logs from normal logs. "
                "CRITICAL: ONLY derive rules that identify ERRORS/ANOMALIES, never rules that identify normal logs. "
                "Respond with VALID JSON ONLY containing the most reliable anomaly-detecting rule."
            )
            
            prompt = (
                "I have log entries with the most anomalous (label=0) and least anomalous (label=1) examples "
                "based on machine learning anomaly detection.\n\n"
                "TASK: Find the single most reliable pattern that identifies ANOMALIES/ERRORS (label=0).\n\n"
                "CRITICAL REQUIREMENTS:\n"
                "- ONLY create rules that identify anomalies/errors (anomaly_label=1)\n"
                "- NEVER create rules that identify normal logs (normal_label=1)\n"
                "- If you can't find an anomaly-detecting pattern, respond with 'error':'no_pattern_found'\n\n"
                "ANALYSIS PRIORITY (focus on anomaly indicators):\n"
                "1. ERROR KEYWORDS: 'error', 'exception', 'fail', 'failed', 'timeout', 'abort', 'critical'\n"
                "2. ERROR STATUS CODES: 4xx, 5xx, 'FAILED', 'ERROR', 'TIMEOUT'\n"
                "3. NEGATIVE TERMS: 'rejected', 'invalid', 'not found', 'denied', 'blocked', 'unavailable'\n"
                "4. PERFORMANCE ISSUES: 'slow', 'degraded', 'overload', 'capacity', 'limit exceeded'\n"
                "5. SYSTEM PROBLEMS: 'connection lost', 'service down', 'unreachable', 'crashed'\n\n"
                "OUTPUT FORMAT (JSON ONLY) - MUST identify anomalies:\n"
                '{"column": "Message", "operator": "contains", "value": "ERROR", "normal_label": 0, "anomaly_label": 1}\n'
                "Where:\n"
                "- operator: ==, !=, contains\n"
                "- normal_label: 0 (this rule does NOT identify normal logs)\n"
                "- anomaly_label: 1 (this rule DOES identify anomalies)\n\n"
                '{"column": "Status", "operator": "==", "value": "ERROR", "normal_label": 0, "anomaly_label": 1}\n'
                "Where operator is one of: ==, !=, contains\n"
                "If no anomaly-detecting pattern found, respond: no_pattern_found\n\n"
                f"CSV data:\n{csv_text}\n"
            )
            
            # Get response from LLM
            response = self._call_bedrock_model(
                prompt=prompt,
                system_message=system_msg,
                max_tokens=500,
                temperature=0
            )
            
            if response.lower() in {"none", "no obvious heuristic", "no heuristic found", "no rule", "no_pattern_found"}:
                print("[HEURISTIC:ANOMALY_BASED] LLM couldn't identify a pattern from anomaly scores")
                return []
            
            # Clean up the response - remove markdown code blocks if present
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]  # Remove ```json
            if response.startswith("```"):
                response = response[3:]   # Remove ```
            if response.endswith("```"):
                response = response[:-3]  # Remove trailing ```
            response = response.strip()
            
            # Handle special responses
            if "no_pattern_found" in response.lower() or response.lower().strip() == "no_pattern_found":
                print("[HEURISTIC:ANOMALY_BASED] LLM couldn't identify a pattern from anomaly scores")
                return []
            
            # Parse the response as JSON
            try:
                rule = json.loads(response)
            except json.JSONDecodeError as e:
                print(f"[HEURISTIC:ERROR] Failed to parse LLM response as JSON: {e}")
                print(f"[HEURISTIC:ERROR] Raw response: {response}")
                return []

            
            # CRITICAL FILTER: Only accept anomaly-detecting heuristics for hybrid route
            if rule.get("anomaly_label") != 1:
                print(f"[HEURISTIC:FILTER] Rejecting normal-detecting rule: {rule}")
                print(f"[HEURISTIC:FILTER] Hybrid route requires anomaly-detecting heuristics only")
                return []
            
            # Fix any missing fields with defaults (ensuring anomaly detection)
            if "normal_label" not in rule:
                rule["normal_label"] = 0  # This rule does NOT identify normal logs
            if "anomaly_label" not in rule:
                rule["anomaly_label"] = 1  # This rule DOES identify anomalies
            if "operator" not in rule or rule["operator"] not in ["==", "!=", "contains"]:
                rule["operator"] = "=="
            
            # Double-check the labels are correct for anomaly detection
            if rule["anomaly_label"] != 1 or rule["normal_label"] != 0:
                print(f"[HEURISTIC:ERROR] Invalid labels - rule must have anomaly_label=1, normal_label=0")
                return []
                
            rule["source"] = "anomaly_score_analysis"
            
            # Add or increment existing heuristic
            self._add_or_increment_heuristic(schema_id, rule, confidence_increment=1)
            
            # Print the derived rule
            col, op, val = rule["column"], rule["operator"], rule["value"]
            print(f"[HEURISTIC:ANOMALY_BASED] Derived ANOMALY-DETECTING rule: {col} {op} '{val}'")
            
            return [rule]
            
        except Exception as e:
            print(f"[HEURISTIC:ERROR] Failed to derive heuristics from anomaly scores: {str(e)}")
            return []

    def get_textual_heuristic(self, df, schema_id):
        """
        Ask LLM to derive a textual heuristic based on the dataframe.
        This is used when no log level column is found and we need to derive a heuristic from the data.
        """
        # Filter to only textual columns to reduce noise
        text_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()
        
        if not text_cols:
            print(f"[TEXTUAL_HEURISTIC] No textual columns found - cannot derive textual heuristic")
            return None
        
        print(f"[TEXTUAL_HEURISTIC] Analyzing {len(text_cols)} textual columns: {text_cols}")
        
        # Create a sample with only textual columns
        text_df = df[text_cols]
        sample = text_df.sample(min(len(text_df), 100)).to_dict(orient="records")
        
        prompt = (
            f"You are an expert log analyst. I have a dataset with these textual columns: {text_cols}\n\n"
            f"Sample data (first 10 rows):\n"
            f"{json.dumps(sample[:10], indent=2, default=str)}\n\n"
            f"TASK: Identify patterns in the textual data that SPECIFICALLY indicate anomalies or errors.\n\n"
            f"CRITICAL REQUIREMENTS:\n"
            f"- ONLY create rules that identify ERRORS/ANOMALIES (anomaly_label=1)\n"
            f"- NEVER create rules that identify normal/success patterns (normal_label=1)\n"
            f"- Focus on error-indicating keywords, not success indicators\n\n"
            f"Look for ANOMALY INDICATORS:\n"
            f"1. ERROR KEYWORDS: 'error', 'exception', 'fail', 'failed', 'timeout', 'abort', 'denied', 'rejected'\n"
            f"2. CRITICAL STATUS: 'critical', 'warning', 'alert', 'fault', 'problem', 'emergency'\n"
            f"3. HTTP ERROR CODES: 4xx, 5xx status codes indicating errors\n"
            f"4. NEGATIVE TERMS: 'invalid', 'not found', 'refused', 'blocked', 'unauthorized', 'forbidden'\n"
            f"5. SYSTEM ISSUES: 'connection lost', 'service down', 'unavailable', 'crashed', 'overload'\n\n"
            f"DO NOT LOOK FOR: 'success', 'ok', 'completed', 'accepted', 'normal' (these are normal patterns)\n\n"
            f"Find the SINGLE most reliable ANOMALY-DETECTING pattern.\n\n"
            f"Respond with JSON in this exact format:\n"
            f'{{"column": "column_name", "operator": "==|!=|contains", "value": "error_pattern", "normal_label": 0, "anomaly_label": 1}}\n\n'
            f"Where:\n"
            f"- operator: '==' for exact match, '!=' for not equal, 'contains' for substring match\n"
            f"- normal_label: 0 = this rule does NOT identify normal data\n"
            f"- anomaly_label: 1 = this rule DOES identify anomalies\n\n"
            f"If no ANOMALY-detecting pattern exists, respond with: {{'error': 'no_pattern_found'}}\n"
        )

        system_msg = (
            "You are a log analysis expert. Analyze textual data to find patterns that indicate anomalies/errors. "
            "CRITICAL: ONLY derive rules that identify anomalies, never rules that identify normal logs. "
            "Respond with valid JSON only. Focus exclusively on error-indicating patterns in text fields."
        )

        try:
            response = self._call_bedrock_model(
                prompt=prompt,
                system_message=system_msg,
                max_tokens=500,
                temperature=0
            )

            print(f"[TEXTUAL_HEURISTIC] LLM response: {response}")

            # Handle explicit "no pattern" responses
            if response.lower() in {"none", "no obvious heuristic", "no heuristic found", "no rule"}:
                print(f"[TEXTUAL_HEURISTIC] LLM couldn't identify a textual pattern")
                return None

            # Parse JSON response with robust extraction
            try:
                # Extract JSON from markdown code blocks if present
                json_content = response
                if '```json' in response:
                    # Extract content between ```json and ```
                    start = response.find('```json') + 7
                    end = response.find('```', start)
                    if end > start:
                        json_content = response[start:end].strip()
                elif '```' in response:
                    # Handle generic code blocks
                    start = response.find('```') + 3
                    end = response.find('```', start)
                    if end > start:
                        json_content = response[start:end].strip()
                
                # Clean up any remaining formatting
                json_content = json_content.strip()
                if not json_content:
                    print(f"[TEXTUAL_HEURISTIC] Empty response after JSON extraction")
                    return None
                
                heuristic = json.loads(json_content)
                
                # Check for error response
                if heuristic.get('error') == 'no_pattern_found':
                    print(f"[TEXTUAL_HEURISTIC] LLM found no reliable textual patterns")
                    return None
                
                # Validate required fields
                required_fields = ['column', 'operator', 'value']
                if not all(field in heuristic for field in required_fields):
                    print(f"[TEXTUAL_HEURISTIC] Invalid heuristic format - missing required fields")
                    return None
                
                # Validate column exists
                if heuristic['column'] not in text_cols:
                    print(f"[TEXTUAL_HEURISTIC] Invalid column '{heuristic['column']}' not in textual columns")
                    return None
                
                # CRITICAL FILTER: Only accept anomaly-detecting heuristics for hybrid route
                if heuristic.get("anomaly_label") != 1:
                    print(f"[TEXTUAL_HEURISTIC:FILTER] Rejecting normal-detecting rule: {heuristic}")
                    print(f"[TEXTUAL_HEURISTIC:FILTER] Hybrid route requires anomaly-detecting heuristics only")
                    return None
                
                # Set default labels if not provided (ensuring anomaly detection)
                if 'normal_label' not in heuristic:
                    heuristic['normal_label'] = 0  # This rule does NOT identify normal logs
                if 'anomaly_label' not in heuristic:
                    heuristic['anomaly_label'] = 1  # This rule DOES identify anomalies
                
                # Double-check the labels are correct for anomaly detection
                if heuristic["anomaly_label"] != 1 or heuristic["normal_label"] != 0:
                    print(f"[TEXTUAL_HEURISTIC:ERROR] Invalid labels - rule must have anomaly_label=1, normal_label=0")
                    return None
                
                # Add metadata
                heuristic['source'] = 'textual_analysis'
                heuristic['confidence_boost'] = 0.7  # Medium confidence for textual patterns
                
                print(f"[TEXTUAL_HEURISTIC] Derived ANOMALY-DETECTING rule: {heuristic['column']} {heuristic['operator']} '{heuristic['value']}'")
                
                # Add or increment existing heuristic using helper method
                self._add_or_increment_heuristic(schema_id, heuristic, confidence_increment=2)  # Medium confidence for textual heuristics
                
                return heuristic
                
            except json.JSONDecodeError as e:
                print(f"[TEXTUAL_HEURISTIC] Failed to parse JSON response: {e}")
                print(f"[TEXTUAL_HEURISTIC] Raw response: {response}")
                print(f"[TEXTUAL_HEURISTIC] Extracted JSON content: {json_content if 'json_content' in locals() else 'N/A'}")
                return None
                
        except Exception as e:
            print(f"[TEXTUAL_HEURISTIC] Error calling LLM: {str(e)}")
            return None 