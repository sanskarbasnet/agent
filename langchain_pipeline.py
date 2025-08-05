import pandas as pd
import json
import os
import math
import tiktoken
from openai import OpenAI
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

# our agents
from orchestration_agent import OrchestrationAgent


# Define the state schema for our LangGraph anomaly pipeline
class AnomalyPipelineState(TypedDict):
    df: pd.DataFrame  # The current dataframe
    clean_df: Optional[pd.DataFrame]  # Preprocessed dataframe
    schema_id: Optional[str]  # Schema ID for memory lookups
    validated_df: Optional[pd.DataFrame]  # DataFrame with LLM validations
    anomaly_df: Optional[pd.DataFrame]  # DataFrame with anomaly predictions
    heuristic: Optional[Dict]  # Derived heuristic rule
    agreement: Optional[float]  # Agreement between heuristic and IF
    use_heuristic: Optional[bool]  # Whether to use the heuristic
    rule_applied: Optional[bool]  # Whether the rule has already been applied
    evaluated: Optional[bool]  # Whether results have been evaluated
    filename: str  # Current filename
    skip_llm_validation: Optional[bool]  # Whether to skip LLM validation
    skip_ml_detection: Optional[bool]  # Whether to skip ML detection
    log_structure: Optional[Dict]  # Log structure analysis results
    early_heuristic: Optional[Dict]  # Early derived heuristic

# LangGraph node functions - these ones are for the agent that takes raw data and detects errors
# NOTE: These functions have been moved to the OrchestrationAgent class
# They are kept here for reference but are no longer used




# Define the state schema for our LangGraph root cause analysis pipeline
class RCAPipelineState(TypedDict):
    anomaly_df: pd.DataFrame  # DataFrame with detected anomalies
    rca_results: Optional[Dict[str, Any]]  # Results of the root cause analysis
    filename: str  # Current filename for results
    evaluated: bool  # Whether results have been evaluated
    rca_summary: Optional[str]  # Summary of the RCA findings



# LangGraph node functions - these ones are for the agent that takes the errors and performs root cause analysis
# NOTE: These functions have been moved to the OrchestrationAgent class
# They are kept here for reference but are no longer used







# Create a LangGraph workflow for the anomaly detection pipeline
# This pipeline intelligently routes based on data characteristics and available heuristics
def create_anomaly_pipeline():
    # This function is now handled by the OrchestrationAgent
    # Keeping it here for backward compatibility but it's deprecated
    print("[DEPRECATED] create_anomaly_pipeline() is deprecated. Use OrchestrationAgent.create_anomaly_pipeline() instead.")
    orchestrator = OrchestrationAgent()
    return orchestrator.create_anomaly_pipeline()

# Create a LangGraph workflow for the root cause analysis pipeline
def create_rca_pipeline():
    """Create the root cause analysis pipeline"""
    # This function is now handled by the OrchestrationAgent
    # Keeping it here for backward compatibility but it's deprecated
    print("[DEPRECATED] create_rca_pipeline() is deprecated. Use OrchestrationAgent.create_rca_pipeline() instead.")
    orchestrator = OrchestrationAgent()
    return orchestrator.create_rca_pipeline()

def main():
    # Initialize agents
    orchestrator = OrchestrationAgent()
    
    # Create the pipelines
    anomaly_pipeline = orchestrator.create_anomaly_pipeline()
    rca_pipeline = orchestrator.create_rca_pipeline()

    # Define the input state for anomaly detection
    initial_state = AnomalyPipelineState(
        df=None,
        filename="hybrid-route-data",
        clean_df=None,        
        schema_id=None,
        validated_df=None, 
        anomaly_df=None,
        heuristic=None,
        agreement=None,
        use_heuristic=None,
        rule_applied=None,
        evaluated=None,
        skip_llm_validation=None,
        skip_ml_detection=None,
        log_structure=None,
        early_heuristic=None
    )
    
    # Run the anomaly detection pipeline
    print(f"[START:ANOMALY_PIPELINE] Beginning anomaly detection workflow")
    anomaly_result = anomaly_pipeline.invoke(initial_state)
    print(f"[END:ANOMALY_PIPELINE] Anomaly detection workflow completed\n\n\n")


    # Define the RCA pipeline state
    rca_state = RCAPipelineState(
        anomaly_df=None,  # Will be loaded from file
        rca_results=None,
        filename=initial_state["filename"],  # Use same filename
        evaluated=False,
        rca_summary=None
    )

    # Now run the RCA pipeline on the results
    print(f"[START:RCA_PIPELINE] Beginning root cause analysis workflow")
    rca_result = rca_pipeline.invoke(rca_state)
    print(f"[END:RCA_PIPELINE] Root cause analysis workflow completed")
    
    # Print final summary
    if rca_result.get("rca_summary"):
        print(f"[FINAL:SUMMARY] {rca_result['rca_summary']}")


if __name__ == "__main__":
    main()