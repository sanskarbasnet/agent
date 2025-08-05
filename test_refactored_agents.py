#!/usr/bin/env python3
"""
Test script to verify the refactored agent structure works correctly.
This script tests the basic functionality of each agent without requiring actual data files.
"""

import sys
import os

# Add the current directory to the path so we can import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_preprocessing_agent():
    """Test the PreprocessingAgent initialization and basic functionality"""
    print("Testing PreprocessingAgent...")
    try:
        from preprocessing_agent import PreprocessingAgent
        
        # Test initialization
        agent = PreprocessingAgent()
        print("✓ PreprocessingAgent initialized successfully")
        
        # Test memory loading
        assert hasattr(agent, 'preprocess_memory'), "Missing preprocess_memory attribute"
        assert hasattr(agent, 'heuristic_memory'), "Missing heuristic_memory attribute"
        assert hasattr(agent, 'log_structure_memory'), "Missing log_structure_memory attribute"
        print("✓ Memory attributes present")
        
        # Test basic methods
        assert hasattr(agent, 'preprocess'), "Missing preprocess method"
        assert hasattr(agent, 'identify_log_structure'), "Missing identify_log_structure method"
        assert hasattr(agent, 'generate_comprehensive_log_level_heuristics'), "Missing generate_comprehensive_log_level_heuristics method"
        print("✓ Core methods present")
        
        print("✓ PreprocessingAgent test passed\n")
        return True
        
    except Exception as e:
        print(f"✗ PreprocessingAgent test failed: {e}")
        return False

def test_detection_agent():
    """Test the DetectionAgent initialization and basic functionality"""
    print("Testing DetectionAgent...")
    try:
        from detection_agent import DetectionAgent
        
        # Test initialization
        agent = DetectionAgent()
        print("✓ DetectionAgent initialized successfully")
        
        # Test memory loading
        assert hasattr(agent, 'hyperparam_memory'), "Missing hyperparam_memory attribute"
        print("✓ Memory attributes present")
        
        # Test basic methods
        assert hasattr(agent, 'detect_anomalies_pure_and_hybrid'), "Missing detect_anomalies_pure_and_hybrid method"
        assert hasattr(agent, 'tune_isolation_forest_unsupervised'), "Missing tune_isolation_forest_unsupervised method"
        assert hasattr(agent, 'save_results'), "Missing save_results method"
        print("✓ Core methods present")
        
        print("✓ DetectionAgent test passed\n")
        return True
        
    except Exception as e:
        print(f"✗ DetectionAgent test failed: {e}")
        return False

def test_orchestration_agent():
    """Test the OrchestrationAgent initialization and basic functionality"""
    print("Testing OrchestrationAgent...")
    try:
        from orchestration_agent import OrchestrationAgent
        
        # Test initialization
        agent = OrchestrationAgent()
        print("✓ OrchestrationAgent initialized successfully")
        
        # Test that it has the other agents
        assert hasattr(agent, 'preprocessing_agent'), "Missing preprocessing_agent"
        assert hasattr(agent, 'detection_agent'), "Missing detection_agent"
        print("✓ Sub-agents initialized")
        
        # Test pipeline creation methods
        assert hasattr(agent, 'create_anomaly_pipeline'), "Missing create_anomaly_pipeline method"
        assert hasattr(agent, 'create_rca_pipeline'), "Missing create_rca_pipeline method"
        print("✓ Pipeline creation methods present")
        
        # Test node methods
        assert hasattr(agent, 'load_data'), "Missing load_data method"
        assert hasattr(agent, 'preprocess_data'), "Missing preprocess_data method"
        assert hasattr(agent, 'analyze_log_structure'), "Missing analyze_log_structure method"
        print("✓ Node methods present")
        
        print("✓ OrchestrationAgent test passed\n")
        return True
        
    except Exception as e:
        print(f"✗ OrchestrationAgent test failed: {e}")
        return False

def test_langchain_pipeline():
    """Test the updated langchain_pipeline.py"""
    print("Testing langchain_pipeline.py...")
    try:
        from langchain_pipeline import main, create_anomaly_pipeline, create_rca_pipeline
        
        # Test that the functions exist and are callable
        assert callable(create_anomaly_pipeline), "create_anomaly_pipeline is not callable"
        assert callable(create_rca_pipeline), "create_rca_pipeline is not callable"
        print("✓ Pipeline creation functions present")
        
        # Test that main function exists
        assert callable(main), "main function is not callable"
        print("✓ Main function present")
        
        print("✓ langchain_pipeline.py test passed\n")
        return True
        
    except Exception as e:
        print(f"✗ langchain_pipeline.py test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("Testing Refactored Agent Structure")
    print("=" * 60)
    
    tests = [
        test_preprocessing_agent,
        test_detection_agent,
        test_orchestration_agent,
        test_langchain_pipeline
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("=" * 60)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The refactored agent structure is working correctly.")
        return 0
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 