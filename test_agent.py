"""
Test script for DQN Agent.
Tests agent initialization and basic functionality.
"""

import numpy as np
from dqn_agent import DQNAgent
from config import IMG_WIDTH, IMG_HEIGHT

def test_agent_initialization():
    """Test that the agent can be initialized."""
    print("=" * 50)
    print("Testing DQN Agent Initialization")
    print("=" * 50)
    
    try:
        agent = DQNAgent()
        print("✓ Agent initialized successfully")
        return agent
    except Exception as e:
        print(f"✗ Agent initialization failed: {e}")
        return None


def test_model_creation(agent):
    """Test that the model was created correctly."""
    print("\n" + "=" * 50)
    print("Testing Model Creation")
    print("=" * 50)
    
    if agent is None:
        print("✗ Cannot test model - agent not initialized")
        return False
    
    try:
        # Check that model exists
        assert agent.model is not None, "Model is None"
        print("✓ Main model exists")
        
        # Check that target model exists
        assert agent.target_model is not None, "Target model is None"
        print("✓ Target model exists")
        
        # Check model input shape
        input_shape = agent.model.input_shape
        expected_shape = (None, IMG_HEIGHT, IMG_WIDTH, 3)
        assert input_shape == expected_shape, f"Input shape {input_shape} != {expected_shape}"
        print(f"✓ Model input shape correct: {input_shape}")
        
        # Check model output shape
        output_shape = agent.model.output_shape
        expected_output = (None, 3)
        assert output_shape == expected_output, f"Output shape {output_shape} != {expected_output}"
        print(f"✓ Model output shape correct: {output_shape} (3 actions)")
        
        return True
    except Exception as e:
        print(f"✗ Model test failed: {e}")
        return False


def test_prediction(agent):
    """Test that the agent can make predictions."""
    print("\n" + "=" * 50)
    print("Testing Predictions")
    print("=" * 50)
    
    if agent is None:
        print("✗ Cannot test predictions - agent not initialized")
        return False
    
    try:
        # Create a dummy state (random image)
        dummy_state = np.random.randint(0, 255, (IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
        print(f"Created dummy state with shape: {dummy_state.shape}")
        
        # Get Q values
        q_values = agent.get_qs(dummy_state)
        print(f"✓ Q values obtained: {q_values}")
        
        # Check Q values shape
        assert len(q_values) == 3, f"Expected 3 Q values, got {len(q_values)}"
        print("✓ Q values shape correct (3 actions)")
        
        # Get best action
        best_action = np.argmax(q_values)
        action_names = {0: "LEFT", 1: "STRAIGHT", 2: "RIGHT"}
        print(f"✓ Best action: {best_action} ({action_names[best_action]})")
        
        return True
    except Exception as e:
        print(f"✗ Prediction test failed: {e}")
        return False


def test_replay_memory(agent):
    """Test replay memory functionality."""
    print("\n" + "=" * 50)
    print("Testing Replay Memory")
    print("=" * 50)
    
    if agent is None:
        print("✗ Cannot test replay memory - agent not initialized")
        return False
    
    try:
        # Create dummy transitions
        for i in range(5):
            state = np.random.randint(0, 255, (IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
            action = np.random.randint(0, 3)
            reward = np.random.randint(-10, 10)
            new_state = np.random.randint(0, 255, (IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
            done = False
            
            transition = (state, action, reward, new_state, done)
            agent.update_replay_memory(transition)
        
        print(f"✓ Added 5 transitions to replay memory")
        print(f"✓ Replay memory size: {len(agent.replay_memory)}")
        
        return True
    except Exception as e:
        print(f"✗ Replay memory test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 50)
    print("DQN AGENT TEST SUITE")
    print("=" * 50)
    print("\nThis will test the DQN agent initialization and basic functionality.")
    print("Note: Training functionality will be tested in the full training script.\n")
    
    # Run tests
    agent = test_agent_initialization()
    model_ok = test_model_creation(agent)
    prediction_ok = test_prediction(agent)
    memory_ok = test_replay_memory(agent)
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    print(f"Agent Initialization: {'✓ PASS' if agent is not None else '✗ FAIL'}")
    print(f"Model Creation:       {'✓ PASS' if model_ok else '✗ FAIL'}")
    print(f"Predictions:          {'✓ PASS' if prediction_ok else '✗ FAIL'}")
    print(f"Replay Memory:        {'✓ PASS' if memory_ok else '✗ FAIL'}")
    
    all_passed = agent is not None and model_ok and prediction_ok and memory_ok
    
    if all_passed:
        print("\n✓ All tests passed! Agent is ready to train.")
    else:
        print("\n✗ Some tests failed. Check errors above.")
    
    print("=" * 50)


if __name__ == "__main__":
    main()
