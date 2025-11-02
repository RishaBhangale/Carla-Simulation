"""
Play script to visualize trained DQN agent (64x3 CNN) driving in Carla.
Loads a saved model and shows the agent in action with speed input.
"""

import glob
import os
import sys
import random
from collections import deque
import numpy as np
import cv2
import time

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla

# Import TensorFlow
import tensorflow as tf
from tensorflow.keras.models import load_model

# Import environment
from carla_env import CarEnv
from config import MEMORY_FRACTION


# ============================================================================
# CONFIGURATION - EDIT THIS
# ============================================================================

# Path to your trained model
# Set to None to automatically use the latest model
MODEL_PATH = None  # Will auto-select latest 64x3 model

# Or specify a specific model:
# MODEL_PATH = 'models/64x3__100.00max_80.00avg_50.00min__1234567890.model'

# Show preview window
SHOW_PREVIEW = True

# ============================================================================


def get_latest_model(pattern='64x3'):
    """Find the most recent model file in the models directory."""
    if not os.path.exists('models'):
        return None
    
    # Look for .keras files first, then .model files
    models = [f for f in os.listdir('models') 
              if (f.endswith('.keras') or f.endswith('.model')) and pattern in f]
    
    if not models:
        # Try any model if no 64x3 models found
        models = [f for f in os.listdir('models') 
                  if f.endswith('.keras') or f.endswith('.model')]
    
    if not models:
        return None
    
    # Sort by modification time, most recent first
    models_with_time = [(m, os.path.getmtime(os.path.join('models', m))) for m in models]
    models_with_time.sort(key=lambda x: x[1], reverse=True)
    
    return os.path.join('models', models_with_time[0][0])


if __name__ == '__main__':

    print("=" * 60)
    print("CARLA RL AGENT - PLAY MODE (64x3 CNN)")
    print("=" * 60)

    # Auto-select model if not specified
    if MODEL_PATH is None:
        MODEL_PATH = get_latest_model()
        if MODEL_PATH:
            print(f"\n✓ Auto-selected latest model: {MODEL_PATH}")
        else:
            print("\n✗ ERROR: No trained models found in models/ directory")
            print("\nPlease train a model first using: python train_64x3.py")
            sys.exit(1)

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\n✗ ERROR: Model not found at: {MODEL_PATH}")
        print("\nAvailable models:")
        if os.path.exists('models'):
            models = [f for f in os.listdir('models') if f.endswith('.model')]
            if models:
                for model in models:
                    print(f"  - models/{model}")
            else:
                print("  (none)")
        else:
            print("  (models/ directory not found)")
        
        print("\nPlease train a model first using: python train_64x3.py")
        print("Or update MODEL_PATH in this script to point to your model.")
        sys.exit(1)

    # Load the model
    print(f"\nLoading model: {MODEL_PATH}")
    try:
        # Load without compiling to avoid optimizer issues
        model = load_model(MODEL_PATH, compile=False)
        
        # Recompile with fresh optimizer
        try:
            from tensorflow.keras.optimizers.legacy import Adam as LegacyAdam
            optimizer = LegacyAdam(learning_rate=0.001)
        except ImportError:
            from tensorflow.keras.optimizers import Adam
            optimizer = Adam(learning_rate=0.001)
        
        model.compile(
            loss='mse',
            optimizer=optimizer,
            metrics=['accuracy']
        )
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"\n✗ ERROR loading model: {e}")
        print("\nTrying alternative loading method...")
        try:
            # Create a fresh model and load weights
            from dqn_agent_64x3 import DQNAgent
            print("Creating fresh model architecture...")
            agent = DQNAgent()
            
            # Try to load weights
            weights_path = MODEL_PATH.replace('.keras', '.weights.h5').replace('.model', '.weights.h5')
            if os.path.exists(weights_path):
                agent.model.load_weights(weights_path)
                model = agent.model
                print("✓ Loaded model weights successfully")
            else:
                print(f"✗ Weights file not found: {weights_path}")
                print("Please check your model files.")
                sys.exit(1)
        except Exception as e2:
            print(f"✗ Alternative loading failed: {e2}")
            sys.exit(1)

    # Create environment
    print("\nInitializing Carla environment...")
    env = CarEnv()
    print("✓ Environment ready")

    # FPS counter
    fps_counter = deque(maxlen=60)
    
    print("\n" + "=" * 60)
    print("STARTING PLAYBACK")
    print("=" * 60)
    print("\nWatch the agent drive!")
    print("Press 'Q' or Ctrl+C to quit.\n")

    try:
        while True:
            # Reset environment
            current_state = env.reset()
            env.collision_hist = []
            
            done = False
            episode_reward = 0
            episode_start = time.time()
            
            while not done:
                step_start = time.time()
                
                # Get action from model
                # State is (image, speed) for 64x3 CNN
                image, speed = current_state
                
                # Predict Q-values
                qs = model.predict([
                    np.array(image).reshape(-1, *image.shape) / 255,
                    np.array([speed])
                ], verbose=0)[0]
                
                action = np.argmax(qs)
                
                # Execute action
                new_state, reward, done, _ = env.step(action)
                episode_reward += reward
                current_state = new_state
                
                # Calculate FPS
                step_time = time.time() - step_start
                if step_time > 0:
                    fps_counter.append(1.0 / step_time)
                
                # Display info on the image if preview is enabled
                if SHOW_PREVIEW and image is not None:
                    # Create a copy to draw on
                    display_img = image.copy()
                    
                    # Add text information
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    
                    # FPS
                    avg_fps = sum(fps_counter) / len(fps_counter) if fps_counter else 0
                    cv2.putText(display_img, f'FPS: {avg_fps:.1f}', (10, 30),
                               font, 0.7, (0, 255, 0), 2)
                    
                    # Speed
                    cv2.putText(display_img, f'Speed: {speed} km/h', (10, 60),
                               font, 0.7, (0, 255, 0), 2)
                    
                    # Action
                    actions = ['STRAIGHT', 'LEFT', 'RIGHT']
                    cv2.putText(display_img, f'Action: {actions[action]}', (10, 90),
                               font, 0.7, (0, 255, 0), 2)
                    
                    # Q-values
                    cv2.putText(display_img, f'Q-values: {qs}', (10, 120),
                               font, 0.4, (0, 255, 0), 1)
                    
                    # Reward
                    cv2.putText(display_img, f'Episode Reward: {episode_reward:.1f}', (10, 150),
                               font, 0.7, (0, 255, 0), 2)
                    
                    # Show the image
                    cv2.imshow('Agent View - 64x3 CNN', display_img)
                    
                    # Check for quit
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        raise KeyboardInterrupt
            
            # Episode ended
            episode_duration = time.time() - episode_start
            print(f"Episode ended. Reward: {episode_reward:.2f}, "
                  f"Duration: {episode_duration:.1f}s, "
                  f"Collisions: {len(env.collision_hist)}")
            
            # Clean up actors
            for actor in env.actor_list:
                actor.destroy()
            
            # Short delay before next episode
            time.sleep(2)

    except KeyboardInterrupt:
        print("\n\nStopping playback...")
    finally:
        # Cleanup
        print("\nCleaning up...")
        for actor in env.actor_list:
            actor.destroy()
        cv2.destroyAllWindows()
        print("✓ Done")
