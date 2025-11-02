# 🚗 AutoAgent - Autonomous Self-Driving Vehicle with Deep Reinforcement Learning

A Deep Q-Network (DQN) based reinforcement learning project for training autonomous vehicles in the CARLA simulator. The agent learns to drive by interacting with the environment and receiving rewards based on driving performance.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Training Results](#training-results)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## 🎯 Overview

AutoAgent implements a reinforcement learning agent that learns to drive autonomously in the CARLA simulation environment. The agent uses camera images and vehicle speed as observations to make driving decisions (straight, left, right).

### Key Technologies
- **CARLA Simulator**: Realistic driving simulation environment
- **Deep Q-Network (DQN)**: Off-policy RL algorithm with experience replay
- **TensorFlow/Keras**: Deep learning framework
- **OpenCV**: Image processing

## ✨ Features

- **Two CNN Architectures**:
  - Xception-based model (~23M parameters)
  - Lightweight 64x3 CNN with speed input (~3M parameters) - **Recommended**
  
- **Advanced RL Techniques**:
  - Experience replay memory (5000 transitions)
  - Target network updates
  - Epsilon-greedy exploration strategy
  - Custom reward shaping
  
- **Training Features**:
  - Multi-threaded training loop
  - TensorBoard integration for visualization
  - Automatic model checkpointing
  - GPU memory optimization
  
- **Visualization**:
  - Real-time camera preview
  - TensorBoard training metrics
  - Play mode for trained models

## 🏗️ Architecture

### Environment (`carla_env.py`)
- **Observation Space**: RGB camera (640x480) + vehicle speed (km/h)
- **Action Space**: 3 discrete actions
  - 0: Straight
  - 1: Turn Left
  - 2: Turn Right
- **Reward Function**:
  - +1: Good driving (speed ≥ 20 km/h)
  - -1: Slow driving (speed < 20 km/h)
  - -1: Collision
- **Episode**: 10 seconds per episode

### DQN Agent (64x3 CNN - Recommended)
```
Image Input (480x640x3) ──┐
                          ├──> CNN (64x3) ──> Flatten ──┐
Speed Input (1) ──────────┘                              ├──> Dense(64) ──> Output(3)
```

**Architecture Details**:
- 3x Conv2D layers (64 filters, 3x3 kernels)
- Average pooling between layers
- Speed concatenated with image features
- 3 output neurons (Q-values for each action)

### Training Algorithm
1. **Experience Collection**: Agent interacts with environment
2. **Replay Memory**: Store transitions (state, action, reward, next_state, done)
3. **Mini-batch Training**: Sample random batches from memory
4. **Q-Value Update**: Q(s,a) = r + γ × max Q(s',a')
5. **Target Network**: Updated every 5 episodes for stability

## 📦 Installation

### Prerequisites
- Python 3.7+
- CARLA Simulator (0.9.x)
- NVIDIA GPU (recommended for training)

### Step 1: Install CARLA
Download and install CARLA from [official website](https://carla.org/):
```bash
# Start CARLA server
cd /path/to/CARLA
./CarlaUE4.sh
```

### Step 2: Clone Repository
```bash
cd /path/to/AutoAgent
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure CARLA Path
Ensure the CARLA `.egg` file path is correctly set in the scripts, or add it to your Python path:
```bash
export PYTHONPATH=$PYTHONPATH:/path/to/CARLA/PythonAPI/carla/dist/carla-*-py3.*-linux-x86_64.egg
```

## 🚀 Usage

### Training

#### Train with 64x3 CNN (Recommended)
```bash
python train_64x3.py
```

#### Train with Xception
```bash
python train.py
```

**Training Parameters** (in `config.py`):
- Episodes: 100 (default)
- Epsilon: 1.0 → 0.001 (decay: 0.95)
- Replay memory: 5000 transitions
- Batch size: 16

### Testing/Playing

#### Test 64x3 CNN Model
```bash
python play_64x3.py
```

#### Test Xception Model
```bash
python play.py
```

The play scripts will automatically load the latest trained model or you can specify a model path in the script.

### Monitoring Training

View training progress with TensorBoard:
```bash
tensorboard --logdir=logs/
```

Open browser and navigate to `http://localhost:6006`

## ⚙️ Configuration

Edit `config.py` to customize:

### Display Settings
```python
SHOW_PREVIEW = False  # Show camera preview during training
```

### Camera Settings
```python
IMG_WIDTH = 640
IMG_HEIGHT = 480
CAMERA_FOV = 110
```

### Episode Settings
```python
SECONDS_PER_EPISODE = 10
```

### Reward Settings
```python
MIN_REWARD_SPEED = 20  # km/h
REWARD_GOOD = 1
REWARD_SLOW = -1
REWARD_COLLISION = -1
```

### Training Hyperparameters
```python
EPISODES = 100
REPLAY_MEMORY_SIZE = 5_000
MINIBATCH_SIZE = 16
DISCOUNT = 0.99
EPSILON_DECAY = 0.95
```

## 📁 Project Structure

```
AutoAgent/
├── carla_env.py              # CARLA environment wrapper
├── config.py                 # Configuration settings
├── dqn_agent.py             # DQN agent (Xception)
├── dqn_agent_64x3.py        # DQN agent (64x3 CNN) - Recommended
├── train.py                 # Training script (Xception)
├── train_64x3.py            # Training script (64x3 CNN)
├── play.py                  # Test script (Xception)
├── play_64x3.py             # Test script (64x3 CNN)
├── test_agent.py            # Agent testing utilities
├── test_env.py              # Environment testing utilities
├── control_camera_sensor.py # Camera control utilities
├── requirements.txt         # Python dependencies
├── models/                  # Saved models (created during training)
├── logs/                    # TensorBoard logs (created during training)
└── README.md               # This file
```

## 📊 Training Results

### Model Naming Convention
Models are saved with performance metrics:
```
64x3____15.00max__-20.50avg__-71.00min__1761806129.keras
         ↑          ↑           ↑            ↑
      Max Reward  Avg Reward  Min Reward  Timestamp
```

### Expected Performance
- **Early Training** (Episodes 1-20): Random exploration, negative rewards
- **Mid Training** (Episodes 20-60): Learning basic driving, improving rewards
- **Late Training** (Episodes 60+): Refined driving behavior, consistent positive rewards

### Tips for Better Results
1. **Longer Training**: Train for 500-1000+ episodes for best results
2. **Epsilon Decay**: Use slower decay (0.9975) for more exploration
3. **Reward Tuning**: Adjust reward values in `config.py`
4. **Architecture**: 64x3 CNN generally performs better than Xception for this task

## 🔧 Troubleshooting

### CARLA Connection Issues
```
Error: Failed to connect to CARLA server
```
**Solution**: Ensure CARLA server is running before starting training
```bash
cd /path/to/CARLA
./CarlaUE4.sh
```

### GPU Memory Issues
```
Error: OOM when allocating tensor
```
**Solution**: Reduce batch size in `config.py` or enable memory growth:
```python
tf.config.experimental.set_memory_growth(gpu, True)
```

### Import Errors
```
ModuleNotFoundError: No module named 'carla'
```
**Solution**: Check CARLA `.egg` file path in scripts or add to PYTHONPATH

### Spawn Failures
```
RuntimeError: Failed to spawn vehicle
```
**Solution**: The script has retry logic, but if persistent:
- Restart CARLA server
- Ensure map has valid spawn points
- Check CARLA server logs

## 📈 Future Improvements

- [ ] Add support for multiple cameras (rear, side views)
- [ ] Implement lane detection and following
- [ ] Add traffic light recognition
- [ ] Multi-agent training scenarios
- [ ] A3C or PPO algorithms
- [ ] Transfer learning from simulation to real world

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Better reward functions
- Additional sensors (LIDAR, radar)
- More complex environments
- Curriculum learning strategies

## 📝 Notes

- Training can take several hours to days depending on episode count
- GPU is highly recommended for training
- Models are saved when minimum reward threshold is met
- Press Ctrl+C to stop training early

## 📄 License

This project is provided as-is for educational and research purposes.

---

**Built with ❤️ using CARLA and TensorFlow**

For questions or issues, please open an issue in the repository.
