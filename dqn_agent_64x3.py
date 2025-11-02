"""
DQN (Deep Q-Network) Agent with 64x3 CNN Architecture - IMPROVED VERSION
Part 6: Implements lessons learned from long-term training
- Simpler 64x3 CNN instead of Xception (avoids overfitting)
- Speed input integrated into the network
- Better suited for reinforcement learning (3M params vs 23M)
"""

import random
import time
import numpy as np
from collections import deque
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Conv2D, Activation, AveragePooling2D, Flatten, 
    Dense, Concatenate, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import TensorBoard

# Import configuration
from config import (
    IMG_WIDTH, IMG_HEIGHT,
    REPLAY_MEMORY_SIZE, MIN_REPLAY_MEMORY_SIZE,
    MINIBATCH_SIZE, PREDICTION_BATCH_SIZE, TRAINING_BATCH_SIZE,
    UPDATE_TARGET_EVERY, MODEL_NAME,
    DISCOUNT, EPSILON_INITIAL, DEBUG
)


class ModifiedTensorBoard(TensorBoard):
    """
    Modified TensorBoard callback to control logging frequency.
    Overrides default behavior to log per episode rather than per batch.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.step = 1
        self.writer = None
        self._log_write_dir = None

    def set_model(self, model):
        """Set the model and initialize writer."""
        super().set_model(model)
        
        if self.writer is None:
            self.writer = tf.summary.create_file_writer(self.log_dir)
            self._log_write_dir = self.log_dir

    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        self.update_stats(**logs)

    def on_batch_end(self, batch, logs=None):
        """Override to prevent per-batch logging."""
        pass

    def on_train_end(self, _):
        """Override to prevent default logging at training end."""
        pass

    def on_train_begin(self, logs=None):
        """Override to prevent issues with _train_step attribute."""
        pass

    def update_stats(self, **stats):
        """Manually update TensorBoard stats."""
        if self.writer is None:
            self.writer = tf.summary.create_file_writer(self.log_dir)
            
        with self.writer.as_default():
            for key, value in stats.items():
                tf.summary.scalar(key, value, step=self.step)
            self.writer.flush()


def create_64x3_cnn_base(input_shape):
    """
    Create a 64x3 CNN base model.
    This is much simpler than Xception and better suited for RL.
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        
    Returns:
        Tuple of (input_layer, output_layer)
    """
    model = Sequential()

    # First convolutional block
    model.add(Conv2D(64, (3, 3), input_shape=input_shape, padding='same'))
    model.add(Activation('relu'))
    model.add(AveragePooling2D(pool_size=(5, 5), strides=(3, 3), padding='same'))

    # Second convolutional block
    model.add(Conv2D(64, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(AveragePooling2D(pool_size=(5, 5), strides=(3, 3), padding='same'))

    # Third convolutional block
    model.add(Conv2D(64, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(AveragePooling2D(pool_size=(5, 5), strides=(3, 3), padding='same'))

    # Flatten
    model.add(Flatten())

    return model.input, model.output


class DQNAgent:
    """
    Deep Q-Network agent for reinforcement learning.
    Uses a simpler 64x3 CNN architecture with speed input.
    """

    def __init__(self):
        """Initialize the DQN agent with model, replay memory, and training parameters."""
        
        # Store model name
        self.MODEL_NAME = MODEL_NAME
        
        # Main model - gets trained every step
        self.model = self.create_model()
        
        # Target model - used for predictions, updated every N steps
        self.target_model = self.create_model()
        self.target_model.set_weights(self.model.get_weights())

        # Replay memory for experience replay
        self.replay_memory = deque(maxlen=REPLAY_MEMORY_SIZE)

        # TensorBoard for visualization
        self.tensorboard = ModifiedTensorBoard(log_dir=f"logs/{MODEL_NAME}-{int(time.time())}")
        
        # Counter for target network updates
        self.target_update_counter = 0
        
        # Track when we last logged
        self.last_logged_episode = 0
        
        # Training state
        self.training_initialized = False
        self.terminate = False
        
        if DEBUG:
            print("DQN Agent initialized with 64x3 CNN architecture")

    def create_model(self):
        """
        Create the neural network model with 64x3 CNN + speed input.
        This architecture is much simpler than Xception (3M vs 23M parameters)
        and better suited for reinforcement learning.
        
        Returns:
            Compiled Keras model
        """
        # Image input
        image_input = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='image')
        
        # Speed input (single value)
        speed_input = Input(shape=(1,), name='speed')
        
        # Get CNN base output
        cnn_input, cnn_output = create_64x3_cnn_base((IMG_HEIGHT, IMG_WIDTH, 3))
        cnn_model = Model(inputs=cnn_input, outputs=cnn_output)
        
        # Process image through CNN
        image_features = cnn_model(image_input)
        
        # Concatenate image features with speed
        combined = Concatenate()([image_features, speed_input])
        
        # Add dense layer
        x = Dense(64, activation='relu')(combined)
        
        # Output layer: 3 neurons for 3 possible actions (left, straight, right)
        predictions = Dense(3, activation="linear")(x)
        
        # Create final model with dual inputs
        model = Model(inputs=[image_input, speed_input], outputs=predictions)
        
        # Compile model with legacy optimizer for compatibility
        try:
            from tensorflow.keras.optimizers.legacy import Adam as LegacyAdam
            optimizer = LegacyAdam(learning_rate=0.001)
        except ImportError:
            # Fallback for older TensorFlow versions
            optimizer = Adam(learning_rate=0.001)
        
        model.compile(
            loss="mse",
            optimizer=optimizer,
            metrics=["accuracy"]
        )
        
        if DEBUG:
            print("Model created successfully with 64x3 CNN + Speed Input")
            print(f"Total parameters: {model.count_params():,}")
            model.summary()
        
        return model

    def update_replay_memory(self, transition):
        """
        Add a transition to replay memory.
        
        Args:
            transition: Tuple of (current_state, action, reward, new_state, done)
                       where state is now (image, speed)
        """
        self.replay_memory.append(transition)

    def train(self):
        """
        Train the model using random samples from replay memory.
        Implements experience replay and target network updates.
        """
        # Only train if we have enough samples in replay memory
        if len(self.replay_memory) < MIN_REPLAY_MEMORY_SIZE:
            return

        try:
            # Get a random minibatch from replay memory
            minibatch = random.sample(self.replay_memory, MINIBATCH_SIZE)

            # Extract states (image, speed) from minibatch
            current_images = np.array([transition[0][0] for transition in minibatch]) / 255
            current_speeds = np.array([transition[0][1] for transition in minibatch]).reshape(-1, 1)

            # Get Q values for current states
            current_qs_list = self.model.predict(
                [current_images, current_speeds], 
                batch_size=PREDICTION_BATCH_SIZE,
                verbose=0
            )

            # Extract new states from minibatch
            new_images = np.array([transition[3][0] for transition in minibatch]) / 255
            new_speeds = np.array([transition[3][1] for transition in minibatch]).reshape(-1, 1)
            
            # Get Q values for new states from target model
            future_qs_list = self.target_model.predict(
                [new_images, new_speeds], 
                batch_size=PREDICTION_BATCH_SIZE,
                verbose=0
            )

            # Prepare training data
            X_images = []
            X_speeds = []
            y = []  # Q values

            # Loop through minibatch
            for index, (current_state, action, reward, new_state, done) in enumerate(minibatch):
                
                # If not done, calculate new Q value
                if not done:
                    max_future_q = np.max(future_qs_list[index])
                    new_q = reward + DISCOUNT * max_future_q
                else:
                    # If done, Q value is just the reward
                    new_q = reward

                # Update Q value for taken action
                current_qs = current_qs_list[index]
                current_qs[action] = new_q

                # Append to training data
                X_images.append(current_state[0])
                X_speeds.append(current_state[1])
                y.append(current_qs)

            # Determine if we should log this step
            log_this_step = False
            if self.tensorboard.step > self.last_logged_episode:
                log_this_step = True
                self.last_logged_episode = self.tensorboard.step

            # Fit model with training data
            self.model.fit(
                [np.array(X_images) / 255, np.array(X_speeds).reshape(-1, 1)],
                np.array(y),
                batch_size=TRAINING_BATCH_SIZE,
                verbose=0,
                shuffle=False,
                callbacks=[self.tensorboard] if log_this_step else None
            )

            # Update target network counter
            if log_this_step:
                self.target_update_counter += 1

            # Update target model if it's time
            if self.target_update_counter > UPDATE_TARGET_EVERY:
                self.target_model.set_weights(self.model.get_weights())
                self.target_update_counter = 0
                
                if DEBUG:
                    print("Target model updated")
                    
        except (TypeError, ValueError) as e:
            # Handle prediction errors gracefully (model might not be ready yet)
            if DEBUG:
                print(f"Training skipped due to error: {e}")
            time.sleep(0.1)
            return

    def get_qs(self, state):
        """
        Get Q values for a given state.
        
        Args:
            state: Tuple of (image, speed)
            
        Returns:
            Array of Q values for each action
        """
        image, speed = state
        return self.model.predict(
            [np.array(image).reshape(-1, *image.shape) / 255, np.array([[speed]])],
            verbose=0
        )[0]

    def train_in_loop(self):
        """
        Training loop that runs in a separate thread.
        Continuously trains the model while episodes are running.
        """
        X = np.random.uniform(size=(1, IMG_HEIGHT, IMG_WIDTH, 3)).astype(np.float32)
        y = np.random.uniform(size=(1, 3)).astype(np.float32)
        speed = np.array([[0.0]])  # Shape (1, 1) for consistency
        
        # Initialize the model
        self.model.fit([X, speed], y, verbose=0, batch_size=1)

        self.training_initialized = True

        # Training loop
        while True:
            if self.terminate:
                return
            self.train()
            time.sleep(0.01)
