import os
import datetime
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard, Callback
from base.base_train import BaseTrain

class CheckpointManagerCallback(Callback):
    def __init__(self, checkpoint_dir, max_to_keep=5):
        super().__init__()
        self.checkpoint_dir = checkpoint_dir
        self.max_to_keep = max_to_keep

    def on_epoch_end(self, epoch, logs=None):
        # Get list of checkpoint files
        checkpoints = [f for f in os.listdir(self.checkpoint_dir) if f.endswith('.keras')]
        checkpoints.sort(key=lambda x: os.path.getmtime(os.path.join(self.checkpoint_dir, x)), reverse=True)

        # Remove old checkpoints
        for checkpoint in checkpoints[self.max_to_keep:]:
            os.remove(os.path.join(self.checkpoint_dir, checkpoint))

class ModelTrainer(BaseTrain):
    def __init__(self, model, data_train, data_validate, config):
        super().__init__(model, data_train, data_validate, config)
        self.callbacks = self.init_callbacks()

    def init_callbacks(self):
        callbacks = []

        # Model Checkpoint
        checkpoint_filepath = os.path.join(
            self.config.callbacks.checkpoint_dir,
            f"checkpoint/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}/{self.config.exp.name}" + "-{epoch:02d}-{val_loss:.4f}.keras"
        )
        callbacks.append(
            ModelCheckpoint(
                filepath=checkpoint_filepath,
                monitor=self.config.callbacks.checkpoint_monitor,
                mode=self.config.callbacks.checkpoint_mode,
                save_best_only=self.config.callbacks.checkpoint_save_best_only,
                verbose=self.config.callbacks.checkpoint_verbose,
                save_weights_only=False
            )
        )

        # Checkpoint Manager Callback
        callbacks.append(
            CheckpointManagerCallback(
                checkpoint_dir=self.config.callbacks.checkpoint_dir,
                max_to_keep=5
            )
        )

        # Early Stopping
        callbacks.append(
            EarlyStopping(
                patience=self.config.callbacks.ESPatience,
                monitor="val_loss"
            )
        )

        # Reduce LR On Plateau
        callbacks.append(
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.1,
                patience=self.config.callbacks.lrSPatience,
                min_lr=self.config.callbacks.lrSmin_lr,
            )
        )

        # TensorBoard
        callbacks.append(
            TensorBoard(
                log_dir= os.path.join(
            self.config.callbacks.checkpoint_dir,
            f"logs/fit/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}/"
            ) ,
                histogram_freq=1
            )
        )

        return callbacks

    def train(self):
        return self.model.fit(
            self.train_data,
            validation_data=self.val_data,
            epochs=self.config.trainer.EPOCHS,
            callbacks=self.callbacks,
        )


