import datetime
from dotmap import DotMap
import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard, Callback
import kagglehub
from dotmap import DotMap
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

from model.model import LightweightVideoViT
from data_loader.data_loader import build_dataframe, create_dataset
from trainer.trainer import ModelTrainer



def visualize_predictions(model, dataset, num_samples=5):
	for x, y in dataset.take(num_samples):
		prediction = model.predict(x)
		predicted_class = np.argmax(prediction, axis=1)
		true_class = y.numpy()

		print(f"True Class: {true_class}, Predicted Class: {predicted_class}")
		# Here you can add code to display the video if necessary


if __name__ == "__main__":
	
	CLASSES = 2
	NUM_FRAMES = 8 #16
	N_HEADS = 6 #3
	CHANNELS = 3
	DROPOUT = 0.1
	IMG_SIZE = 224
	#Try smaller values ​​like 8, 4, or even (1)
	BATCH_SIZE = 16
	PATCH_SIZE = 16
	EMBED_SIZE = 384 #198
	MLP_RATIO =  4
	ENCODER_BLOCKS = 8 #5

	SEED = 42
	AUTOTUNE = True
	
	
	# Build Model
	vit_model = LightweightVideoViT(
		num_frames=NUM_FRAMES,
		img_size=IMG_SIZE,
		patch_size=PATCH_SIZE,
		num_classes=CLASSES,
		embed_dim=EMBED_SIZE,
		depth=ENCODER_BLOCKS,
		num_heads=N_HEADS,
		mlp_ratio=MLP_RATIO,
		dropout=DROPOUT,
	)

	
	
		
	
	#https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset
	
	# Download latest version
	#export KAGGLEHUB_CACHE=/path/to/your/preferred/directory
	#export KAGGLEHUB_CACHE=/media/xenia/WD3TB/Baixades/Datasets
	path = kagglehub.dataset_download("mohamedmustafa/real-life-violence-situations-dataset")
	path=path + "/"+"Real Life Violence Dataset"
	print("Path to dataset files:", path)
	
	# Build Dataset
	train, validation, test = build_dataframe(path=path, seed=42)
	
	# Create datasets for training, validation and testing
	train_dataset = create_dataset(
		train['Video_Path'].tolist(),
		train['Label'].tolist(),
		num_frames=NUM_FRAMES,
		frame_size=(224, 224),
		patch_size=(2, 16, 16),
		batch_size=BATCH_SIZE,
		augment=True  # Apply augmentation only to the training set
	)

	val_dataset = create_dataset(
		validation['Video_Path'].tolist(),
		validation['Label'].tolist(),
		num_frames=NUM_FRAMES,
		frame_size=(224, 224),
		patch_size=(2, 16, 16),
		batch_size=BATCH_SIZE,
		augment=False  # Do not apply augmentation to the validation set
	)

	test_dataset = create_dataset(
		test['Video_Path'].tolist(),
		test['Label'].tolist(),
		num_frames=NUM_FRAMES,
		frame_size=(224, 224),
		patch_size=(2, 16, 16),
		batch_size=BATCH_SIZE,
		augment=False  # Do not apply augmentation to the test set
	)
	
	TRAIN_CONFIG = {
		"exp": {"name": "Experiment 1"},
		"trainer": {
			  "name": "trainer.ModelTrainer",
			  "EPOCHS": 100,
			  "verbose_training": False,
			  "save_pickle": True,
		},
		"callbacks": {
			  "checkpoint_dir": "/media/xenia/WD3TB/Baixades/Checkpoints/Transformer_for_video_classification_v14_Train_DataAugmentation_v2/",
			  "checkpoint_monitor": "val_loss",
			  "checkpoint_mode": "min",
			  "checkpoint_save_best_only": True,
			  "checkpoint_save_weights_only": False,
			  "checkpoint_verbose": 1,
			  "ESPatience": 5,
			  "lrSPatience": 3,
			  "lrSmin_lr": 1e-6,
		},
	}

		
	TRAIN_CONFIG = DotMap(TRAIN_CONFIG)

		
		
	vit_model.compile(
		loss="sparse_categorical_crossentropy",  # Use this for integer labels
		optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
		metrics=["accuracy"],
	)

	TRAINER = ModelTrainer(vit_model, train_dataset, val_dataset, TRAIN_CONFIG)
	history = TRAINER.train()

	# Loss graph
	plt.figure(figsize=(12, 4))
	plt.subplot(1, 2, 1)
	plt.plot(history.history['loss'], label='Training')
	plt.plot(history.history['val_loss'], label='Validation')
	plt.title('Model Loss')
	plt.xlabel('Epoch')
	plt.ylabel('Loss')
	plt.legend()


	# Accuracy graph
	plt.subplot(1, 2, 2)
	plt.plot(history.history['accuracy'], label='Training')
	plt.plot(history.history['val_accuracy'], label='Validation')
	plt.title('Model Accuracy')
	plt.xlabel('Època')
	plt.ylabel('Accuracy')
	plt.legend()
	  
	plt.show()
	  
	test_loss, test_accuracy = vit_model.evaluate(test_dataset)
	print(f"Test Loss: {test_loss:.4f}")
	print(f"Test Accuracy: {test_accuracy:.4f}")


	# Make predictions
	y_pred = vit_model.predict(test_dataset)
	y_pred_classes = np.argmax(y_pred, axis=1)
	y_true = np.concatenate([y for x, y in test_dataset], axis=0)

	# Create and visualize the confusion matrix
	cm = confusion_matrix(y_true, y_pred_classes)
	plt.figure(figsize=(10, 8))
	sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
	plt.title('Confusion matrix')
	plt.ylabel('True Laberl')
	plt.xlabel('Prediction Label')
	plt.show()


	visualize_predictions(vit_model, test_dataset)
	


	



