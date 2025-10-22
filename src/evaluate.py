import os
import glob
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import kagglehub

from model.model import LightweightVideoViT
from data_loader.data_loader import build_dataframe, create_dataset, process_video, create_3d_patches


#find_best_model

def find_best_model(checkpoint_dir):
    # Find all .keras files in the checkpoint directory
    model_files = glob.glob(os.path.join(checkpoint_dir, '**', '*.keras'), recursive=True)

    # Sort the files by validation loss (assuming the filename includes the val_loss)
    model_files.sort(key=lambda x: float(x.split('-')[-1].replace('.keras', '')))

    # Return the path of the best model (lowest val_loss)
    return model_files[0] if model_files else None


#visualize the patterns learned by your LightweightVideoViT model

def visualize_patch_embeddings(model):
    patch_embed_weights = model.patch_embed.proj.get_weights()[0]
    print("Patch embed weights shape:", patch_embed_weights.shape)

    num_filters = min(16, patch_embed_weights.shape[-1])
    rows = int(np.ceil(np.sqrt(num_filters)))
    cols = int(np.ceil(num_filters / rows))

    fig, axes = plt.subplots(rows, cols, figsize=(16, 16))
    for i, ax in enumerate(axes.flat):
        if i < num_filters:
            # Average over the first (temporal) and last (channel) dimensions
            avg_filter = patch_embed_weights[:, :, :, :, i].mean(axis=(0, 3))
            ax.imshow(avg_filter, cmap='viridis')
            ax.set_title(f'Filter {i+1}')
        ax.axis('off')
    plt.tight_layout()
    plt.show()





if __name__ == "__main__":
    
    CLASSES = 2
    NUM_FRAMES = 8 #16
    N_HEADS = 6 #3
    CHANNELS = 3
    DROPOUT = 0.1
    IMG_SIZE = 224
    # Try smaller values ​​like 8, 4, or even (1)
    BATCH_SIZE = 16
    PATCH_SIZE = 16
    EMBED_SIZE = 384 #198
    MLP_RATIO =  4
    ENCODER_BLOCKS = 8 #5

    SEED = 42
    AUTOTUNE = True



    # Specify the path to your checkpoint directory
    checkpoint_dir = '/media/xenia/WD3TB/Baixades/Checkpoints/Transformer_for_video_classification_v14_Train_DataAugmentation_v2/checkpoint/'


        
    # Download latest version
    #export KAGGLEHUB_CACHE=/path/to/your/preferred/directory
    #export KAGGLEHUB_CACHE=/media/xenia/WD3TB/Baixades/Datasets    
        

    # Download latest version
    path = kagglehub.dataset_download("mohamedmustafa/real-life-violence-situations-dataset")

    path=path + "/"+"Real Life Violence Dataset"
    print("Path to dataset files:", path)


    # Build Dataset
    train, validation, test = build_dataframe(path=path, seed=42)

    video_paths = test['Video_Path'].tolist()
    labels = test['Label'].tolist()

    for index, (video_path, label) in enumerate(zip(video_paths, labels)):
        print(f"({index}): Processing video: {video_path} - Label: {label}")


    print(f"({0}): Processing video: {video_paths[0]} - Label: {labels[0]}")
    print(f"({3}): Processing video: {video_paths[3]} - Label: {labels[3]}")



    # Process the video
    frames = process_video(video_paths[0], num_frames=NUM_FRAMES, frame_size=(IMG_SIZE, IMG_SIZE))
    print(f"frames.shape : {frames.shape}")

    # Create 3D patches
    patches = create_3d_patches(frames)
    print(f"patches.shape : {patches.shape}")



    #Violence

    # Process the video
    frames = process_video(video_paths[0], num_frames=NUM_FRAMES, frame_size=(IMG_SIZE, IMG_SIZE))
    print(f"frames.shape : {frames.shape}")

    # Create 3D patches
    patches = create_3d_patches(frames)
    print(f"patches.shape : {patches.shape}")


    # Find the best model
    best_model_path = find_best_model(checkpoint_dir)

    if best_model_path:
        # Load the best model

        custom_objects = {
          "LightweightVideoViT": LightweightVideoViT,
          "PatchEmbed3D": PatchEmbed3D,
          "Block": Block
        }


        # Load your trained model
        # loaded_model should be your trained LightweightVideoViT model
        loaded_model = tf.keras.models.load_model(best_model_path, custom_objects=custom_objects)
        print(f"Loaded model from {best_model_path}")


        # Now you can use the loaded_model for inference
        # For example:
        # predictions = loaded_model.predict(input_data)
        
        # Perform inference
        predictions = loaded_model.predict(patches)

        # Get the class label (Violent or NonViolent)
        class_labels = ['NonViolent', 'Violence']
        predicted_class = class_labels[np.argmax(predictions[0])]
        print(f"Predicted class: {predicted_class}")
        print(f"Actual label: {label}")
        print(f"Prediction accuracy: {'Correct' if predicted_class == label else 'Incorrect'}")
        print("-" * 50)



        #NonViolent

        # Process the video
        frames = process_video(video_paths[3], num_frames=NUM_FRAMES, frame_size=(IMG_SIZE, IMG_SIZE))
        print(f"frames.shape : {frames.shape}")

        # Create 3D patches
        patches = create_3d_patches(frames)
        print(f"patches.shape : {patches.shape}")

        # Perform inference
        predictions = loaded_model.predict(patches)

        # Get the class label (Violent or NonViolent)
        class_labels = ['NonViolent', 'Violence']
        predicted_class = class_labels[np.argmax(predictions[0])]
        print(f"Predicted class: {predicted_class}")
        print(f"Actual label: {label}")
        print(f"Prediction accuracy: {'Correct' if predicted_class == label else 'Incorrect'}")
        print("-" * 50)


        # Visualize patch embeddings
        visualize_patch_embeddings(loaded_model)

        # Visualize positional embeddings
        visualize_positional_embeddings(loaded_model)


    else:
        print("No saved model found.")
        
        
