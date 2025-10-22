import os
import pandas as pd
import os.path
from pathlib import Path
import glob
import numpy as np
import tensorflow as tf
import cv2


def build_dataframe(path: str, seed : int = 42):
    """create dataframes with [video_path, label] columns from videos directory,
		split with (60, 20, 20) percentages for train , test and validation data

		Args:
			path (str): directory path

		Returns:
			pd.DataFrame: _description_
		"""
    Main_Video_Path = Path(path)
    Video_Path = list(Main_Video_Path.glob(r"*/*.mp4"))
    Video_Labels = list(map(lambda x: os.path.split(os.path.split(x)[0])[1],Video_Path))
    Video_Path_Series = pd.Series(Video_Path,name="MP4").astype(str)
    Video_Labels_Series = pd.Series(Video_Labels,name="CATEGORY")
    data = pd.concat([Video_Path_Series,Video_Labels_Series],axis=1)

	  # Create dataframe
    dataframe = (
				pd.DataFrame({"Video_Path": data['MP4'], "Label": data['CATEGORY']})
				.reset_index(drop=True)
			)

    tr, val, ts = np.split(
        dataframe.sample(frac=1, random_state=seed),
        [int(0.6 * len(dataframe)), int(0.8 * len(dataframe))],
      )

    return (
      tr.reset_index(drop=True),
      val.reset_index(drop=True),
      ts.reset_index(drop=True),
    )


def create_3d_patches(frames, patch_size=(2, 16, 16)):
    t, h, w, c = frames.shape
    pt, ph, pw = patch_size

    # Reshape to create patches
    patches = frames.reshape(t//pt, pt, h//ph, ph, w//pw, pw, c)

    # Transpose to reorganize dimensions
    patches = patches.transpose(0, 2, 4, 1, 3, 5, 6)

    # Reshape final to get (num_patches, patch_depth, patch_height, patch_width, channels)
    patches = patches.reshape(-1, pt, ph, pw, c)

    # Convert to tensor if not already
    if not tf.is_tensor(patches):
        patches = tf.convert_to_tensor(patches, dtype=tf.float32)

    return patches
	
	

def apply_augmentation(frame):
    # Rotació aleatòria
    angle = np.random.uniform(-15, 15)
    h, w = frame.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    frame = cv2.warpAffine(frame, M, (w, h))

    # Soroll gaussià
    noise = np.random.normal(0, 0.05, frame.shape).astype(np.float32)
    frame = np.clip(frame + noise, 0, 1)

    # Canvi de brillantor
    brightness = np.random.uniform(0.8, 1.2)
    frame = np.clip(frame * brightness, 0, 1)

    return frame


def process_video(video_path, num_frames=16, frame_size=(224, 224), augment=False):
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0
    while len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        frame = cv2.resize(frame, frame_size)
        frame = frame / 255.0  # Normalitza els valors dels píxels
        if augment:
            frame = apply_augmentation(frame)
        frames.append(frame)
    cap.release()

    if not frames:
        return None

    # Omple si no tenim prou frames
    while len(frames) < num_frames:
        frames.append(np.zeros_like(frames[0]))

    return np.array(frames)
	
def create_dataset(video_paths, labels, num_frames=16, frame_size=(224, 224), patch_size=(2, 16, 16), batch_size=32, augment=False):
    label_to_int = {'NonViolence': 0, 'Violence': 1}

    def generator():
        for video_path, label in zip(video_paths, labels):
            try:
                #print(f"Processing video: {video_path}")
                frames = process_video(video_path, num_frames, frame_size, augment)
                if frames is None:
                    #print(f"Skipping video {video_path} due to processing error")
                    continue
                patches = create_3d_patches(frames, patch_size)
                if isinstance(label, list):
                    label = label[0]
                int_label = label_to_int[label]
                #print(f"Successfully processed video: {video_path}")
                yield patches, int_label
            except Exception as e:
                print(f"Error processing video {video_path}: {str(e)}")
                continue

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(None, patch_size[0], patch_size[1], patch_size[2], 3), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32)
        )
    )

    dataset = dataset.cache()
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return dataset
	


