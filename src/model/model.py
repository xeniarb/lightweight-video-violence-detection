import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

@tf.keras.utils.register_keras_serializable(package="CustomLayers")
class PatchEmbed3D(tf.keras.layers.Layer):
    def __init__(self, img_size=(16, 224, 224), patch_size=(2, 16, 16), in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = list(img_size)
        self.patch_size = list(patch_size)
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.num_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1]) * (img_size[2] // patch_size[2])

        self.proj = tf.keras.layers.Conv3D(embed_dim, kernel_size=patch_size, strides=patch_size)

    def call(self, x):
        # Ensure input shape is (B, num_patches, patch_depth, patch_height, patch_width, channels)
        B, num_patches, patch_depth, patch_height, patch_width, C = tf.unstack(tf.shape(x))

        # Reshape to (B * num_patches, patch_depth, patch_height, patch_width, channels)
        x = tf.reshape(x, [B * num_patches, patch_depth, patch_height, patch_width, C])

        # Transpose to (B * num_patches, patch_height, patch_width, patch_depth, channels) for Conv3D
        x = tf.transpose(x, [0, 1, 2, 3, 4])

        x = self.proj(x)
        x = tf.reshape(x, [B, num_patches, self.proj.filters])

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
          "img_size": list(self.img_size),
          "patch_size": list(self.patch_size),
          "in_chans": self.in_chans,
          "embed_dim": self.embed_dim,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


@tf.keras.utils.register_keras_serializable(package="CustomLayers")
class Attention(keras.layers.Layer):
    def __init__(self, embed_dim, num_heads=8, qkv_bias=False, attn_drop_value=0., proj_drop_value=0.):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        self.attn_drop_value = attn_drop_value
        self.proj_drop_value = proj_drop_value



        #self.num_heads = num_heads
        #self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = keras.layers.Dense(embed_dim * 3, use_bias=qkv_bias)
        self.attn_drop = keras.layers.Dropout(attn_drop_value)
        self.proj = keras.layers.Dense(embed_dim)
        self.proj_drop = keras.layers.Dropout(proj_drop_value)

    def call(self, x):
        B, N, C = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]

        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, (B, N, 3, self.num_heads, C // self.num_heads))
        qkv = tf.transpose(qkv, perm=[2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scalar product between Q and K
        attn = tf.matmul(q, k, transpose_b=True) * self.scale

        # Softmax to obtain attention weights
        attn = tf.nn.softmax(attn, axis=-1)

        # Final value calculation
        attn = self.attn_drop(attn)

        x = tf.matmul(attn, v)
        x = tf.transpose(x, perm=[0, 2, 1, 3])
        x = tf.reshape(x, (B, N, C))
        x = self.proj(x)
        x = self.proj_drop(x)

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
          "embed_dim": self.embed_dim,
          "num_heads": self.num_heads,
          "qkv_bias": self.qkv_bias,
          "attn_drop_value": self.attn_drop_value,
          "proj_drop_value": self.proj_drop_value,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
		
		
@tf.keras.utils.register_keras_serializable(package="CustomLayers")
class Mlp(keras.layers.Layer):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer="gelu", drop_value=0.2):

        super(Mlp, self).__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.act_layer = act_layer
        self.drop_value = drop_value


        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = keras.layers.Dense(hidden_features)
        self.act = keras.activations.get(act_layer)
        self.fc2 = keras.layers.Dense(out_features)
        self.drop = keras.layers.Dropout(drop_value)

    def call(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

@tf.keras.utils.register_keras_serializable(package="CustomLayers")
class Block(keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer="gelu", epsilon=1e-5):
        super(Block, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.drop = drop
        self.attn_drop = attn_drop
        self.drop_path = drop_path
        self.act_layer = act_layer
        self.epsilon = epsilon



        self.norm1 = keras.layers.LayerNormalization(epsilon=epsilon)
        self.attn = Attention(embed_dim=embed_dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop_value=attn_drop, proj_drop_value=drop)
        self.norm2 = keras.layers.LayerNormalization(epsilon=epsilon)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = Mlp(in_features=embed_dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop_value=drop)

    def call(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
          "embed_dim": self.embed_dim,
          "num_heads": self.num_heads,
          "mlp_ratio": self.mlp_ratio,
          "qkv_bias": self.qkv_bias,
          "drop": self.drop,
          "attn_drop": self.attn_drop,
          "drop_path": self.drop_path,
          "act_layer": self.act_layer,
          "epsilon": self.epsilon
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
    def get_config(self):
        config = super().get_config()
        config.update({
          "in_features": self.in_features,
          "hidden_features": self.hidden_features,
          "out_features": self.out_features,
          "act_layer": self.act_layer,
          "drop_value": self.drop_value
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
		
		
@tf.keras.utils.register_keras_serializable(package="MyCustomLayers")
class LightweightVideoViT(tf.keras.Model):
    def __init__(self, num_frames=16, img_size=224, patch_size=16, patch_width=2, in_chans=3, num_classes=2,
                 embed_dim=384, depth=8, num_heads=6, mlp_ratio=4., qkv_bias=True, dropout=0.1, epsilon = 1e-6,
                 trainable=True, **kwargs):
        super().__init__(trainable=trainable)
        self.num_frames = num_frames
        self.img_size = img_size
        self.patch_size = patch_size
        self.patch_width = patch_width
        self.in_chans = in_chans
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.dropout = dropout
        self.epsilon = epsilon
        self.trainable = trainable

        #self.num_frames = num_frames
        #self.patch_size = patch_size
        #self.embed_dim = embed_dim

        # Patch embedding layer
        self.patch_embed = PatchEmbed3D(img_size=(num_frames, img_size, img_size),
                                        patch_size=(patch_width, patch_size, patch_size),
                                        in_chans=in_chans, embed_dim=embed_dim)


        # Calculate number of patches
        self.num_patches = self.patch_embed.num_patches

        # Class token
        self.class_token = self.add_weight(
            shape=(1, 1, embed_dim),
            initializer="zeros",
            trainable=True,
            name="class_token"
        )

        # Positional embedding
        self.pos_embed = self.add_weight(
            shape=(1, self.num_patches + 1, embed_dim),
            initializer="zeros",
            trainable=True,
            name="pos_embed"
        )

        self.pos_drop = tf.keras.layers.Dropout(dropout)

        # Transformer blocks
        self.blocks = [Block(embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                             qkv_bias=qkv_bias) for _ in range(depth)]

        self.norm = tf.keras.layers.LayerNormalization(epsilon=epsilon)
        self.head = tf.keras.layers.Dense(num_classes, activation='softmax') # 2 classes: Violence and NonViolence #binary classification: 1 is typically simpler and more appropriate

    def call(self, x):

        # Apply patch embedding
        x = self.patch_embed(x)

        # Add class token
        class_tokens = tf.repeat(self.class_token, tf.shape(x)[0], axis=0)
        x = tf.concat([class_tokens, x], axis=1)

         # Add positional embedding
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Apply transformer blocks
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        x = self.head(x[:, 0])
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_frames": self.num_frames,
            "img_size": self.img_size,
            "patch_size": self.patch_size,
            "patch_width": self.patch_width,
            "in_chans": self.in_chans,
            "num_classes": self.num_classes,
            "embed_dim": self.embed_dim,
            "depth": self.depth,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "qkv_bias": self.qkv_bias,
            "dropout": self.dropout,
            "epsilon": self.epsilon,
            "trainable": self.trainable,
        })
        return config

    @classmethod
    def from_config(cls, config):
        # Remove dtype from config if present to avoid the error
        if 'dtype' in config:
            del config['dtype']
        return cls(**config)
		
		

	
