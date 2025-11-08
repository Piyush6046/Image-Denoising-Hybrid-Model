"""
PRIDNet-inspired custom layers for image denoising
Simplified version for faster training
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras import initializers, regularizers

class ConvolutionalBlock(layers.Layer):
    """Convolutional block with multiple conv layers"""
    def __init__(self, filters=64, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.conv_1 = layers.Conv2D(filters=filters, kernel_size=(3,3), strides=1, padding='same')
        self.conv_2 = layers.Conv2D(filters=filters, kernel_size=(3,3), strides=1, padding='same')
        self.conv_3 = layers.Conv2D(filters=filters, kernel_size=(3,3), strides=1, padding='same')
        
    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config

    def call(self, X):
        X_1 = self.conv_1(X)
        X_1 = layers.Activation('relu')(X_1)

        X_2 = self.conv_2(X_1)
        X_2 = layers.Activation('relu')(X_2)

        X_3 = self.conv_3(X_2)
        X_3 = layers.Activation('relu')(X_3)
        
        return X_3


class ChannelAttention(layers.Layer):
    """Channel attention mechanism"""
    def __init__(self, C=64, reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.C = C
        self.reduction = reduction
        self.gap = layers.GlobalAveragePooling2D()
        self.dense_middle = layers.Dense(units=max(C // reduction, 2), activation='relu')
        self.dense_sigmoid = layers.Dense(units=C, activation='sigmoid')
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'C': self.C,
            'reduction': self.reduction
        })
        return config

    def call(self, X):
        v = self.gap(X)
        fc1 = self.dense_middle(v)
        mu = self.dense_sigmoid(fc1)
        mu = tf.reshape(mu, [-1, 1, 1, self.C])
        U_out = layers.Multiply()([X, mu])
        return U_out


class ResidualBlock(layers.Layer):
    """Residual block with skip connection"""
    def __init__(self, filters=64, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.conv1 = layers.Conv2D(filters, 3, padding='same')
        self.bn1 = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(filters, 3, padding='same')
        self.bn2 = layers.BatchNormalization()
        
    def get_config(self):
        config = super().get_config()
        config.update({'filters': self.filters})
        return config
        
    def call(self, X):
        residual = X
        
        out = self.conv1(X)
        out = self.bn1(out)
        out = layers.Activation('relu')(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = layers.Add()([out, residual])
        out = layers.Activation('relu')(out)
        
        return out
