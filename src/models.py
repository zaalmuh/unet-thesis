"""
Model architectures for breast ultrasound lesion segmentation.

Implementations:
  - Standard U-Net  (Ronneberger et al., 2015)
  - U-Net++         (Zhou et al., 2018)  — two variants (with/without BatchNorm)
  - UResNet         (U-Net + ResNet50 encoder)  — two variants (with/without BatchNorm)

All models:
  - Input  : (224, 224, 1) grayscale ultrasound image
  - Output : (224, 224, 1) sigmoid probability map
  - Loss   : binary cross-entropy
  - Opt    : Adam (lr=3e-4)
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, Conv2DTranspose, MaxPooling2D,
    BatchNormalization, concatenate,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import ResNet50
from keras.activations import leaky_relu


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

_LR_ALPHA = 0.3  # LeakyReLU slope used throughout


def standard_unit(
    x,
    stage: str,
    nb_filter: int,
    kernel_size: int = 3,
    batchnorm: bool = False,
    activation=leaky_relu,
):
    """Two consecutive Conv2D layers (the basic U-Net double-conv block)."""
    x = Conv2D(nb_filter, (kernel_size, kernel_size),
               activation=activation,
               name=f'conv{stage}_1',
               kernel_initializer='he_normal',
               padding='same')(x)
    x = Conv2D(nb_filter, (kernel_size, kernel_size),
               activation=activation,
               name=f'conv{stage}_2',
               kernel_initializer='he_normal',
               padding='same')(x)
    if batchnorm:
        x = BatchNormalization()(x)
    return x


def unet_block(x, stage: str, nb_filter: int, batchnorm: bool = False):
    """Encoder block: double-conv + max-pool.

    Returns (downsampled_output, skip_connection).
    """
    skip = standard_unit(x, stage=f'conv_{stage}', nb_filter=nb_filter, batchnorm=batchnorm)
    out = MaxPooling2D((2, 2), name=f'pool_{stage}')(skip)
    return out, skip


def unet_transpose_block(x, skips: list, stage: str, nb_filter: int, batchnorm: bool = False):
    """Decoder block: transposed conv + concatenate skip(s) + double-conv."""
    x = Conv2DTranspose(nb_filter, (2, 2), strides=2, name=f'up_{stage}', padding='same')(x)
    if skips:
        x = concatenate(skips + [x], name=f'merge_{stage}')
    x = standard_unit(x, stage=f'transpose_{stage}', nb_filter=nb_filter, batchnorm=batchnorm)
    return x


# ---------------------------------------------------------------------------
# Standard U-Net
# ---------------------------------------------------------------------------

def build_unet(
    img_size: int = 224,
    color_type: int = 1,
    num_class: int = 1,
    nb_filter: list = None,
    learning_rate: float = 3e-4,
) -> Model:
    """Build and compile a standard U-Net.

    Reference: Ronneberger et al. (2015), MICCAI.

    Args:
        img_size    : Spatial input size (square).
        color_type  : Number of input channels (1 = grayscale).
        num_class   : Output channels (1 for binary segmentation).
        nb_filter   : Filter counts per level. Defaults to [16,32,64,128,256].
        learning_rate: Adam learning rate.

    Returns:
        Compiled Keras Model.
    """
    if nb_filter is None:
        nb_filter = [16, 32, 64, 128, 256]

    inp = Input(shape=(img_size, img_size, color_type), name='main_input')

    # Encoder
    x1, s1 = unet_block(inp, stage='1', nb_filter=nb_filter[0])
    x2, s2 = unet_block(x1,  stage='2', nb_filter=nb_filter[1])
    x3, s3 = unet_block(x2,  stage='3', nb_filter=nb_filter[2])
    x4, s4 = unet_block(x3,  stage='4', nb_filter=nb_filter[3])

    # Bottleneck
    bridge = standard_unit(x4, stage='5', nb_filter=nb_filter[4])

    # Decoder
    d1 = unet_transpose_block(bridge, [s4], stage='1', nb_filter=nb_filter[3])
    d2 = unet_transpose_block(d1,    [s3], stage='2', nb_filter=nb_filter[2])
    d3 = unet_transpose_block(d2,    [s2], stage='3', nb_filter=nb_filter[1])
    d4 = unet_transpose_block(d3,    [s1], stage='4', nb_filter=nb_filter[0])

    out = Conv2D(num_class, (1, 1), activation='sigmoid', name='output',
                 kernel_initializer='he_normal', padding='same')(d4)

    model = Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['binary_accuracy'],
    )
    return model


# ---------------------------------------------------------------------------
# U-Net++
# ---------------------------------------------------------------------------

def build_unet_plus(
    img_size: int = 224,
    color_type: int = 1,
    num_class: int = 1,
    nb_filter: list = None,
    batchnorm: bool = True,
    learning_rate: float = 3e-4,
) -> Model:
    """Build and compile a U-Net++ with nested dense skip connections.

    Reference: Zhou et al. (2018), DLMIA/ML-CDS.

    Args:
        batchnorm: Variation 1 = True (with BN), Variation 2 = False (no BN).

    Returns:
        Compiled Keras Model.
    """
    if nb_filter is None:
        nb_filter = [16, 32, 64, 128, 256]

    inp = Input(shape=(img_size, img_size, color_type), name='main_input')

    # --- Encoder column (X^{i,0}) ---
    x10 = standard_unit(inp,  stage='10', nb_filter=nb_filter[0], batchnorm=batchnorm)
    p1  = MaxPooling2D((2, 2), name='pool_1')(x10)
    x20 = standard_unit(p1,   stage='20', nb_filter=nb_filter[1], batchnorm=batchnorm)
    p2  = MaxPooling2D((2, 2), name='pool_2')(x20)
    x30 = standard_unit(p2,   stage='30', nb_filter=nb_filter[2], batchnorm=batchnorm)
    p3  = MaxPooling2D((2, 2), name='pool_3')(x30)
    x40 = standard_unit(p3,   stage='40', nb_filter=nb_filter[3], batchnorm=batchnorm)
    p4  = MaxPooling2D((2, 2), name='pool_4')(x40)

    # Bottleneck X^{4,0}
    x50 = standard_unit(p4,   stage='50', nb_filter=nb_filter[4], batchnorm=batchnorm)

    # --- Nested decoder columns ---
    # Column 1
    up14 = Conv2DTranspose(nb_filter[3], (2, 2), strides=2, name='up_14', padding='same')(x50)
    x41  = standard_unit(concatenate([x40, up14], name='merge_41'),
                         stage='41', nb_filter=nb_filter[3], batchnorm=batchnorm)

    up13 = Conv2DTranspose(nb_filter[2], (2, 2), strides=2, name='up_13', padding='same')(x41)
    x31  = standard_unit(concatenate([x30, up13], name='merge_31'),
                         stage='31', nb_filter=nb_filter[2], batchnorm=batchnorm)

    up12 = Conv2DTranspose(nb_filter[1], (2, 2), strides=2, name='up_12', padding='same')(x31)
    x21  = standard_unit(concatenate([x20, up12], name='merge_21'),
                         stage='21', nb_filter=nb_filter[1], batchnorm=batchnorm)

    up11 = Conv2DTranspose(nb_filter[0], (2, 2), strides=2, name='up_11', padding='same')(x21)
    x11  = standard_unit(concatenate([x10, up11], name='merge_11'),
                         stage='11', nb_filter=nb_filter[0], batchnorm=batchnorm)

    # Column 2
    up23 = Conv2DTranspose(nb_filter[2], (2, 2), strides=2, name='up_23', padding='same')(x41)
    x32  = standard_unit(concatenate([x30, x31, up23], name='merge_32'),
                         stage='32', nb_filter=nb_filter[2], batchnorm=batchnorm)

    up22 = Conv2DTranspose(nb_filter[1], (2, 2), strides=2, name='up_22', padding='same')(x32)
    x22  = standard_unit(concatenate([x20, x21, up22], name='merge_22'),
                         stage='22', nb_filter=nb_filter[1], batchnorm=batchnorm)

    up21 = Conv2DTranspose(nb_filter[0], (2, 2), strides=2, name='up_21', padding='same')(x22)
    x12  = standard_unit(concatenate([x10, x11, up21], name='merge_12'),
                         stage='12', nb_filter=nb_filter[0], batchnorm=batchnorm)

    # Column 3
    up33 = Conv2DTranspose(nb_filter[2], (2, 2), strides=2, name='up_33', padding='same')(x41)
    x33  = standard_unit(concatenate([x30, x31, x32, up33], name='merge_33'),
                         stage='33', nb_filter=nb_filter[2], batchnorm=batchnorm)

    up32 = Conv2DTranspose(nb_filter[1], (2, 2), strides=2, name='up_32', padding='same')(x33)
    x23  = standard_unit(concatenate([x20, x21, x22, up32], name='merge_23'),
                         stage='23', nb_filter=nb_filter[1], batchnorm=batchnorm)

    up31 = Conv2DTranspose(nb_filter[0], (2, 2), strides=2, name='up_31', padding='same')(x23)
    x13  = standard_unit(concatenate([x10, x11, x12, up31], name='merge_13'),
                         stage='13', nb_filter=nb_filter[0], batchnorm=batchnorm)

    # Deep supervision: average final outputs from all decoder columns
    out1 = Conv2D(num_class, (1, 1), activation='sigmoid', padding='same', name='out1')(x11)
    out2 = Conv2D(num_class, (1, 1), activation='sigmoid', padding='same', name='out2')(x12)
    out3 = Conv2D(num_class, (1, 1), activation='sigmoid', padding='same', name='out3')(x13)
    out  = tf.keras.layers.Average(name='output')([out1, out2, out3])

    model = Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['binary_accuracy'],
    )
    return model


# ---------------------------------------------------------------------------
# UResNet  (U-Net decoder + ResNet50 encoder)
# ---------------------------------------------------------------------------

def build_unet_resnet50(
    img_size: int = 224,
    num_class: int = 1,
    nb_filter: list = None,
    batchnorm: bool = False,
    learning_rate: float = 3e-4,
    input_layer: int = 1,
) -> Model:
    """Build and compile a U-Net with a frozen ResNet50 encoder.

    The ResNet50 feature maps at each resolution are projected to the matching
    U-Net filter width via 1×1 Conv2D and fused with the standard U-Net skip
    connections via concatenation + BatchNorm.

    Args:
        batchnorm   : Variation 1 = False (no BN), Variation 2 = True (with BN).
        input_layer : ResNet50 input layer index (changes across folds because
                      each fold reinstantiates the ResNet50 backbone).

    Returns:
        Compiled Keras Model.
    """
    if nb_filter is None:
        nb_filter = [16, 32, 64, 128, 256]

    encoder = ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=(img_size, img_size, 3),
    )

    # Map grayscale to 3-channel via 1×1 conv on the ResNet input
    inp_name = 'input_layer' if input_layer == 0 else f'input_layer_{input_layer}'
    inp = encoder.get_layer(name=inp_name).output
    gray_to_3ch = Conv2D(1, (1, 1), name='gray_proj')(inp)

    # ResNet skip connections at each spatial resolution
    rn_112 = encoder.get_layer('conv1_relu').output          # 112×112, 64 ch
    rn_56  = encoder.get_layer('conv2_block3_out').output    #  56×56, 256 ch
    rn_28  = encoder.get_layer('conv3_block3_out').output    #  28×28, 512 ch
    rn_14  = encoder.get_layer('conv4_block3_out').output    #  14×14,1024 ch
    rn_7   = encoder.get_layer('conv5_block3_out').output    #   7×7, 2048 ch

    # Project ResNet features to U-Net filter widths
    rn_s1 = Conv2D(nb_filter[0], (1, 1))(rn_112)
    rn_s2 = Conv2D(nb_filter[1], (1, 1))(rn_56)
    rn_s3 = Conv2D(nb_filter[2], (1, 1))(rn_28)
    rn_s4 = Conv2D(nb_filter[3], (1, 1))(rn_14)
    rn_s5 = Conv2D(nb_filter[4], (1, 1))(rn_7)

    # U-Net encoder path (run in parallel with ResNet)
    x1, s1 = unet_block(gray_to_3ch, stage='1', nb_filter=nb_filter[0])
    fused1 = BatchNormalization()(concatenate([x1, rn_s1]))

    x2, s2 = unet_block(fused1, stage='2', nb_filter=nb_filter[1])
    fused2 = BatchNormalization()(concatenate([x2, rn_s2]))

    x3, s3 = unet_block(fused2, stage='3', nb_filter=nb_filter[2])
    fused3 = BatchNormalization()(concatenate([x3, rn_s3]))

    x4, s4 = unet_block(fused3, stage='4', nb_filter=nb_filter[3])
    fused4 = BatchNormalization()(concatenate([x4, rn_s4]))

    bridge = standard_unit(fused4, stage='5', nb_filter=nb_filter[4], batchnorm=batchnorm)
    bridge = MaxPooling2D((2, 2))(bridge)
    fused5 = BatchNormalization()(concatenate([bridge, rn_s5]))

    # Decoder
    d0 = unet_transpose_block(fused5, [],   stage='0', nb_filter=nb_filter[3])
    d1 = unet_transpose_block(d0,    [s4], stage='1', nb_filter=nb_filter[3])
    d2 = unet_transpose_block(d1,    [s3], stage='2', nb_filter=nb_filter[2])
    d3 = unet_transpose_block(d2,    [s2], stage='3', nb_filter=nb_filter[1])
    d4 = unet_transpose_block(d3,    [s1], stage='4', nb_filter=nb_filter[0])

    out = Conv2D(num_class, (1, 1), activation='sigmoid', name='output',
                 kernel_initializer='he_normal', padding='same')(d4)

    model = Model(inputs=encoder.input, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['binary_accuracy'],
    )
    return model
