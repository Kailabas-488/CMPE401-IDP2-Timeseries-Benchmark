"""Model builders.

`build_transformer_classifier` is the official Keras example's architecture,
unchanged apart from taking `n_classes` as an argument.

`build_lstm_forecaster` generalizes the example's `LSTM(32) -> Dense(1)`. With
the default config it builds exactly that model. The config can also change
the hidden size, stack several LSTM layers, and add dropout.
"""

from __future__ import annotations


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    from keras import layers

    # Attention and Normalization
    x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(
        inputs, inputs
    )
    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    # Feed Forward Part
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(res)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return x + res


def build_transformer_classifier(
    input_shape,
    n_classes,
    head_size,
    num_heads,
    ff_dim,
    num_transformer_blocks,
    mlp_units,
    dropout=0,
    mlp_dropout=0,
):
    import keras
    from keras import layers

    inputs = keras.Input(shape=input_shape)
    x = inputs
    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)

    x = layers.GlobalAveragePooling1D(data_format="channels_last")(x)
    for dim in mlp_units:
        x = layers.Dense(dim, activation="relu")(x)
        x = layers.Dropout(mlp_dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def build_lstm_forecaster(input_shape, units=(32,), dropout=0.0):
    """LSTM stack -> Dense(1).

    units:   hidden size of each LSTM layer, e.g. [32] (the example) or [64, 32]
             (two stacked layers). Every layer except the last returns sequences.
    dropout: rate of a Dropout layer after each LSTM layer (0 = none, as in the
             example). This is a separate layer rather than `recurrent_dropout`,
             because recurrent dropout disables the fast cuDNN kernel on GPU.
    """
    import keras

    units = list(units)
    if not units:
        raise ValueError("units must contain at least one LSTM layer size")

    inputs = keras.layers.Input(shape=input_shape)
    x = inputs
    for i, u in enumerate(units):
        x = keras.layers.LSTM(u, return_sequences=i < len(units) - 1)(x)
        if dropout:
            x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(1)(x)
    return keras.Model(inputs=inputs, outputs=outputs)
