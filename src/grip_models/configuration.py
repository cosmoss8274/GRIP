"""Default configuration for the GRIP sequence energy model."""


def _default_config():
    """Return an independent dictionary of model defaults."""
    return {
        "model": {
            "num_layers": 4,
            "use_triangle_attention": False,
            "embeddings": {
                "seq_info_dim": 21,
                "seq_channel": 128,
                "pair_channel": 64,
                "max_relative_feature": 32,
            },
            "heads": {
                "seqhead": {"enabled": True},
                "pairhead": {"enabled": True},
                "losshead": {"enabled": True, "l1_weight": 0.01, "l2_weight": 0.01},
            },
        },
        "data": {
            "batch_size": 1,
            "n_channels_seq": 21,
        },
    }
