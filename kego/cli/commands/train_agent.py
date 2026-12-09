def train_agent_overrides(args) -> dict:
    keys = [
        "agent",
        "init_checkpoint",
        "num_workers",
        "variant",
    ]
    return {k: getattr(args, k, None) for k in keys if getattr(args, k, None) is not None}
