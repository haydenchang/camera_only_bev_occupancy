from pathlib import Path


def iter_scene_sample_tokens(nusc, scene_token: str, max_samples=None, stride=1):
    """
    Traverse a scene from first_sample_token via 'next' pointers.
    stride=1 takes every sample, stride=2 takes every other sample, etc.
    """
    scene = nusc.get("scene", scene_token)
    tok = scene["first_sample_token"]

    out = []
    i = 0
    while tok != "":
        if i % stride == 0:
            out.append(tok)
            if max_samples is not None and len(out) >= max_samples:
                break
        sample = nusc.get("sample", tok)
        tok = sample["next"]
        i += 1

    return out


def make_mini_splits(nusc, train_scene_indices, val_scene_indices, max_samples_per_scene=200, stride=1):
    scenes = nusc.scene

    train_tokens = []
    for idx in train_scene_indices:
        train_tokens.extend(
            iter_scene_sample_tokens(nusc, scenes[idx]["token"], max_samples=max_samples_per_scene, stride=stride)
        )

    val_tokens = []
    for idx in val_scene_indices:
        val_tokens.extend(
            iter_scene_sample_tokens(nusc, scenes[idx]["token"], max_samples=max_samples_per_scene, stride=stride)
        )

    return train_tokens, val_tokens


def save_tokens(tokens, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in tokens:
            f.write(t + "\n")
