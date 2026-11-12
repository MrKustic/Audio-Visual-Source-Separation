from pathlib import Path

from huggingface_hub import snapshot_download

from src.utils.io_utils import ROOT_PATH


def _select_dir(root, resume=False):
    """
    Select correct checkpoint directory to resume or to load model weights from.
    Args:
        root (Path): path to directory with checkpoint.
        resume (bool): if True, resolve the full checkpoint directory. Otherwise, resolve the checkpoint directory with model weights only.
    Returns:
        checkpoint_dir (Path): path to directory with weights or with checkpoint.
    """
    if resume:
        if root.name == "model_weights":
            return root.parent
        if (root / "trainer_state.json").is_file():
            return root
        raise FileNotFoundError(f"Cannot resume from directories '{root}'.")

    if (root / "config.json").is_file():
        return root
    if (root / "model_weights").is_dir():
        return root / "model_weights"
    raise FileNotFoundError(f"Cannot find model weights in directory '{root}'.")


def resolve_checkpoint(source, resume=False, base_dir=None, revision="main"):
    """
    Resolve checkpoint from local directory or from HF.
    Args:
        source (str): path to checkpoint (local or in HF style).
        resume (bool): If True, resolve the checkpoint path for resuming training. Otherwise, resolve it for pretrained initialization.
        base_dir (Path): default ckeckpoint path. Uses if 'source' path is incorrect or does not exist.
        revision (str): HF repo revision.
    """
    path = Path(source).expanduser()
    local_path = ROOT_PATH / path
    if base_dir is not None and not local_path.is_dir():
        local_path = Path(base_dir) / path
    if local_path.is_dir():
        return _select_dir(local_path, resume).resolve()

    snapshot = snapshot_download(
        repo_id=str(source),
        revision=revision,
        allow_patterns=None if resume else "checkpoint-last/model_weights/*",
    )
    checkpoint = Path(snapshot) / "checkpoint-last"
    return checkpoint if resume else checkpoint / "model_weights"


def prepare_checkpoint_paths(config):
    """
    Prepare path to the full checkpoint and/or to the model weights.
    Args:
        config (DictConfig): hydra experiment config.
    Returns:
        paths (List[str, str]):
        paths[0] is a path to the full checkpoint if 'resume_from' is not None;
        paths[1] is a path to the model weights if 'resume_from' or 'from_pretrained' is not None.
    """
    resume_source = config.trainer.get("resume_from")
    pretrained_source = config.trainer.get("from_pretrained")
    revision = config.trainer.get("hf_revision", "main")
    experiment_dir = ROOT_PATH / config.trainer.save_dir / config.writer.run_name

    if resume_source is not None:
        checkpoint = resolve_checkpoint(
            resume_source, resume=True, base_dir=experiment_dir, revision=revision
        )
        return [str(checkpoint), str(checkpoint / "model_weights")]
    if pretrained_source is not None:
        return [None, str(resolve_checkpoint(pretrained_source, revision=revision))]
    return [None, None]
