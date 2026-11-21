import soundfile as sf
import torch
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        accelerator,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            accelerator (Accelerator): accelerator for handing processes and GPUs.
            device (str | torch.device): device for tensors/model. Must be the same as
                accelerator.device.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data. Evaluation will be done on all provided sets.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
        """
        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.accelerator = accelerator
        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        # define dataloaders
        self.evaluation_dataloaders = dataloaders

        # path definition
        self.save_path = save_path

        # define metrics
        self.metrics = metrics if metrics is not None else {"inference": None}
        if self.accelerator.is_main_process:
            if self.metrics["inference"] is not None:
                self.evaluation_metrics = MetricTracker(
                    *[m.name for m in self.metrics["inference"]],
                    writer=None,
                )
            else:
                self.evaluation_metrics = None
        else:
            self.evaluation_metrics = None

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def process_batch(self, batch_idx, batch, part):
        """
        Run batch through the model and
        save predictions to disk.

        Save WAV files to save_path/part/sN/<sample_id>.wav, cropped to
        audio_lengths. Gather outputs across processes before saving.

        Args:
            batch_idx (int): the index of the current batch.
            batch (dict): dict-based batch containing the data from
                the dataloader.
            part (str): name of the partition. Used to define proper saving
                directory.
        Returns:
            batch (dict): gathered CPU audio tensors, lengths, rates, and IDs.
                Tensor fields are lists of samples; absent sources remain None.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        outputs = self.model(**batch)
        batch.update(outputs)

        ids = self.accelerator.gather_for_metrics(batch["ids"], use_gather_object=True)
        batch = self._gather_batch_for_metrics(
            {
                key: batch[key]
                for key in (
                    "pred_sources",
                    "source_audios",
                    "mix_audios",
                    "audio_lengths",
                    "sample_rates",
                )
            }
        )
        batch["ids"] = ids

        if self.accelerator.is_main_process and self.save_path is not None:
            for sample_id, sources, length, sample_rate in zip(
                ids,
                batch["pred_sources"],
                batch["audio_lengths"],
                batch["sample_rates"],
            ):
                for source_idx, source in enumerate(sources, start=1):
                    source_dir = self.save_path / part / f"s{source_idx}"
                    source_dir.mkdir(exist_ok=True, parents=True)
                    sf.write(
                        source_dir / f"{sample_id}.wav",
                        source[: int(length)].float().numpy(),
                        int(sample_rate),
                    )

        return batch

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.is_train = False
        self.model.eval()

        if self.accelerator.is_main_process:
            if self.evaluation_metrics is not None:
                self.evaluation_metrics.reset()

        num_scored = 0

        with torch.no_grad():
            loader_iterator = enumerate(dataloader)

            if self.accelerator.is_main_process:
                loader_iterator = tqdm(
                    loader_iterator, desc=part, total=len(dataloader)
                )
            for batch_idx, batch in loader_iterator:
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                )
                if (
                    self.evaluation_metrics is not None
                    and batch["source_audios"] is not None
                ):
                    batch_size = len(batch["pred_sources"])
                    for metric in self.metrics["inference"]:
                        self.evaluation_metrics.update(
                            metric.name, metric(**batch), n=batch_size
                        )
                    num_scored += batch_size

        logs = {}
        if self.accelerator.is_main_process:
            if self.evaluation_metrics is not None and num_scored:
                logs = self.evaluation_metrics.result()

        return logs
