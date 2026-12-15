"""Training-only adapter over the vendored single-image ShareGPT loader."""
from collections import Counter
import logging

from snooker_vlm.data.sharegpt.rlvr_dataset import RLVRShareGPTDataset

DATA_SOURCE = "snooker_trajectory"


class TaskDispatchDataset(RLVRShareGPTDataset):
    """Canonical ShareGPT loading; rejects rows routed to any other reward."""

    def __getitem__(self, item):
        row = super().__getitem__(item)
        if row.get("data_source") != DATA_SOURCE:
            raise NotImplementedError(f"Unsupported data_source: {row.get('data_source')}")
        return row

from snooker_vlm.geometry import annotation_error
from snooker_vlm.protocol import make_prompt, reference_types


def training_row_error(row, max_points=64):
    info = row.get("extra_info", {})
    if info.get("split") != "train":
        raise ValueError("SnookerDataset accepts only explicitly marked training rows")
    if row.get("data_source") != DATA_SOURCE:
        raise ValueError("Unexpected snooker data_source")
    if len(row.get("images", [])) != 1 or row.get("videos") or row.get("audios"):
        return "requires_single_image"
    conversations = row.get("conversations", [])
    if any(m.get("from") not in ("system", "human") for m in conversations):
        return "answer_in_prompt"
    human = "\n".join(m.get("value", "") for m in conversations if m.get("from") == "human")
    if "The ball on for this shot is" not in human or human.count("<image>") != 1:
        return "missing_target_prompt"
    error = annotation_error(row.get("ground_truth"), info)
    if error:
        return error
    if len(row['ground_truth']['points']) > max_points:
        return 'point_count_out_of_contract'
    if reference_types(info, len(row['ground_truth']['points'])) is None:
        return 'invalid_point_types'
    try:
        make_prompt(info.get('target_colour'))
    except ValueError:
        return 'missing_target_colour'
    return None


class SnookerDataset(TaskDispatchDataset):
    def _read_files_and_tokenize(self):
        super()._read_files_and_tokenize()
        rejected, indices = Counter(), []
        for index in self.sample_indices if self.sample_indices is not None else range(len(self.base_dataset)):
            reason = training_row_error(self.base_dataset.samples[index], int(self.config.get('snooker_max_points', 64)))
            if reason:
                rejected[reason] += 1
            else:
                # Adapt in-memory copies only: preserve the exported files and split.
                raw = self.base_dataset.samples[index]
                info = raw['extra_info']
                self.base_dataset.samples[index] = {
                    **raw,
                    'conversations': [{'from': 'human', 'value': '<image>\n' + make_prompt(info['target_colour'])}],
                    'ground_truth': {**raw['ground_truth'], 'point_types': reference_types(info, len(raw['ground_truth']['points']))},
                }
                indices.append(index)
        self.sample_indices = indices
        self.exclusion_counts = dict(rejected)
        logging.getLogger(__name__).info("Snooker training: %d valid, excluded=%s", len(indices), dict(rejected))
        if not indices:
            raise ValueError("No valid snooker training annotations")

    def __getitem__(self, item):
        row = super().__getitem__(item)
        row["extra_info"] = {**row["extra_info"], "thinking_style": "native", "coordinate_scale": 1000}
        return row
