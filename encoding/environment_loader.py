"""Optional PyTorch batching for the shared environment file."""

import numpy as np
from torch.utils.data import DataLoader, Dataset, Sampler, default_convert


class PointDataset(Dataset):
    def __init__(self, environment, soil_ids, day_ids, *, annual_read=False, profile=False):
        self.environment = environment
        self.soil_ids, self.starts = np.broadcast_arrays(np.atleast_1d(soil_ids), environment._day_ids(day_ids))
        self.annual_read, self.profile = annual_read, profile

    def __len__(self):
        return len(self.soil_ids)

    def __getitem__(self, index):
        before = self.environment.read_bytes, self.environment.read_calls
        soil, day = self.soil_ids[index], self.starts[index]
        result = self.environment.get_points(soil, day, annual_read=self.annual_read)
        if np.ndim(soil) == 0:
            result = {name: values[0] for name, values in result.items()}
        if self.profile:
            result.update(read_bytes=self.environment.read_bytes - before[0],
                          read_calls=self.environment.read_calls - before[1])
        return result


class TemporalDataset(Dataset):
    def __init__(self, environment, soil_ids, start_days, end_days, *, profile=False):
        self.environment = environment
        self.soil_ids, self.starts, self.ends = np.broadcast_arrays(np.atleast_1d(soil_ids),
                                                                   environment._day_ids(start_days),
                                                                   environment._day_ids(end_days))
        self.profile = profile

    def __len__(self):
        return len(self.soil_ids)

    def __getitem__(self, index):
        before = self.environment.read_bytes, self.environment.read_calls
        function = self.environment.get_sequences if np.ndim(self.soil_ids[index]) else self.environment.get_sequence
        result = function(self.soil_ids[index], self.starts[index], self.ends[index])
        if self.profile:
            result.update(read_bytes=self.environment.read_bytes - before[0],
                          read_calls=self.environment.read_calls - before[1])
        return result


class EnvironmentBatches(Sampler):
    """Shuffle blocks of file-local windows without changing the sample multiset."""

    def __init__(self, dataset, batch_size, block_shuffle_size, *, seed=42, order="block"):
        if min(batch_size, block_shuffle_size) < 1 or order not in {"block", "random", "given"}:
            raise ValueError("Batch size and shuffle block size must be positive; invalid batch order")
        self.batch_size, self.block_size, self.order = batch_size, block_shuffle_size, order
        self.count, self.seed, self.epoch = len(dataset), seed, 0
        if order == "block":
            env = dataset.environment
            rows = env._soil_rows(dataset.soil_ids)
            unique, lookup = np.unique(rows, return_inverse=True)
            cells = env._take("era5_index", unique)[lookup]
            cell_chunk, day_chunk = env.block_shape
            if getattr(dataset, "annual_read", False):
                time_block = env._year_edges.searchsorted(dataset.starts, side="right") - 1
            else:
                time_block = dataset.starts // day_chunk
            self.sorted_members = np.lexsort((time_block, cells // cell_chunk))

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return (self.count + self.batch_size - 1) // self.batch_size

    def member_order(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        if self.order == "block" and self.count:
            starts = rng.permutation(np.arange(0, self.count, self.block_size))
            blocks = [rng.permutation(self.sorted_members[s:s + self.block_size]) for s in starts]
            return np.concatenate(blocks)
        return rng.permutation(self.count) if self.order == "random" else np.arange(self.count)

    def __iter__(self):
        if self.order == "given":
            for start in range(0, self.count, self.batch_size):
                yield np.arange(start, min(start + self.batch_size, self.count))
            return
        members = self.member_order()
        for start in range(0, self.count, self.batch_size):
            yield members[start:start + self.batch_size]


def _convert_batch(batch):
    # Datetime64 metadata stays in NumPy; numeric arrays become CPU tensors.
    return {name: value if name == "date" else default_convert(value) for name, value in batch.items()}


def environment_loader(dataset, *, batch_size=128, workers=0, prefetch_factor=2, block_shuffle_size=512,
                       seed=42, order="block", persistent_workers=False, pin_memory=False, generator=None):
    sampler = EnvironmentBatches(dataset, batch_size, block_shuffle_size, seed=seed, order=order)
    # DataLoader passes one vector of indices into __getitem__. Each worker
    # opens its own lazy HDF5 handle after the parent closes the planning handle.
    dataset.environment.close()
    options = dict(prefetch_factor=prefetch_factor, persistent_workers=persistent_workers) if workers else {}
    return DataLoader(dataset, sampler=sampler, batch_size=None, collate_fn=_convert_batch, num_workers=workers,
                      pin_memory=pin_memory, generator=generator, **options)
