"""Optional bounded two-rank CPU loss check; not a distributed runner claim."""

import os
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from seismic.training import masked_mse


def _worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    try:
        model = DistributedDataParallel(torch.nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            model.module.weight.fill_(1.0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        x = torch.tensor([[1.0], [2.0]]) if rank == 0 else torch.tensor([[3.0], [4.0]])
        valid = (
            torch.ones_like(x, dtype=torch.bool)
            if rank == 0
            else torch.zeros_like(x, dtype=torch.bool)
        )
        target = torch.zeros_like(x) if rank == 0 else torch.full_like(x, float("nan"))
        loss, count, total = masked_mse(model(x), target, torch.ones_like(valid), valid)
        assert count == 2 and total == 5.0
        loss.backward()
        torch.testing.assert_close(model.module.weight.grad, torch.tensor([[5.0]]), rtol=0, atol=0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.testing.assert_close(model.module.weight, torch.tensor([[0.5]]), rtol=0, atol=0)
        loss, count, total = masked_mse(model(x), target, torch.zeros_like(valid), valid)
        assert loss is None and count == 0 and total == 0.0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("SEISMIC_DDP_SMOKE") != "1",
    reason="Set SEISMIC_DDP_SMOKE=1 for two-rank CPU reduction validation",
)
def test_global_valid_count_with_empty_rank(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
