from typing import Any, Callable, Iterator, List, Optional, Tuple, Union, Dict

import torch
from torch import Tensor

from torch_geometric.data import Data, FeatureStore, GraphStore, HeteroData
from torch_geometric.loader import NodeLoader, NeighborLoader
from torch_geometric.typing import InputNodes, EdgeType, NodeType
from torch_geometric.sampler import BaseSampler, \
    NodeSamplerInput, HeteroSamplerOutput, SamplerOutput
from torch_geometric.typing import SparseTensor
from utils import *


class RWR_Loader(NodeLoader):
    r"""A data loader that performs mini-batch sampling from node information, using
    the node_sampler of either neighbor sampler or random walk with restart.

    """
    def __init__(
        self,
        data: Union[Data, HeteroData, Tuple[FeatureStore, GraphStore]],
        sampler: str = 'rwr',
        subgraph_size: int = 4,
        input_nodes: InputNodes = None,
        replace: bool = False,
        directed: bool = True,
        disjoint: bool = False,
        temporal_strategy: str = 'uniform',
        transform: Optional[Callable] = None,
        transform_sampler_output: Optional[Callable] = None,
        is_sorted: bool = False,
        filter_per_worker: bool = False,
        **kwargs,
    ):
        node_sampler = RWRSampler(
            data,
            subgraph_size= subgraph_size,
            replace=replace,
            directed=directed,
            disjoint=disjoint,
            is_sorted=is_sorted,
            share_memory=kwargs.get('num_workers', 0) > 0,
        )
        super().__init__(
            data=data,
            node_sampler=node_sampler,
            input_nodes=input_nodes,
            transform=transform,
            transform_sampler_output=transform_sampler_output,
            filter_per_worker=filter_per_worker,
            **kwargs,
        )

class RWRSampler(BaseSampler):
    def __init__(self,
                 data: Union[Data, Tuple[FeatureStore, GraphStore]],
                 subgraph_size: int = 4,
                 replace: bool = False,
                 directed: bool = True,
                 disjoint: bool = False,
                 is_sorted: bool = False,
                 share_memory: bool = False
                 ):
        self.num_nodes = data.num_nodes

        self.data = data
        self.csr_adj = to_torch_csr_tensor(data.edge_index, data.edge_attr)
        self.subgraph_size = subgraph_size
        self.replace = replace
        self.directed = directed
        self.disjoint = disjoint
        self.is_sorted = is_sorted
        self.share_memory = share_memory

    def sample_from_nodes(
        self,
        inputs: NodeSamplerInput,
        **kwargs,
    ) -> Union[HeteroSamplerOutput, SamplerOutput]:
        return self.node_sample(inputs, self._sample)

    def node_sample(
            self,
            inputs: NodeSamplerInput,
            sample_fn:Callable
    )->Union[SamplerOutput, HeteroSamplerOutput]:
        r"""Performs sampling from a :class:`NodeSamplerInput`, leveraging a
        random walk with restart sampling function that accepts a seed as
        input. Returns the output of this sampling procedure."""
        if inputs.input_type is not None:  # Heterogeneous sampling:
            seed = {inputs.input_type: inputs.node}
            seed_time = None
            if inputs.time is not None:
                seed_time = {inputs.input_type: inputs.time}
        else:  # Homogeneous sampling:
            seed = inputs.node
            seed_time = inputs.time

        out = sample_fn(seed, seed_time)
        out.metadata = (inputs.input_id, inputs.time)

        return out

    def _sample(
            self,
            seed: Union[Tensor, Dict[NodeType, Tensor]],
            seed_time: Optional[Union[Tensor, Dict[NodeType, Tensor]]] = None,
            **kwargs,):
        r"""Implements random walk with restart sampling strategy.
        Output subgraphs have the shape of num_seed * subgraph_size"""

        out = generate_rwr_subgraph(seed, self.csr_adj, self.subgraph_size)
        node, row, col, edge, batch = out + (None, )


        return SamplerOutput(
            node=node,
            row=row,
            col=col,
            edge=edge,
            batch=batch,
        )


class DGraphFin:
    def __init__(self, path, split_path):
        import hashlib

        with open(path, "rb") as fp:
            digest = hashlib.sha256()
            for chunk in iter(lambda: fp.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != "95470dab2c48523f7118a92204c090de37a957bb053bd5841c7bdba09558ba85":
            raise ValueError("Expected the DGraphFin archive described in the README")
        with np.load(path, allow_pickle=False) as raw, np.load(split_path, allow_pickle=False) as split:
            x = raw["x"].astype("f")
            self.labels = raw["y"].reshape(-1)
            edges = raw["edge_index"].astype("i")
            self.original_count = len(edges)
            self.edges = np.concatenate((edges, split["injected_edges"]))
            self.test = {k: split[k + "_test"] for k in ("node", "edge")}
            for key in ("train", "valid", "test"):
                if not np.array_equal(split["node_" + key], raw[key + "_mask"]):
                    raise ValueError("Node split mismatch")
            u = np.random.default_rng(812347).random(len(x))[self.edges[:, 0]]
            for key, mask in [("train", u >= 0.4), ("valid", u < 0.2), ("test", (u >= 0.2) & (u < 0.4))]:
                if not np.array_equal(split["edge_" + key], np.flatnonzero(mask)):
                    raise ValueError("Edge split mismatch")
        n = len(x)
        self.missing = (x == -1).mean(axis=1).astype("f")
        mu = x.mean(0, dtype="d").astype("f")
        sd = np.array([x[:, k].std(dtype="d") for k in range(17)], "f").clip(1e-6)
        x -= mu
        x /= sd
        deg = np.column_stack([np.bincount(self.edges[:, j], minlength=n) for j in (0, 1)]).astype("f")
        v = np.log1p(deg)
        v = (v - v.mean(axis=0, dtype="d")) / v.std(axis=0, dtype="d")
        self.features = np.column_stack([np.clip(x, -5, 5), v]).astype("f")
        a = sp.csr_matrix((np.ones(len(self.edges), bool), self.edges.T), shape=(n, n))
        a = a.maximum(a.T).tocsr()
        a.sort_indices()
        self.ptr, self.idx = a.indptr, a.indices

    def sample(self, ids, rng):
        ptr, idx, X = self.ptr, self.idx, self.features
        n = len(ids)

        def draw(u, k):
            s = ptr[u]
            return idx[
                s[:, None] + (rng.random((len(u), k)) * (ptr[u + 1] - s)[:, None]).astype("i")
            ].ravel()

        f = draw(ids, 2)
        g = draw(f, 1)
        loc = np.concatenate((ids, f, g))
        ar = torch.arange(n)
        ei = torch.stack(
            [torch.arange(n, 5 * n), torch.cat((ar.repeat_interleave(2), torch.arange(n, 3 * n)))]
        )
        return Data(
            x=torch.from_numpy(X[loc]),
            edge_index=ei,
            batch=torch.cat((ar, ar.repeat_interleave(2), ar.repeat_interleave(2))),
            batch_size=n,
            n_id=torch.as_tensor(loc, dtype=torch.long),
        )

    def view(self, raw, prob=0):
        b = raw.batch_size
        n = len(raw.x)
        x = raw.x.clone()
        ei = raw.edge_index
        if prob:
            x[:, torch.rand(x.shape[1]) < prob] = 0
        m = ei.shape[1]
        target = torch.where(ei[1] < b)[0]
        roots = ei[1, target]
        ef = (x[ei[0]] + x[ei[1]]) * 0.5
        ef = torch.cat([ef, ef[target]])
        ef[target] = 0
        hyper = torch.cat(
            [
                torch.stack([torch.arange(m).repeat_interleave(2), ei.T.reshape(-1)]),
                torch.stack([torch.arange(m, m + len(target)), roots + n]),
            ],
            1,
        )
        xx = torch.cat([torch.zeros_like(x[:b]), x[b:], x[:b]])
        loops = torch.arange(n, n + b).expand(2, -1)
        return Data(
            x=xx,
            edge_index=torch.cat([ei, loops], 1),
            batch=raw.batch,
            batch_size=b,
            n_id=raw.n_id,
            edge_fea=ef,
            hyper_edge_index=hyper,
            target_edge=target,
            node_index=roots,
        )
