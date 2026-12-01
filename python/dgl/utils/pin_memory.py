"""Utility functions related to pinned memory tensors."""

from .. import backend as F
from .._ffi.function import _init_api
from ..base import DGLError


def _uses_ascend_host_pinning(tensor):
    if F.backend_name != "pytorch" or tensor.device.type != "cpu":
        return False
    import torch

    return hasattr(torch, "npu") and torch.npu.is_available()


def pin_memory_inplace(tensor):
    """Register the tensor into pinned memory in-place (i.e. without copying).
    Users are required to save the returned dgl.ndarray object to avoid being unpinned.

    Parameters
    ----------
    tensor : Tensor
        The tensor to be pinned.

    Returns
    -------
    dgl.ndarray
        The dgl.ndarray object that holds the pinning status and shares the same
        underlying data with the tensor.
    """
    if F.backend_name in ["mxnet", "tensorflow"]:
        raise DGLError(
            "The {} backend does not support pinning "
            "tensors in-place.".format(F.backend_name)
        )

    # needs to be writable to allow in-place modification
    try:
        if _uses_ascend_host_pinning(tensor):
            # Register the actual slice, including its storage offset. Boolean
            # DLPack exports must also alias the source instead of casting it.
            nd_array = F.to_dgl_nd(_ascend_pinned_rows_view(tensor))
        else:
            nd_array = F.zerocopy_to_dgl_ndarray_for_write(tensor)
        nd_array.pin_memory_()
        return nd_array
    except Exception as e:
        raise DGLError("Failed to pin memory in-place due to: {}".format(e))


def _ascend_pinned_rows_view(tensor):
    if not tensor.is_contiguous():
        raise DGLError("Ascend pinned row access requires contiguous host storage.")
    # DGL exports booleans to DLPack as uint8. A dtype view preserves the
    # pinned allocation and lets scatter write into the original CPU tensor.
    return tensor.view(F.uint8) if tensor.dtype == F.bool else tensor


def _is_dgl_pinned(tensor):
    return bool(_CAPI_DGLIsPinned(F.to_dgl_nd(_ascend_pinned_rows_view(tensor))))


def gather_pinned_tensor_rows(tensor, rows):
    """Directly gather rows from a CPU tensor using indices on a CUDA or Ascend device.
    Return the selected rows on the device holding the indices.

    Parameters
    ----------
    tensor : Tensor
        The tensor.  Must be in pinned memory.
    rows : Tensor
        The rows to gather.  Must be a CUDA or Ascend tensor.

    Returns
    -------
    Tensor
        The result with the same device as :attr:`rows`.
    """
    host = tensor
    if F.device_type(F.context(rows)) == "npu":
        host = _ascend_pinned_rows_view(tensor)
    result = F.from_dgl_nd(
        _CAPI_DGLIndexSelectCPUFromGPU(F.to_dgl_nd(host), F.to_dgl_nd(rows))
    )
    return F.astype(result, tensor.dtype) if host is not tensor else result


def scatter_pinned_tensor_rows(dest, rows, source):
    """Directly scatter rows from a CUDA or Ascend tensor into a pinned CPU tensor.

    Parameters
    ----------
    dest : Tensor
        The tensor on the CPU to scatter rows to. Must be in pinned memory.
    rows : Tensor
        The rows to scatter. Must be on the source device and contain unique entries.
    source : Tensor
        The device tensor to scatter rows from.
    """
    if F.device_type(F.context(rows)) == "npu":
        if dest.dtype != source.dtype:
            raise DGLError("Source and destination must have the same dtype.")
        dest = _ascend_pinned_rows_view(dest)
    _CAPI_DGLIndexScatterGPUToCPU(
        F.to_dgl_nd(dest), F.to_dgl_nd(rows), F.to_dgl_nd(source)
    )


_init_api("dgl.ndarray.uvm", __name__)
