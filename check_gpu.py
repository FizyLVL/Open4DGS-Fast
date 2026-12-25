"""Verify CUDA runtime, extension kernels and MEMFOF interface without data/downloads."""
import inspect
import cv2
import torch
import romav2
from memfof import MEMFOF
from pytorch3d.ops import knn_points
from gsplat.cuda._wrapper import fully_fused_projection
from trigs.cli import train_from_colmap
assert cv2.__version__, 'OpenCV import did not report a version'
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable; inspect the driver and PyTorch installation')
assert 'fmap_cache' in inspect.signature(MEMFOF.forward).parameters, 'Wrong MEMFOF revision'
x=torch.zeros((1,4,3),device='cuda')
assert knn_points(x,x,K=1).idx.is_cuda
# Import alone does not exercise the gsplat extension. A tiny projection does.
means=torch.tensor([[0.,0.,3.]],device='cuda')
quats=torch.tensor([[1.,0.,0.,0.]],device='cuda')
scales=torch.full((1,3),.1,device='cuda')
vm=torch.eye(4,device='cuda')[None]
ks=torch.tensor([[[120.,0.,64.],[0.,120.,64.],[0.,0.,1.]]],device='cuda')
values=fully_fused_projection(means,None,quats,scales,vm,ks,128,128)
assert values[0].is_cuda
torch.cuda.synchronize()
print('CUDA OK:', torch.cuda.get_device_name(), torch.cuda.get_device_capability(), 'PyTorch',torch.__version__)

