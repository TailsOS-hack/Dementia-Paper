"""The shared label-free path for a single new scan and technical repeats."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from cortex.anatomy import segment
from cortex.geometry import check, display_grid, prepare, reslice, verify
from cortex.study.prepare import as_byte


@dataclass
class Anatomy:
    display: np.ndarray
    display_frame: np.ndarray
    labels: np.ndarray
    original_labels: np.ndarray
    original_frame: np.ndarray
    names: dict
    method: str

    def original_to_display(self):
        return np.linalg.solve(self.display_frame,self.original_frame)

    def to_display(self,model_map,case):
        return reslice(model_map, case.projector.grid, self.display_frame,self.display.shape)


def isolate(raw, matrix):
    """Retain every original plane. Segment on a separate physical 1 mm grid."""
    sizes=verify(matrix)
    check(raw.ndim==3 and np.isfinite(raw).all(), 'Expected a finite 3D image.')
    check(max(sizes)<=2.0 and min(sizes)>=.4 and min(raw.shape)>=64,
          'Use a complete high-resolution 3D T1 MRI with 0.4–2.0 mm spacing.')
    aligned, frame = display_grid(raw,matrix)
    image = as_byte(aligned)
    labels,names,method = segment(image,1.)
    native = reslice(labels,frame,matrix,raw.shape,0)
    return Anatomy(image,frame,labels,native,matrix,names,method)


def analyze(raw,matrix):
    structures = isolate(raw,matrix)
    return structures, prepare(raw,structures.original_labels,matrix)
