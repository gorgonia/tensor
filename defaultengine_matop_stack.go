package tensor

import (
	"github.com/pkg/errors"
)

// This file contains code for the execution engine to stack tensors

func (e StdEng) StackDense(t DenseTensor, axis int, others ...DenseTensor) (retVal DenseTensor, err error) {
	opdims := t.Dims()
	if axis, err = resolveAxis(axis, opdims+1); err != nil {
		return
	}

	newShape := Shape(BorrowInts(opdims + 1))
	newShape[axis] = len(others) + 1
	shape := t.Shape()
	var cur int
	for i, s := range shape {
		if i == axis {
			cur++
		}
		newShape[cur] = s
		cur++
	}

	allRowMajor, allColMajor, masked := true, t.DataOrder().IsColMajor(), false
	for _, T := range append([]DenseTensor{t}, others...) {
		if !T.Shape().Eq(shape) {
			return nil, errors.Errorf(shapeMismatch, shape, T.Shape())
		}
		if T.Dtype() != t.Dtype() {
			return nil, errors.Errorf(dtypeMismatch, t.Dtype(), T.Dtype())
		}
		if mt, ok := T.(MaskedTensor); ok && mt.IsMasked() {
			masked = true
		}
		allRowMajor = allRowMajor && isRowMajor(T)
		allColMajor = allColMajor && isColMajor(T)
	}
	allNoMat := !masked && (allRowMajor || allColMajor)

	// the result is in row major order, unless all the tensors are in col major order
	var newStrides []int
	var o DataOrder
	if allNoMat && !allRowMajor {
		o = ColMajor
		newStrides = newShape.CalcStridesColMajor()
	} else {
		newStrides = newShape.CalcStrides()
	}
	ap := MakeAP(newShape, newStrides, o, t.Info().Δ)

	retVal = recycledDense(t.Dtype(), ap.Shape(), WithEngine(e))
	retVal.setAP(&ap)

	if newShape.TotalSize() == 0 {
		return retVal, nil // there is nothing to copy
	}
	var mask []bool
	if masked {
		mask = make([]bool, retVal.len())
		retVal.(MaskedTensor).SetMask(mask)
	}

	// every tensor is copied to the part of the result that has its position along the new axis
	partShape := append(append(Shape{}, newShape[:axis]...), newShape[axis+1:]...)
	partStrides := append(append([]int{}, newStrides[:axis]...), newStrides[axis+1:]...)
	for i, T := range append([]DenseTensor{t}, others...) {
		if err = e.copyToPart(retVal, i*newStrides[axis], partShape, partStrides, T); err != nil {
			return nil, errors.Wrap(err, "Unable to stack")
		}
	}
	return retVal, nil
}

// copyToPart copies a tensor and its mask to the elements of dst that begin at start and have the given shape and strides.
func (e StdEng) copyToPart(dst DenseTensor, start int, shape Shape, strides []int, src DenseTensor) error {
	if shape.TotalSize() == 0 {
		return nil
	}
	end := start + 1
	for d, size := range shape {
		end += (size - 1) * strides[d]
	}
	o := dst.DataOrder()
	if !isContiguous(shape, strides, o) {
		o = MakeDataOrder(o, NonContiguous)
	}
	part := &Dense{AP: MakeAP(shape, strides, o, dst.Info().Δ), e: e, oe: e}
	part.array = dst.arr().slice(start, end)
	if md, ok := dst.(MaskedTensor); ok && md.IsMasked() {
		part.mask = md.Mask()[start:end]
	}
	_, err := copyDenseIter(part, src, nil, nil)
	return err
}
