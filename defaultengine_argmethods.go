package tensor

import (
	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/storage"
)

func (e StdEng) Argmax(t Tensor, axis int) (retVal Tensor, err error) {

	switch tt := t.(type) {
	case DenseTensor:
		return e.argmaxDenseTensor(tt, axis)
	default:
		return nil, errors.Errorf(typeNYI, "StdEng.Argmax", t)
	}
}

func (e StdEng) argmaxDenseTensor(t DenseTensor, axis int) (retVal *Dense, err error) {
	if err = unaryCheck(t, ordTypes); err != nil {
		return nil, errors.Wrapf(err, opFail, "Argmax")
	}

	if axis != AllAxes {
		if axis, err = resolveAxis(axis, t.Dims()); err != nil {
			return nil, err
		}
	}
	if t.Shape().TotalSize() == 0 && (axis == AllAxes || t.Shape()[axis] == 0) {
		return nil, errors.Errorf("There is no largest or smallest element along axis %d of a tensor with shape %v", axis, t.Shape())
	}

	dataA := t.hdr()
	typ := t.rtype()

	// SPECIAL CASE: FLAT ARGMAX
	// The index is the position of the element in row major order, whatever the layout of t is
	if axis == AllAxes {
		var index int
		flat, err := rowMajorOperand(t, nil)
		if err != nil {
			return nil, errors.Wrapf(err, opFail, "Argmax")
		}
		if mask := rowMajorMask(t); mask != nil {
			index = e.E.ArgmaxFlatMasked(typ, flat.hdr(), mask)
		} else {
			index = e.E.ArgmaxFlat(typ, flat.hdr())
		}
		if index == -1 {
			return nil, errors.Errorf("t is not supported - %T of %v", t, t.Dtype())
		}
		return New(FromScalar(index), WithEngine(e)), nil
	}

	// ARGMAX ALONG AXIS

	var indices []int
	axes := make([]int, len(t.Shape()))
	for i := range t.Shape() {
		switch {
		case i < axis:
			axes[i] = i
		case i == axis:
			axes[len(axes)-1] = i
		case i > axis:
			axes[i-1] = i
		}
	}

	// be a good citizen - borrow and return, since we're only using this AP to figure out the moves
	newAP, _, err := t.Info().T(axes...)
	if _, ok := err.(NoOpError); !ok && err != nil {
		return
	} else if ok {
		t.Info().CloneTo(&newAP)
	}

	newShape := newAP.Shape().Clone()
	lastSize := newShape[len(newShape)-1]
	newShape = newShape[:len(newShape)-1]

	// cleanup
	defer func() {
		newAP.zero()
		ReturnInts(newShape)
	}()

	if mt, ok := t.(MaskedTensor); ok && mt.IsMasked() {
		mask := mt.Mask()
		it := IteratorFromDense(t)
		iteratorLoadAP(it, &newAP)
		if indices, err = e.E.ArgmaxIterMasked(typ, dataA, mask, it, lastSize); err != nil {
			return
		}
	} else {
		if indices, err = argOfRows(t, &newAP, func(row *storage.Header) int { return e.E.ArgmaxFlat(typ, row) }); err != nil {
			return
		}
	}

	return New(WithShape(newShape...), WithBacking(indices), WithEngine(e)), nil
}

func (e StdEng) Argmin(t Tensor, axis int) (retVal Tensor, err error) {

	switch tt := t.(type) {
	case DenseTensor:
		return e.argminDenseTensor(tt, axis)
	default:
		return nil, errors.Errorf(typeNYI, "StdEng.Argmin", t)
	}
}

func (e StdEng) argminDenseTensor(t DenseTensor, axis int) (retVal *Dense, err error) {
	if err = unaryCheck(t, ordTypes); err != nil {
		return nil, errors.Wrapf(err, opFail, "Argmin")
	}

	if axis != AllAxes {
		if axis, err = resolveAxis(axis, t.Dims()); err != nil {
			return nil, err
		}
	}
	if t.Shape().TotalSize() == 0 && (axis == AllAxes || t.Shape()[axis] == 0) {
		return nil, errors.Errorf("There is no largest or smallest element along axis %d of a tensor with shape %v", axis, t.Shape())
	}

	dataA := t.hdr()
	typ := t.rtype()

	// SPECIAL CASE: FLAT ARGMIN
	// The index is the position of the element in row major order, whatever the layout of t is
	if axis == AllAxes {
		var index int
		flat, err := rowMajorOperand(t, nil)
		if err != nil {
			return nil, errors.Wrapf(err, opFail, "Argmin")
		}
		if mask := rowMajorMask(t); mask != nil {
			index = e.E.ArgminFlatMasked(typ, flat.hdr(), mask)
		} else {
			index = e.E.ArgminFlat(typ, flat.hdr())
		}
		if index == -1 {
			return nil, errors.Errorf("t is not supported - %T of %v", t, t.Dtype())
		}
		return New(FromScalar(index), WithEngine(e)), nil
	}

	// ARGMAX ALONG AXIS

	var indices []int
	axes := make([]int, len(t.Shape()))
	for i := range t.Shape() {
		switch {
		case i < axis:
			axes[i] = i
		case i == axis:
			axes[len(axes)-1] = i
		case i > axis:
			axes[i-1] = i
		}
	}

	// be a good citizen - borrow and return, since we're only using this AP to figure out the moves
	newAP, _, err := t.Info().T(axes...)
	if _, ok := err.(NoOpError); !ok && err != nil {
		return
	} else if ok {
		newAP = t.Info().Clone()
	}

	newShape := newAP.Shape().Clone()
	lastSize := newShape[len(newShape)-1]
	newShape = newShape[:len(newShape)-1]

	// cleanup
	defer func() {
		newAP.zero()
		ReturnInts(newShape)
	}()

	if mt, ok := t.(MaskedTensor); ok && mt.IsMasked() {
		mask := mt.Mask()
		it := IteratorFromDense(t)
		iteratorLoadAP(it, &newAP)
		if indices, err = e.E.ArgminIterMasked(typ, dataA, mask, it, lastSize); err != nil {
			return
		}
	} else {
		if indices, err = argOfRows(t, &newAP, func(row *storage.Header) int { return e.E.ArgminFlat(typ, row) }); err != nil {
			return
		}
	}

	return New(WithShape(newShape...), WithBacking(indices), WithEngine(e)), nil
}

// argOfRows calls fn with every row of t, in the layout described by ap, and returns the results. The rows are copied to
// contiguous memory first if they are not in it.
func argOfRows(t DenseTensor, ap *AP, fn func(row *storage.Header) int) (indices []int, err error) {
	rows := &Dense{array: *t.arrPtr(), e: StdEng{}, oe: StdEng{}}
	ap.CloneTo(&rows.AP)
	flat := DenseTensor(rows)
	if !isRowMajor(flat) {
		if flat, err = rowMajorScratch(rows); err != nil {
			return nil, err
		}
	}

	shape := ap.Shape()
	size := shape[len(shape)-1] * int(t.rtype().Size())
	indices = make([]int, shape[:len(shape)-1].TotalSize())
	raw := flat.hdr().Raw
	var row storage.Header
	for i := range indices {
		row.Raw = raw[i*size : (i+1)*size]
		index := fn(&row)
		if index == -1 {
			return nil, errors.Errorf("t is not supported - %T of %v", t, t.Dtype())
		}
		indices[i] = index
	}
	return indices, nil
}
