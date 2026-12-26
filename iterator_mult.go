package tensor

import "slices"

// MultIterator is an iterator that iterates over multiple tensors, including masked tensors.
// It utilizes the *AP of a Tensor to determine what the next index is.
//
// The shapes of the tensors are broadcast together: an axis with one element is repeated to match the size of the other
// tensors. An element is valid if no tensor masks it.
type MultIterator struct {
	*AP // the access pattern of the largest tensor, with the shape of all tensors together

	fitArr       []*FlatIterator // one for every distinct way of accessing the tensors
	whichBlock   []int           // the iterator of every tensor in fitArr
	lastIndexArr []int
	masks        [][]bool // the masks of the tensors, which are nil for the ones without a mask
	largest      int      // the first tensor with the most elements

	done    bool
	reverse bool
}

// NewMultIterator creates a new MultIterator from a list of APs. It panics if their shapes can't be broadcast together.
func NewMultIterator(aps ...*AP) *MultIterator {
	if len(aps) == 0 {
		return nil
	}
	var shape Shape
	it := &MultIterator{
		whichBlock:   make([]int, len(aps)),
		lastIndexArr: make([]int, len(aps)),
	}
	for i, ap := range aps {
		if ap == nil {
			panic("ap is nil") //TODO: Probably remove this panic
		}
		var ok bool
		if shape, ok = broadcastShapes(shape, ap.shape); !ok {
			panic("can not broadcast strides")
		}
		if ap.shape.TotalSize() > aps[it.largest].shape.TotalSize() {
			it.largest = i
		}
	}

	for i, ap := range aps {
		strides := ap.strides
		if !ap.shape.Eq(shape) || ap.shape.Dims() != shape.Dims() {
			// the index stays the same along the axes that are repeated
			strides = make([]int, len(shape))
			offset := len(shape) - len(ap.shape)
			for j, size := range ap.shape {
				if size != 1 {
					strides[offset+j] = ap.strides[j]
				}
			}
		}
		block := slices.IndexFunc(it.fitArr, func(f *FlatIterator) bool { return slices.Equal(f.strides, strides) })
		if block < 0 {
			block = len(it.fitArr)
			broadcast := MakeAP(shape, strides, ap.o, ap.Δ)
			it.fitArr = append(it.fitArr, newFlatIterator(&broadcast))
		}
		it.whichBlock[i] = block
	}
	it.AP = it.fit0().AP
	it.done = it.fit0().done
	return it
}

// broadcastShapes returns the shape of a and b together, and false if they do not match.
func broadcastShapes(a, b Shape) (Shape, bool) {
	if len(a) < len(b) {
		a, b = b, a
	}
	retVal := a.Clone()
	offset := len(a) - len(b)
	for i, size := range b {
		switch {
		case retVal[offset+i] == 1:
			retVal[offset+i] = size
		case size != 1 && size != retVal[offset+i]:
			return nil, false
		}
	}
	return retVal, true
}

// MultIteratorFromDense creates a new MultIterator from a list of dense tensors
func MultIteratorFromDense(tts ...DenseTensor) *MultIterator {
	aps := make([]*AP, len(tts))
	masks := make([][]bool, len(tts))
	for i, tt := range tts {
		aps[i] = tt.Info()
		if mt, ok := tt.(MaskedTensor); ok && mt.IsMasked() {
			masks[i] = mt.Mask()
		}
	}
	it := NewMultIterator(aps...)
	if it != nil {
		it.masks = masks
	}
	return it
}

// fit0 is the iterator of the largest tensor.
func (it *MultIterator) fit0() *FlatIterator { return it.fitArr[it.whichBlock[it.largest]] }

// SetReverse initializes iterator to run backward
func (it *MultIterator) SetReverse() {
	it.reverse = true
	for _, f := range it.fitArr {
		f.SetReverse()
	}
	it.done = it.fit0().done
}

// SetForward initializes iterator to run forward
func (it *MultIterator) SetForward() {
	it.reverse = false
	for _, f := range it.fitArr {
		f.SetForward()
	}
	it.done = it.fit0().done
}

// Start begins iteration
func (it *MultIterator) Start() (int, error) {
	it.Reset()
	return it.Next()
}

// Done checks whether iterators are done
func (it *MultIterator) Done() bool { return it.done }

// Next returns the index of the next coordinate in the largest tensor. Use LastIndex for the index in the other ones.
func (it *MultIterator) Next() (int, error) {
	if it.done {
		return -1, noopError{}
	}
	for _, f := range it.fitArr {
		if _, err := f.Next(); err != nil {
			return -1, err
		}
	}
	it.done = it.fit0().done // the iterators have the same shape
	for i, j := range it.whichBlock {
		it.lastIndexArr[i] = it.fitArr[j].lastIndex
	}
	return it.lastIndexArr[it.largest], nil
}

// NextValidity returns the index of the next coordinate, and whether it's valid in all tensors.
func (it *MultIterator) NextValidity() (int, bool, error) {
	i, err := it.Next()
	if err != nil {
		return i, false, err
	}
	for j, mask := range it.masks {
		if len(mask) > 0 && mask[it.lastIndexArr[j]] {
			return i, false, nil
		}
	}
	return i, true, nil
}

// NextValid returns the index of the next valid coordinate, and the number of increments to get to it
func (it *MultIterator) NextValid() (int, int, error) { return nextWithValidity(it, true, it.reverse) }

// NextInvalid returns the index of the next invalid coordinate, and the number of increments to get to it
func (it *MultIterator) NextInvalid() (int, int, error) {
	return nextWithValidity(it, false, it.reverse)
}

// Coord returns the next coordinate.
// When Next() is called, the coordinates are updated AFTER the Next() returned.
// See example for more details.
func (it *MultIterator) Coord() []int { return it.fit0().track }

// Reset resets the iterator state.
func (it *MultIterator) Reset() {
	for _, f := range it.fitArr {
		f.Reset()
	}
	it.done = it.fit0().done
}

// LastIndex returns index of requested iterator
func (it *MultIterator) LastIndex(j int) int { return it.lastIndexArr[j] }
