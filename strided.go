package tensor

// strided.go contains loops that walk access patterns directly. Going through an Iterator costs an
// interface call per element, which dominates the cost of simply moving data around.

// transposeBlock is the side length of the tiles used by permuteInto.
const transposeBlock = 16

// element is the set of types used to move data around. Fixed size types are moved as unsigned integers of the same width,
// and bool is for masks.
type element interface {
	bool | uint8 | uint16 | uint32 | uint64 | string
}

// stridedAP returns the AP that an iterator walks, if the iterator is a plain, forward, unstarted n-dimensional
// *FlatIterator. In every other case ok is false, and the iterator itself has to be used.
func stridedAP(it Iterator) (ap *AP, ok bool) {
	fi, ok := it.(*FlatIterator)
	if !ok || fi.done || fi.reverse || fi.outerFirst || fi.isScalar || fi.isVector || fi.nextIndex != 0 {
		return nil, false
	}
	if len(fi.shape) == 0 || len(fi.strides) != len(fi.shape) || fi.shape.TotalSize() == 0 {
		return nil, false
	}
	for _, t := range fi.track {
		if t != 0 {
			return nil, false
		}
	}
	return fi.AP, true
}

// copyDenseStrided is the equivalent of storage.CopyIter for iterators that are simple enough to not be needed.
// If ok is false, nothing has been copied. The iterators are not advanced.
func copyDenseStrided(dst, src DenseTensor, diter, siter Iterator) (copied int, ok bool) {
	dap, ok := stridedAP(diter)
	if !ok {
		return 0, false
	}
	sap, ok := stridedAP(siter)
	if !ok || !dap.shape.Eq(sap.shape) {
		return 0, false
	}
	// copying runs is only the same as copying element by element if the memory is disjoint
	if overlaps(dst, src) {
		return 0, false
	}

	size := int(dst.rtype().Size())
	last := len(dap.shape) - 1
	if dap.strides[last] == 1 && sap.strides[last] == 1 {
		return copyRuns(dst.hdr().Raw, src.hdr().Raw, dap, sap, size), true
	}

	switch size {
	case 1:
		return copyStrided(dst.hdr().Uint8s(), src.hdr().Uint8s(), dap, sap), true
	case 2:
		return copyStrided(dst.hdr().Uint16s(), src.hdr().Uint16s(), dap, sap), true
	case 4:
		return copyStrided(dst.hdr().Uint32s(), src.hdr().Uint32s(), dap, sap), true
	case 8:
		return copyStrided(dst.hdr().Uint64s(), src.hdr().Uint64s(), dap, sap), true
	}
	return 0, false
}

// copyRuns copies data where the elements of the last axis are contiguous in both dst and src.
func copyRuns(dst, src []byte, dap, sap *AP, size int) (copied int) {
	run := dap.shape[len(dap.shape)-1]
	eachRun(dap, sap, func(d, s int) {
		copy(dst[d*size:(d+run)*size], src[s*size:(s+run)*size])
		copied += run
	})
	return copied
}

// copyStrided copies data one element at a time along the last axis.
func copyStrided[T element](dst, src []T, dap, sap *AP) (copied int) {
	last := len(dap.shape) - 1
	run := dap.shape[last]
	dstride, sstride := dap.strides[last], sap.strides[last]
	eachRun(dap, sap, func(d, s int) {
		for i := 0; i < run; i++ {
			dst[d] = src[s]
			d += dstride
			s += sstride
		}
		copied += run
	})
	return copied
}

// eachRun calls fn with the starting indices of every run along the last axis, in row major order of the coordinates.
// Both APs must have the same non-empty shape.
func eachRun(dap, sap *AP, fn func(d, s int)) {
	outer := dap.shape[:len(dap.shape)-1]
	track := make([]int, len(outer))
	var d, s int
	for {
		fn(d, s)

		axis := len(outer) - 1
		for ; axis >= 0; axis-- {
			track[axis]++
			d += dap.strides[axis]
			s += sap.strides[axis]
			if track[axis] < outer[axis] {
				break
			}
			d -= outer[axis] * dap.strides[axis]
			s -= outer[axis] * sap.strides[axis]
			track[axis] = 0
		}
		if axis < 0 {
			return
		}
	}
}

// permuteInto writes the elements of src into dst contiguously, in the order that a FlatIterator over ap visits them.
//
// The last axis of ap and the axis that is contiguous in src are walked in small tiles,
// so that both reads and writes stay within a few cache lines.
func permuteInto[T element](dst, src []T, ap *AP) {
	shape, strides := ap.shape, ap.strides
	last := len(shape) - 1
	if last < 1 || len(strides) != len(shape) || shape.TotalSize() != len(dst) || len(dst) == 0 {
		it := newFlatIterator(ap)
		var j int
		for i, err := it.Next(); err == nil; i, err = it.Next() {
			dst[j] = src[i]
			j++
		}
		return
	}

	// tiled is the axis that is tiled together with the last axis
	tiled := last - 1
	for i, stride := range strides[:last] {
		if stride == 1 && shape[i] > 1 {
			tiled = i
			break
		}
	}

	dstStrides := make([]int, len(shape))
	for i, acc := last, 1; i >= 0; i-- {
		dstStrides[i] = acc
		acc *= shape[i]
	}

	rows, cols := shape[tiled], shape[last]
	track := make([]int, last)
	var d, s int
	for {
		for r0 := 0; r0 < rows; r0 += transposeBlock {
			r1 := MinInt(r0+transposeBlock, rows)
			for c0 := 0; c0 < cols; c0 += transposeBlock {
				c1 := MinInt(c0+transposeBlock, cols)
				for r := r0; r < r1; r++ {
					rowStart := d + r*dstStrides[tiled]
					row := dst[rowStart+c0 : rowStart+c1]
					from := s + r*strides[tiled] + c0*strides[last]
					for i := range row {
						row[i] = src[from]
						from += strides[last]
					}
				}
			}
		}

		axis := last - 1
		for ; axis >= 0; axis-- {
			if axis == tiled {
				continue
			}
			track[axis]++
			d += dstStrides[axis]
			s += strides[axis]
			if track[axis] < shape[axis] {
				break
			}
			d -= shape[axis] * dstStrides[axis]
			s -= shape[axis] * strides[axis]
			track[axis] = 0
		}
		if axis < 0 {
			return
		}
	}
}
